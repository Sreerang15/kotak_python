"""
BACKTEST of the 3-candle VWAP live alert strategy (3_candle_vwap_live.py).
Single file, no other scripts needed.

RUN:  python 3_candle_vwap_backtest.py        (needs Stocks-database/fno_merged_data/**/*.parquet, 5-min candles)
      pip install pandas numpy pyarrow

Universe: the stocks in ./symbols.txt if that file exists, otherwise every parquet under Stocks-database/fno_merged_data.

SIGNAL (same rules as live, candles 9:15, 9:20, 9:25)
  Step 1 Kotak VWAP rules, Step 2 skip / VWAP distance / gap / open (bull only) filters.
ENTRY (candles from 9:30 up to 15:00, one trade per stock per day)
  Bull: price reaches the first-candle high. Bear: price reaches the first-candle low.
  Fill = the level, or the candle open if it opens beyond the level.
EXIT  SL 0.6%, target 0.9%, else close at 15:15. If one candle touches both, the stop is counted.

DIFFERENCES FROM LIVE
  VWAP uses candle typical price (H+L+C)/3, live uses ticks, so borderline stocks can differ.
  Order of prices inside a 5-min candle is unknown (see ENTRY_CANDLE_STOP).
"""
import ast
import glob
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# ───────────────────────── CONFIG ─────────────────────────
STOCK_ROOT = Path(__file__).resolve().parents[2] / "Stocks-database" / "fno_merged_data"
SYMBOLS_FILE = "./symbols.txt"
TRADES_CSV = "3_candle_vwap_trades.csv"

START_DATE = None                 # "2025-01-01" or None for all data
END_DATE = None
TS_IS_CANDLE_END = False          # True if your timestamps mark the candle's END

VWAP_DISTANCE_MAX = 0.0035        # 0.35%
GAP_MAX = 0.003                   # 0.30%
SL_PCT = 0.6
TP_PCT = 0.9
ENTRY_CANDLE_STOP = True          # True = pessimistic: stop also counts inside the entry candle
MAX_TRADES_PER_DAY = None         # e.g. 3 = only the 3 earliest entries each day

FIRST_HM = 9 * 60 + 15
ENTRY_START_HM = 9 * 60 + 30
ENTRY_CUTOFF_HM = 15 * 60
EXIT_HM = 15 * 60 + 15

# Charges, Kotak Neo Trade Free Plan, NSE equity intraday (check current rates)
CAPITAL = 100000                  # your money per trade, Rs
LEVERAGE = 4
ORDERS_VIA_API = False            # True: Trade API orders, zero brokerage
BROKERAGE_FLAT = 10.0
BROKERAGE_PCT = 0.05
STT_SELL_PCT = 0.025
EXCHANGE_PCT = 0.00297
SEBI_PCT = 0.0001
STAMP_BUY_PCT = 0.003
GST_PCT = 18.0
SLIPPAGE_PCT = 0.02               # assumed, per round trip


# ───────────────────────── DATA ─────────────────────────
def _norm(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def stock_key(name):
    return _norm(re.sub(r"[-_]EQ$", "", name, flags=re.I))


def load_universe():
    """{stock name: parquet path}, each stock once even if it sits in two sector folders."""
    files = {}
    for f in sorted(glob.glob(os.path.join(STOCK_ROOT, "**", "*.parquet"), recursive=True)):
        name = os.path.splitext(os.path.basename(f))[0]
        files.setdefault(stock_key(name), (name, f))
    if not files:
        raise SystemExit(f"No parquet files found under {STOCK_ROOT}")

    if os.path.isfile(SYMBOLS_FILE):
        with open(SYMBOLS_FILE) as fh:
            tree = ast.parse(fh.read())
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                    getattr(t, "id", None) == "SYMBOLS" for t in node.targets):
                wanted = [stock_key(s) for s, _ in ast.literal_eval(node.value)]
                missing = [w for w in wanted if w not in files]
                if missing:
                    print(f"  ! {len(missing)} symbols.txt stocks have no parquet: {', '.join(missing[:15])}")
                files = {k: v for k, v in files.items() if k in wanted}
                break
        else:
            raise SystemExit(f"No SYMBOLS = [...] found in {SYMBOLS_FILE}")
    if not files:
        raise SystemExit("No symbols.txt stock matches a parquet file name.")
    return dict(files.values())


def load_5min(path):
    df = pd.read_parquet(path)
    inv = {}
    for c in df.columns:
        inv.setdefault(_norm(str(c)), c)
    tcol = next((inv[n] for n in ("ts", "datetime", "timestamp", "date", "time", "dt") if n in inv), None)
    if tcol is not None:
        idx = pd.DatetimeIndex(pd.to_datetime(df[tcol]))
    elif isinstance(df.index, pd.DatetimeIndex):
        idx = df.index
    else:
        raise ValueError(f"no time column in {list(df.columns)}")
    vcol = next((inv[n] for n in ("volume", "vol", "qty") if n in inv), None)
    if vcol is None:
        raise ValueError("no volume column (VWAP needs it)")
    out = pd.DataFrame({k: df[inv[k]].values for k in ("open", "high", "low", "close")}, index=idx)
    out["volume"] = df[vcol].values
    if out.index.tz is not None:
        out.index = out.index.tz_convert("Asia/Kolkata").tz_localize(None)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    steps = out.index.to_series().diff().dt.total_seconds()
    steps = steps[(steps > 0) & (steps < 3600)]
    if len(steps) and steps.median() < 300:
        out = out.resample("5min").agg({"open": "first", "high": "max", "low": "min",
                                        "close": "last", "volume": "sum"}).dropna()
    if TS_IS_CANDLE_END:
        out.index = out.index - pd.Timedelta(minutes=5)
    hm = out.index.hour * 60 + out.index.minute
    return out[(hm >= FIRST_HM) & (hm < 15 * 60 + 30)]


# ───────────────────────── SIGNAL (copied from the live script) ─────────────────────────
def evaluate_setup(c1, c2, c3, vwap1, vwap3):
    """Returns (direction, trigger_level, reason)."""
    def parts(c):
        body = abs(c["close"] - c["open"])
        upper = c["high"] - max(c["open"], c["close"])
        lower = min(c["open"], c["close"]) - c["low"]
        return body, upper, lower

    body2, upper2, lower2 = parts(c2)

    if c1["close"] > vwap1:
        direction = "bearish"
        ok = (body2 < upper2 and c2["high"] > c1["high"]
              and c3["close"] < c3["open"] and c3["close"] < vwap3
              and c3["volume"] > c2["volume"])
    elif c1["close"] < vwap1:
        direction = "bullish"
        ok = (body2 < lower2 and c2["low"] < c1["low"]
              and c3["close"] > c3["open"] and c3["close"] > vwap3
              and c3["volume"] > c2["volume"])
    else:
        return None, None, "C1 close equals VWAP"
    if not ok:
        return None, None, "Kotak VWAP rules failed"

    if direction == "bullish":
        if c3["high"] > c1["high"]:
            return None, None, "bullish: skip rule"
        if not ((c3["high"] - vwap3) / vwap3 < VWAP_DISTANCE_MAX):
            return None, None, "bullish: VWAP-distance filter"
        if (c1["high"] - c3["high"]) / c1["high"] > GAP_MAX:
            return None, None, "bullish: gap filter"
        green = c2["close"] > c2["open"]
        open_ok = (c3["open"] > c2["open"]) if green else (c3["open"] > c2["close"])
        if not open_ok:
            return None, None, "bullish: candle2/3 open filter"
        return "bullish", c1["high"], "passed"

    if c3["low"] < c1["low"]:
        return None, None, "bearish: skip rule"
    if not ((vwap3 - c3["low"]) / vwap3 < VWAP_DISTANCE_MAX):
        return None, None, "bearish: VWAP-distance filter"
    if (c3["low"] - c1["low"]) / c1["low"] > GAP_MAX:
        return None, None, "bearish: gap filter"
    return "bearish", c1["low"], "passed"


# ───────────────────────── ENTRY / EXIT ─────────────────────────
def find_entry(O, H, L, hm, side, level):
    for j in range(3, len(O)):
        if hm[j] < ENTRY_START_HM:
            continue
        if hm[j] >= ENTRY_CUTOFF_HM:
            break
        if side * (O[j] - level) >= 0:
            return j, float(O[j]), True          # already beyond the level at the open
        if (H[j] >= level) if side == 1 else (L[j] <= level):
            return j, float(level), False
    return None


def charges_rs(entry, exit_price, side):
    first = CAPITAL * LEVERAGE
    second = first * exit_price / entry
    buy, sell = (first, second) if side == 1 else (second, first)
    brokerage = 0.0 if ORDERS_VIA_API else sum(
        min(BROKERAGE_FLAT, v * BROKERAGE_PCT / 100) for v in (buy, sell))
    exchange = (buy + sell) * EXCHANGE_PCT / 100
    sebi = (buy + sell) * SEBI_PCT / 100
    gst = (brokerage + exchange + sebi) * GST_PCT / 100
    return (brokerage + exchange + sebi + gst
            + sell * STT_SELL_PCT / 100 + buy * STAMP_BUY_PCT / 100)


def exit_sim(O, H, L, C, hm, j0, entry, at_open, side):
    sl = entry * (1 - side * SL_PCT / 100)
    tp = entry * (1 + side * TP_PCT / 100)
    fav, adv = (H, L) if side == 1 else (L, H)
    last = int(np.where(hm < EXIT_HM)[0][-1])
    for j in range(j0, last + 1):
        if j > j0:
            if side * (O[j] - sl) <= 0:
                return j, float(O[j]), "SL (gap)"
            if side * (O[j] - tp) >= 0:
                return j, float(O[j]), "TP (gap)"
        check_stop = j > j0 or at_open or ENTRY_CANDLE_STOP
        if check_stop and side * (adv[j] - sl) <= 0:
            return j, float(sl), "SL"
        if side * (fav[j] - tp) >= 0:
            return j, float(tp), "TP"
    return last, float(C[last]), "15:15"


# ───────────────────────── BACKTEST ─────────────────────────
def backtest_stock(name, df, funnel):
    trades = []
    for date, g in df.groupby(df.index.date):
        date = str(date)
        if (START_DATE and date < START_DATE) or (END_DATE and date > END_DATE):
            continue
        funnel["stock-days"] += 1
        hm = (g.index.hour * 60 + g.index.minute).to_numpy()
        if len(g) < 3 or list(hm[:3]) != [FIRST_HM, FIRST_HM + 5, FIRST_HM + 10]:
            funnel["first 3 candles missing"] += 1
            continue
        O, H, L, C, V = (g[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close", "volume"))
        c1, c2, c3 = (dict(open=O[i], high=H[i], low=L[i], close=C[i], volume=V[i]) for i in range(3))

        cum_v = np.cumsum(V[:3])
        cum_pv = np.cumsum((H[:3] + L[:3] + C[:3]) / 3 * V[:3])
        vwap1 = cum_pv[0] / cum_v[0] if cum_v[0] > 0 else C[0]
        vwap3 = cum_pv[2] / cum_v[2] if cum_v[2] > 0 else C[2]

        direction, level, reason = evaluate_setup(c1, c2, c3, vwap1, vwap3)
        funnel[reason] += 1
        if not direction:
            continue
        side = 1 if direction == "bullish" else -1
        found = find_entry(O, H, L, hm, side, level)
        if not found:
            funnel["passed but no breakout"] += 1
            continue
        j, entry, at_open = found
        k, exit_price, why = exit_sim(O, H, L, C, hm, j, entry, at_open, side)
        value = CAPITAL * LEVERAGE
        charges = charges_rs(entry, exit_price, side)
        net = side * (exit_price - entry) / entry * 100 - charges / value * 100 - SLIPPAGE_PCT
        trades.append(dict(
            date=date, stock=name, side="BUY" if side == 1 else "SELL",
            entry_hm=int(hm[j]), trigger=round(float(level), 2), entry=round(entry, 2),
            exit_hm=int(hm[k]) + 5, exit=round(exit_price, 2), reason=why,
            net=net, charges=charges, pnl=net / 100 * value))
    return trades


# ───────────────────────── REPORT ─────────────────────────
def hm_str(m):
    return f"{m // 60}:{m % 60:02d}"


def stats_line(label, t):
    wins, losses = t.pnl[t.pnl > 0].sum(), -t.pnl[t.pnl <= 0].sum()
    pf = wins / losses if losses else float("inf")
    print(f"{label:<10} trades {len(t):>5}  win {100 * (t.pnl > 0).mean():>5.1f}%  "
          f"avg net {t.net.mean():>+6.3f}%  PF {pf:>5.2f}  P&L Rs {t.pnl.sum():>+11,.0f}")


def report(t):
    print("\nLatest 10 trades  (in = start of the 5-min entry candle)")
    for r in t.tail(10).itertuples():
        print(f"{r.date}  {r.stock:<14}{r.side:<5}{hm_str(r.entry_hm):>6}{r.entry:>10.2f}"
              f"{hm_str(r.exit_hm):>7}{r.exit:>10.2f}  {r.reason:<9}{r.net:>+6.2f}%  Rs {r.pnl:>+8,.0f}")

    print()
    stats_line("ALL", t)
    for side in ("BUY", "SELL"):
        if (t.side == side).any():
            stats_line(side, t[t.side == side])

    print("\nBy month")
    for month, g in t.groupby(t.date.str[:7]):
        stats_line(month, g)

    daily = t.groupby("date").pnl.sum()
    equity = np.concatenate([[0.0], daily.cumsum().to_numpy()])
    per_day = t.groupby("date").size()
    print(f"\nExit reasons       : {t.reason.value_counts().to_dict()}")
    print(f"Trading days       : {len(daily)}  (days with a trade)")
    print(f"Green days         : {100 * (daily > 0).mean():.1f}%")
    print(f"Worst day          : Rs {daily.min():+,.0f}")
    print(f"Max drawdown       : Rs {(np.maximum.accumulate(equity) - equity).max():,.0f}  (on daily closes)")
    print(f"Trades per day     : avg {per_day.mean():.1f}, max {per_day.max()}")
    print(f"Capital needed     : Rs {CAPITAL * per_day.max():,.0f}  (if every trade on the busiest day is open together)")
    print(f"Total charges      : Rs {t.charges.sum():,.0f}")


def main():
    universe = load_universe()
    print(f"Backtesting {len(universe)} stocks | SL {SL_PCT}% TP {TP_PCT}% ...")

    funnel, trades = Counter(), []
    for name, path in universe.items():
        try:
            trades += backtest_stock(name, load_5min(path), funnel)
        except Exception as e:
            print(f"  ! skipped {name}: {e}")

    print("\nFilter funnel")
    for reason, n in funnel.most_common():
        print(f"  {reason:<34}{n:>8}")
    if not trades:
        print("\nNo trades. If 'first 3 candles missing' is high, check TS_IS_CANDLE_END and the timezone.")
        return

    t = pd.DataFrame(trades).sort_values(["date", "entry_hm", "stock"])
    if MAX_TRADES_PER_DAY:
        t = t.groupby("date").head(MAX_TRADES_PER_DAY)
    t = t.reset_index(drop=True)
    report(t)
    t.to_csv(TRADES_CSV, index=False)
    print(f"\nAll trades saved to {TRADES_CSV}")


if __name__ == "__main__":
    main()
