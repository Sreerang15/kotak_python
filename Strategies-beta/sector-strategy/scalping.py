"""
SCALPING - first-5-min-candle breakout, stock selection rules only (no index rule).
Single file (needs ./sector-data with parquet 5-min files; every stock in every sub-folder is scanned).

Each stock is checked for BOTH directions every day. Bullish shown, bearish is the mirror:
  filter : 1st 5-min candle (09:15) is GREEN and closes ABOVE the previous day's high
           2nd 5-min candle (09:20) is GREEN, closes ABOVE the 1st candle's close,
           and its size (high-low) is LESS than half the 1st candle's size (high-low)
  skip   : stock gapped up OR down more than 2% at the open
  entry  : after 09:25, the moment price crosses the 2nd candle's high (quick entry)
           (if a candle opens beyond the level, fill at that open)
  SL 1%, TP 1% (stop first if one candle touches both), else exit at 15:15
  ONLY ONE trade a day: across all stocks and both directions, the one that triggers first
  (ties: biggest move from previous close in the trade direction)

Bearish mirror: 1st candle RED and closes BELOW the previous day's low; 2nd candle RED, closes BELOW
the 1st candle's close, size < half of the 1st; entry on a cross below the 2nd candle's low.

RUN:  python scalping.py
      pip install pandas numpy pyarrow
"""
import glob
import os
import re

import numpy as np
import pandas as pd

# ───────────────────────── CONFIG ─────────────────────────
STOCK_ROOT = "./sector-data"
LOG_FILE = "scalping.log"

# Stage 2
FIRST_CANDLE_HM = 9 * 60 + 15
SECOND_CANDLE_HM = 9 * 60 + 20
ENTRY_START_HM = 9 * 60 + 25         # candles starting at/after this time can trigger an entry
ENTRY_END_HM = 14 * 60 + 45          # no new entries from this time on
SECOND_MAX_SIZE_FRAC = 0.5           # 2nd candle (high-low) must be < this x 1st candle (high-low)
MAX_GAP_PCT = 8.0                    # skip stock if |gap| > this
STOCK_TS_IS_CANDLE_END = False

SL_PCT = 1.0
TP_PCT = 1.0
EXIT_HM = 15 * 60 + 15

# Charges, Kotak Neo Trade Free Plan, NSE equity intraday (check current rates)
CAPITAL = 100000
LEVERAGE = 4
ORDERS_VIA_API = False
BROKERAGE_FLAT = 10.0
BROKERAGE_PCT = 0.05
STT_SELL_PCT = 0.025
EXCHANGE_PCT = 0.00297
SEBI_PCT = 0.0001
STAMP_BUY_PCT = 0.003
GST_PCT = 18.0
SLIPPAGE_PCT = 0.02                  # assumed slippage per round trip, not a broker charge


# ───────────────────────── DATA ─────────────────────────
def _norm(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def normalise_ohlc(df, ts_is_end=False):
    """Any OHLC dataframe -> naive-IST DatetimeIndex, 5-min candles."""
    inv = {}
    for c in df.columns:
        inv.setdefault(_norm(str(c)), c)
    tcol = next((inv[n] for n in ("ts", "datetime", "timestamp", "date", "time", "dt") if n in inv), None)
    if tcol is not None:
        idx = pd.to_datetime(df[tcol])
    elif isinstance(df.index, pd.DatetimeIndex):
        idx = df.index
    else:
        raise ValueError(f"No time column found. Columns: {list(df.columns)}")
    try:
        need = [inv[k] for k in ("open", "high", "low", "close")]
    except KeyError:
        raise ValueError(f"Need open/high/low/close columns. Columns: {list(df.columns)}")
    vcol = next((inv[n] for n in ("volume", "vol", "qty") if n in inv), None)
    out = pd.DataFrame({"open": df[need[0]].values, "high": df[need[1]].values,
                        "low": df[need[2]].values, "close": df[need[3]].values,
                        "volume": df[vcol].values if vcol is not None else 0.0},
                       index=pd.DatetimeIndex(idx))
    if out.index.tz is not None:
        out.index = out.index.tz_convert("Asia/Kolkata").tz_localize(None)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    mod = np.asarray(out.index.hour * 60 + out.index.minute, dtype=np.int64)
    same_day = np.asarray(out.index.normalize().asi8[1:] == out.index.normalize().asi8[:-1])
    step = np.diff(mod)[same_day] if len(mod) > 1 else np.array([])
    step = step[step > 0]
    if len(step) and np.median(step) < 5:
        out = out.resample("5min").agg({"open": "first", "high": "max", "low": "min",
                                        "close": "last", "volume": "sum"}).dropna()
    if ts_is_end:
        out.index = pd.DatetimeIndex(out.index.to_numpy() - np.timedelta64(5, "m"))
    hm = out.index.hour * 60 + out.index.minute
    return out[(hm >= 9 * 60 + 15) & (hm <= 15 * 60 + 30)]


class Day:
    __slots__ = ("date", "O", "H", "L", "C", "hm", "pc", "pdh", "pdl", "last")


def build_days(df):
    """5-min DataFrame -> {date_str: Day} with previous close and previous day high/low."""
    days, prev_close, prev = {}, None, None
    for date, g in df.groupby(df.index.date):
        d = Day()
        d.date = str(date)
        d.O, d.H, d.L, d.C = (g[c].values.astype(float) for c in ("open", "high", "low", "close"))
        d.hm = (g.index.hour * 60 + g.index.minute).values
        d.pc = prev_close
        d.pdh = float(prev.H.max()) if prev is not None else None
        d.pdl = float(prev.L.min()) if prev is not None else None
        prev = d
        idx = np.where(d.hm < EXIT_HM)[0]
        d.last = int(idx[-1]) if len(idx) else -1
        days[d.date] = d
        prev_close = float(d.C[-1])
    return days


_stock_cache = {}


def load_stock_days(path):
    if path not in _stock_cache:
        try:
            _stock_cache[path] = build_days(normalise_ohlc(pd.read_parquet(path), STOCK_TS_IS_CANDLE_END))
        except Exception as e:
            print(f"  ! skipped {os.path.basename(path)}: {e}")
            _stock_cache[path] = {}
    return _stock_cache[path]


def candle_at(d, hm):
    w = np.where(d.hm == hm)[0]
    return int(w[0]) if len(w) else None


# ───────────────────────── STOCK SELECTION ─────────────────────────
def stock_entry(d, side):
    """Apply the candle filter, then look for the first break of candle 1's extreme. None if no trade."""
    i1, i2 = candle_at(d, FIRST_CANDLE_HM), candle_at(d, SECOND_CANDLE_HM)
    if i1 is None or i2 is None or not d.pc:
        return None
    gap = (d.O[i1] - d.pc) / d.pc * 100.0
    if abs(gap) > MAX_GAP_PCT:
        return None
    if d.pdh is None or d.pdl is None:
        return None
    small = (d.H[i2] - d.L[i2]) < SECOND_MAX_SIZE_FRAC * (d.H[i1] - d.L[i1])
    if side == 1:
        if not (d.C[i1] > d.O[i1] and d.C[i1] > d.pdh
                and d.C[i2] > d.O[i2] and d.C[i2] > d.C[i1] and small):
            return None
        level = d.H[i2]
    else:
        if not (d.C[i1] < d.O[i1] and d.C[i1] < d.pdl
                and d.C[i2] < d.O[i2] and d.C[i2] < d.C[i1] and small):
            return None
        level = d.L[i2]
    for k in range(i2 + 1, d.last + 1):
        if d.hm[k] < ENTRY_START_HM:
            continue
        if d.hm[k] >= ENTRY_END_HM:
            break
        if side * (d.O[k] - level) > 0:                      # opens already beyond the level
            fill = float(d.O[k])
        elif side * ((d.H[k] if side == 1 else d.L[k]) - level) > 0:
            fill = float(level)
        else:
            continue
        return dict(j=k, fill=fill, ehm=int(d.hm[k]), level=float(level), gap=gap)
    return None


def all_stock_files():
    """Every parquet under STOCK_ROOT, one per stock name (first one found wins)."""
    seen, files = set(), []
    for f in sorted(glob.glob(os.path.join(STOCK_ROOT, "**", "*.parquet"), recursive=True)):
        name = os.path.splitext(os.path.basename(f))[0]
        if name not in seen:
            seen.add(name)
            files.append((name, f))
    if not files:
        raise SystemExit(f"No parquet files found under {STOCK_ROOT}")
    return files


def pick_stock(stocks, date):
    """All stock/direction combos that triggered on `date`, best first. Only [0] is traded."""
    passing = []
    for name, days in stocks:
        d = days.get(date)
        if d is None:
            continue
        for side in (1, -1):
            e = stock_entry(d, side)
            if e is None:
                continue
            i2 = candle_at(d, SECOND_CANDLE_HM)
            mv = side * (d.C[i2] - d.pc) / d.pc * 100.0
            passing.append(dict(name=name, day=d, entry=e, side=side, move=mv))
    passing.sort(key=lambda s: (s["entry"]["ehm"], -s["move"]))
    return passing


# ───────────────────────── EXIT ─────────────────────────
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


def exit_sim(d, e, side):
    """Fixed SL / TP (stop first if one candle touches both), else 15:15 close."""
    en = e["fill"]
    fav = d.H if side == 1 else d.L
    adv = d.L if side == 1 else d.H
    sl, tp = en * (1 - side * SL_PCT / 100), en * (1 + side * TP_PCT / 100)
    for j in range(e["j"], d.last + 1):
        if j > e["j"]:                                        # gap exits only after the entry candle
            if side * (d.O[j] - sl) <= 0:
                ex, why = d.O[j], "SL (gap)"
                break
            if side * (d.O[j] - tp) >= 0:
                ex, why = d.O[j], "TP (gap)"
                break
        if side * (adv[j] - sl) <= 0:
            ex, why = sl, "SL"
            break
        if side * (fav[j] - tp) >= 0:
            ex, why = tp, "TP"
            break
    else:
        j, ex, why = d.last, d.C[d.last], "15:15"
    value = CAPITAL * LEVERAGE
    charges = charges_rs(en, ex, side)
    net = side * (ex - en) / en * 100 - charges / value * 100 - SLIPPAGE_PCT
    return dict(entry=en, exit=ex, exit_hm=int(d.hm[j]) + 5, reason=why,
                net=net, charges=charges, pnl=net / 100 * value)


# ───────────────────────── REPORT ─────────────────────────
def hm_str(m):
    return f"{m // 60}:{m % 60:02d}"


def backtest(stocks, log):
    trades = []
    dates = sorted({date for _, days in stocks for date in days})
    for date in dates:
        passing = pick_stock(stocks, date)
        log.write(f"\n{date}\n")
        if not passing:
            log.write("  no stock triggered\n")
            continue
        s = passing[0]
        side = s["side"]
        side_s = "BUY" if side == 1 else "SELL"
        t = exit_sim(s["day"], s["entry"], side)
        log.write(f"  TRADED: {s['name']} {side_s}  entry {hm_str(s['entry']['ehm'])}  price {s['entry']['fill']:.2f}  "
                  f"exit {t['reason']} at {hm_str(t['exit_hm'])}  net {t['net']:+.2f}%  "
                  f"charges Rs {t['charges']:.0f}  P&L Rs {t['pnl']:+,.0f}\n")
        log.write(f"  ALL TRIGGERED ({len(passing)}): "
                  + ", ".join(f"{p['name']}({'B' if p['side'] == 1 else 'S'})@{hm_str(p['entry']['ehm'])}"
                              for p in passing) + "\n")
        trades.append(dict(date=date, stock=s["name"], side=side_s, entry_hm=s["entry"]["ehm"], **t))
    return trades


def show(title, trades):
    print(f"\n{title} - latest 10 trades")
    print(f"{'date':<11} {'stock':<12} {'side':<4} {'in':>5} {'entry':>10} {'out':>5} "
          f"{'exit':>10}  {'reason':<9} {'net%':>6}  {'charges':>7} {'P&L Rs':>8}")
    for t in trades[-10:]:
        print(f"{t['date']:<11} {t['stock']:<12} {t['side']:<4} {hm_str(t['entry_hm']):>5} "
              f"{t['entry']:>10.2f} {hm_str(t['exit_hm']):>5} {t['exit']:>10.2f}  "
              f"{t['reason']:<9} {t['net']:>+6.2f}  {t['charges']:>7.0f} {t['pnl']:>+8.0f}")


def main():
    print(f"SCALPING: SL {SL_PCT}%  TP {TP_PCT}%  max gap {MAX_GAP_PCT}% ...")
    stocks = [(name, load_stock_days(f)) for name, f in all_stock_files()]
    with open(LOG_FILE, "w", encoding="utf-8") as log:
        log.write(f"SCALPING  SL {SL_PCT}%  TP {TP_PCT}%\n")
        trades = backtest(stocks, log)

    show("SCALPING", trades)
    if trades:
        net = np.array([t["net"] for t in trades])
        equity = np.concatenate([[0.0], np.cumsum(net)])
        print(f"\nTrades        : {len(net)}")
        print(f"Win rate      : {100 * (net > 0).mean():.1f}%")
        print(f"Avg net/trade : {net.mean():+.3f}%")
        print(f"Total net     : {net.sum():+.2f}%")
        print(f"Max drawdown  : {(np.maximum.accumulate(equity) - equity).max():.2f}%")
        print(f"Total charges : Rs {sum(t['charges'] for t in trades):,.0f}")
        print(f"Net P&L       : Rs {sum(t['pnl'] for t in trades):+,.0f}  "
              f"(Rs {CAPITAL:,} at {LEVERAGE}x, not reinvested)")
    print(f"\nDaily log saved to {LOG_FILE}")


if __name__ == "__main__":
    main()
