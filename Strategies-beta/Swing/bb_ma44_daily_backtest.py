"""
BOLLINGER + 44 MA TRIGGER CANDLE - daily timeframe, positional backtest

BUY   trigger : green daily candle whose low..high range contains BOTH the lower Bollinger band and the 44 MA,
                with the 44 MA rising over the last 5 days
      confirm : a later candle CLOSES above the trigger candle high
      entry   : price breaks above the CONFIRMATION candle high
      SL      : trigger candle low, or SL_PCT          target : TARGET_PCT from entry
SELL  trigger : red daily candle whose low..high range contains BOTH the upper Bollinger band and the 44 MA,
                with the 44 MA falling over the last 5 days
      confirm : a later candle CLOSES below the trigger candle low
      entry   : price breaks below the CONFIRMATION candle low
      SL      : trigger candle high, or SL_PCT         target : TARGET_PCT from entry

Signals use daily candles built from your 5-min data. Entry and exit are replayed on the 5-min candles,
so the order of events inside a day is known.
PORTFOLIO: one position at a time across all stocks. The next trade is taken only on a day AFTER the previous
exit. If several stocks enter the same day: earliest entry time, then the smaller SL distance.

RUN:  python bb_ma44_daily_backtest.py        (needs .parquet files, one per stock, in STOCK_ROOT)
      pip install pandas numpy pyarrow
"""
import glob
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ───────────────────────── CONFIG ─────────────────────────
STOCK_ROOT = Path(__file__).resolve().parents[2] / "Stocks-database" / "fno_merged_data"
TRADES_FILE = "bb_ma44_trades.csv"
TS_IS_CANDLE_END = False

BB_PERIOD = 20
BB_STD = 2.0
MA_PERIOD = 44
MA_TYPE = "sma"                  # "sma" or "ema"
MA_TREND_DAYS = 5                # MA rising (sell: falling) over these many days. 0 = off
MA_TREND_STRICT = True           # True = higher than the previous day on EVERY one of those days
                                 # False = only higher than it was MA_TREND_DAYS ago

SIDES = (1, -1)                  # (1,) = buy only, (-1,) = sell only
CONFIRM_WAIT_DAYS = 5            # trading days after the trigger in which a candle must close beyond it
CANCEL_ON_CLOSE_BEYOND_SL = True # drop the setup if, while waiting, a candle closes beyond the trigger SL side
ENTRY_VALID_DAYS = 1             # trading days after the confirmation candle in which the breakout must happen
CANCEL_IF_SL_FIRST = False       # True = drop the setup if the SL side breaks before the entry side
MAX_ENTRY_GAP_PCT = None         # e.g. 2.0 = skip if the open jumps more than this beyond the entry level
SL_PCT = 10                    # stop this % from the entry price, e.g. 3.0. None = trigger candle low / high
TARGET_PCT = 10.0                # target this % from the entry price. None = use REWARD_RISK x risk instead
REWARD_RISK = 2.0                # used only when TARGET_PCT is None
TRAIL_AFTER_TARGET = False       # True = do not exit at the target, trail the stop from there
TRAIL_PCT = 3.0                  # trailing stop this % below the best price (sell: above)
DYNAMIC_SL = False               # True = also move the SL up once in profit (settings below)
SL_TRAIL_START_PCT = 5.0         # start moving the SL once the trade is this % in profit
SL_TRAIL_PCT = 3.0               # then keep it this % below the best price (sell: above); it never moves back
MAX_HOLD_DAYS = None             # None = hold until SL or target
SPLIT_JUMP_PCT = 35.0            # overnight jump treated as unadjusted split/bonus: history restarts there

CAPITAL = 100000                 # Rs per trade

# Delivery costs, approximate. CHECK against your current Kotak Neo plan.
BROKERAGE_PCT = 0.20             # each side
STT_PCT = 0.10                   # each side
EXCHANGE_PCT = 0.00297           # each side
SEBI_PCT = 0.0001                # each side
STAMP_BUY_PCT = 0.015            # buy side
GST_PCT = 18.0                   # on brokerage + exchange + SEBI
DP_CHARGE = 20.0                 # Rs per trade
SLIPPAGE_PCT = 0.05              # per round trip


# ───────────────────────── DATA ─────────────────────────
def _norm(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def load_5min(path):
    df = pd.read_parquet(path)
    cols = {}
    for c in df.columns:
        cols.setdefault(_norm(c), c)
    tcol = next((cols[n] for n in ("ts", "datetime", "timestamp", "date", "time", "dt") if n in cols), None)
    idx = pd.DatetimeIndex(pd.to_datetime(df[tcol]) if tcol is not None else df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    if TS_IS_CANDLE_END:
        idx = idx - pd.Timedelta(minutes=5)
    out = pd.DataFrame({k: df[cols[k]].to_numpy(float) for k in ("open", "high", "low", "close")}, index=idx)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")].dropna()
    hm = out.index.hour * 60 + out.index.minute
    return out[(hm >= 555) & (hm <= 930)]


def add_signals(d):
    """Adds indicator columns and 'signal' (+1 buy trigger, -1 sell trigger, 0 none) to a daily frame."""
    c = d["close"]
    mid = c.rolling(BB_PERIOD).mean()
    sd = c.rolling(BB_PERIOD).std(ddof=0)          # same as TradingView
    d["lower"], d["upper"] = mid - BB_STD * sd, mid + BB_STD * sd
    if MA_TYPE == "ema":
        d["ma"] = c.ewm(span=MA_PERIOD, adjust=False, min_periods=MA_PERIOD).mean()
    else:
        d["ma"] = c.rolling(MA_PERIOD).mean()

    def inside(x):
        return (d["low"] <= x) & (x <= d["high"])

    buy = (c > d["open"]) & inside(d["lower"]) & inside(d["ma"])
    sell = (c < d["open"]) & inside(d["upper"]) & inside(d["ma"])
    if MA_TREND_DAYS:                              # includes the trigger day
        if MA_TREND_STRICT:
            step = d["ma"].diff()
            buy &= (step > 0).rolling(MA_TREND_DAYS).sum() == MA_TREND_DAYS
            sell &= (step < 0).rolling(MA_TREND_DAYS).sum() == MA_TREND_DAYS
        else:
            change = d["ma"] - d["ma"].shift(MA_TREND_DAYS)
            buy &= change > 0
            sell &= change < 0
    d["signal"] = np.where(buy, 1, np.where(sell, -1, 0))
    return d


# ───────────────────────── ENGINE ─────────────────────────
def net_pnl(side, entry, exit_price, qty):
    buy, sell = (entry, exit_price) if side == 1 else (exit_price, entry)
    turnover = (buy + sell) * qty
    fees = turnover * (BROKERAGE_PCT + EXCHANGE_PCT + SEBI_PCT) / 100
    cost = (fees * (1 + GST_PCT / 100) + turnover * STT_PCT / 100
            + buy * qty * STAMP_BUY_PCT / 100 + DP_CHARGE + entry * qty * SLIPPAGE_PCT / 100)
    return side * (exit_price - entry) * qty - cost


def close_trade(name, pos, price, reason, date, day_no):
    side, entry, qty = pos["side"], pos["entry"], pos["qty"]
    pnl = net_pnl(side, entry, price, qty)
    return dict(stock=name, side="BUY" if side == 1 else "SELL", trigger_date=pos["trigger_date"],
                entry_date=pos["entry_date"], entry_time=pos["entry_time"], entry=round(entry, 2), sl=round(pos["sl"], 2),
                target=round(pos["tp"], 2), confirm_date=pos["confirm_date"], exit_date=date, exit=round(price, 2), reason=reason,
                days=day_no - pos["day_no"], qty=qty, risk_pct=abs(entry - pos["sl"]) / entry * 100,
                pnl=pnl, net_pct=pnl / CAPITAL * 100)


def run_stock(name, bars):
    """bars: 5-min frame of one stock with no split-like jumps. Returns (closed trades, open positions)."""
    by_day = [(str(date), g[["open", "high", "low", "close"]].to_numpy(),
               (g.index.hour * 60 + g.index.minute).to_numpy())
              for date, g in bars.groupby(bars.index.date)]
    if len(by_day) < max(BB_PERIOD, MA_PERIOD) + 1:
        return [], []
    daily = add_signals(pd.DataFrame(
        [(a[0, 0], a[:, 1].max(), a[:, 2].min(), a[-1, 3]) for _, a, _ in by_day],
        columns=["open", "high", "low", "close"]))
    signal, high, low = daily["signal"].to_numpy(), daily["high"].to_numpy(), daily["low"].to_numpy()

    trades, positions, setup = [], [], None
    for n, (date, a, hm) in enumerate(by_day):
        if positions or setup:
            for k, (o, h, l, c) in enumerate(a):
                new = None
                if setup and setup["confirm_date"] is not None:
                    side, level, sl = setup["side"], setup["level"], setup["sl"]
                    fav, adv = (h, l) if side == 1 else (l, h)
                    if side * (fav - level) <= 0:
                        if CANCEL_IF_SL_FIRST and side * (adv - sl) <= 0:
                            setup = None
                    else:
                        gap_entry = side * (o - level) > 0
                        fill = o if gap_entry else level
                        too_far = (MAX_ENTRY_GAP_PCT is not None
                                   and side * (fill - level) / level * 100 > MAX_ENTRY_GAP_PCT)
                        qty = int(CAPITAL // fill)
                        if not too_far and qty >= 1:
                            if SL_PCT is not None:
                                sl = fill * (1 - side * SL_PCT / 100)
                            tp = (fill * (1 + side * TARGET_PCT / 100) if TARGET_PCT is not None
                                  else fill + side * REWARD_RISK * abs(fill - sl))
                            new = dict(side=side, entry=fill, sl=sl, tp=tp, stop=sl, trailing=False, best=fill,
                                       qty=qty, trigger_date=setup["date"], confirm_date=setup["confirm_date"],
                                       entry_date=date, entry_time=f"{hm[k] // 60:02d}:{hm[k] % 60:02d}",
                                       day_no=n)
                            positions.append(new)
                        setup = None

                for pos in list(positions):
                    side, stop, tp = pos["side"], pos["stop"], pos["tp"]
                    fav, adv = (h, l) if side == 1 else (l, h)
                    label = "TRAIL" if pos["trailing"] else "DYN SL" if stop != pos["sl"] else "SL"
                    fixed = not TRAIL_AFTER_TARGET
                    price = reason = None
                    entry_bar = pos is new
                    if not entry_bar and side * (o - stop) <= 0:
                        price, reason = o, label + " (gap)"
                    elif fixed and not entry_bar and side * (o - tp) >= 0:
                        price, reason = o, "TP (gap)"
                    elif side * (adv - stop) <= 0:          # stop first if one candle touches both
                        price, reason = stop, label
                    elif fixed and side * (fav - tp) >= 0:
                        price, reason = tp, "TP"
                    if reason is None:                      # move the stop; it applies from here on
                        pos["best"] = max(pos["best"], fav) if side == 1 else min(pos["best"], fav)
                        if not fixed and side * (fav - tp) >= 0:
                            pos["trailing"] = True
                        levels = []
                        if DYNAMIC_SL and side * (pos["best"] / pos["entry"] - 1) * 100 >= SL_TRAIL_START_PCT:
                            levels.append(pos["best"] * (1 - side * SL_TRAIL_PCT / 100))
                        if pos["trailing"]:
                            levels.append(pos["best"] * (1 - side * TRAIL_PCT / 100))
                        new = (max if side == 1 else min)([stop, *levels])
                        if new != stop:
                            pos["stop"] = new
                            if side * (c - new) <= 0:       # candle closed back through the new stop
                                price, reason = new, "TRAIL" if pos["trailing"] else "DYN SL"
                    if reason:
                        trades.append(close_trade(name, pos, price, reason, date, n))
                        positions.remove(pos)

        if MAX_HOLD_DAYS is not None:
            for pos in list(positions):
                if n - pos["day_no"] >= MAX_HOLD_DAYS:
                    trades.append(close_trade(name, pos, a[-1, 3], "TIME", date, n))
                    positions.remove(pos)
        confirmed_today = False
        if setup and setup["confirm_date"] is None:     # waiting for the confirmation candle
            d, close = setup["side"], a[-1, 3]
            if d * (close - setup["level"]) > 0:
                setup.update(level=high[n] if d == 1 else low[n], confirm_date=date, day_no=n)
                confirmed_today = True
            elif ((CANCEL_ON_CLOSE_BEYOND_SL and d * (close - setup["sl"]) < 0)
                  or n - setup["day_no"] >= CONFIRM_WAIT_DAYS):
                setup = None
        elif setup and n - setup["day_no"] >= ENTRY_VALID_DAYS:
            setup = None
        side = int(signal[n])
        if not confirmed_today and side in SIDES:     # a newer trigger replaces the pending one
            setup = dict(side=side, level=high[n] if side == 1 else low[n],
                         sl=low[n] if side == 1 else high[n], date=date, day_no=n, confirm_date=None)
    still_open = [dict(stock=name, entry_date=p["entry_date"], entry_time=p["entry_time"], risk_pct=abs(p["entry"] - p["sl"])
                       / p["entry"] * 100, exit_date="9999-12-31", reason="OPEN") for p in positions]
    return trades, still_open


def split_segments(bars):
    """Cuts the history where the overnight gap looks like an unadjusted corporate action."""
    day = bars.index.normalize()
    first = np.r_[False, day[1:] != day[:-1]]
    prev_close = bars["close"].shift().to_numpy()
    jump = first & (np.abs(bars["open"].to_numpy() / prev_close - 1) * 100 > SPLIT_JUMP_PCT)
    cuts = [0, *np.flatnonzero(jump), len(bars)]
    return [bars.iloc[a:b] for a, b in zip(cuts[:-1], cuts[1:])], [str(x.date()) for x in bars.index[jump]]


# ───────────────────────── REPORT ─────────────────────────
def summary(title, t):
    if t.empty:
        return f"\n===== {title} =====\nNo trades"
    t = t.sort_values("exit_date")
    equity = np.r_[0.0, np.cumsum(t["net_pct"].to_numpy())]
    wins, losses = t.net_pct[t.net_pct > 0], t.net_pct[t.net_pct <= 0]
    rows = [("Trades", len(t)),
            ("Win rate", f"{(t.net_pct > 0).mean() * 100:.1f}%"),
            ("Total net", f"{t.net_pct.sum():+.2f}%"),
            ("Avg net/trade", f"{t.net_pct.mean():+.2f}%"),
            ("Avg win", f"{wins.mean():+.2f}%" if len(wins) else "-"),
            ("Avg loss", f"{losses.mean():+.2f}%" if len(losses) else "-"),
            ("Max drawdown", f"{(np.maximum.accumulate(equity) - equity).max():.2f}%"),
            ("Profit factor", f"{wins.sum() / -losses.sum():.2f}" if losses.sum() else "-"),
            ("Avg SL distance", f"{t.risk_pct.mean():.2f}%"),
            ("Avg days held", f"{t.days.mean():.1f}"),
            ("Net P&L Rs", f"{t.pnl.sum():+,.0f}")]
    return f"\n===== {title} =====\n" + "\n".join(f"{k:<18}{v:>14}" for k, v in rows)


def one_at_a_time(candidates):
    """One position in the whole portfolio; the next entry must be on a day after the previous exit."""
    taken, free_after = [], ""
    for c in sorted(candidates, key=lambda c: (c["entry_date"], c["entry_time"], c["risk_pct"], c["stock"])):
        if c["entry_date"] > free_after:
            taken.append(c)
            free_after = c["exit_date"]
    return taken


def main():
    paths = {}                                          # a stock in two sector folders is tested once
    for f in sorted(glob.glob(os.path.join(STOCK_ROOT, "**", "*.parquet"), recursive=True)):
        paths.setdefault(os.path.splitext(os.path.basename(f))[0], f)
    if not paths:
        raise SystemExit(f"No parquet files found under {STOCK_ROOT}")

    candidates = []
    for name, path in paths.items():
        try:
            segments, jumps = split_segments(load_5min(path))
            if jumps:
                print(f"  ! {name}: split-like jump on {', '.join(jumps)} - history restarted there")
            for i, segment in enumerate(segments):
                closed, opened = run_stock(name, segment)
                candidates += closed
                if i == len(segments) - 1:          # positions cut off by a split are ignored
                    candidates += opened
        except Exception as e:
            print(f"  ! skipped {name}: {e}")

    taken = one_at_a_time(candidates)
    trades = [c for c in taken if c["reason"] != "OPEN"]
    print(f"\n{len(paths)} stocks tested. Setups that entered: {len(candidates)}, taken: {len(taken)}")
    for c in taken:
        if c["reason"] == "OPEN":
            print(f"Still open (not counted): {c['stock']} entered {c['entry_date']}")
    if not trades:
        print("No trades.")
        return
    t = pd.DataFrame(trades).sort_values(["entry_date", "stock"])
    t.to_csv(TRADES_FILE, index=False)

    print("\nLATEST 10 TRADES")
    cols = ["stock", "side", "entry_date", "entry", "sl", "target", "exit_date", "exit", "reason", "net_pct"]
    print(t[cols].tail(10).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(summary("ALL TRADES", t))
    print(summary("BUY", t[t.side == "BUY"]))
    print(summary("SELL", t[t.side == "SELL"]))
    for year in sorted(t.entry_date.str[:4].unique()):
        print(summary(year, t[t.entry_date.str.startswith(year)]))
    print(f"\nNet % is on Rs {CAPITAL:,} per trade, added up (not compounded).")
    print(f"All trades saved to {TRADES_FILE}")


if __name__ == "__main__":
    main()