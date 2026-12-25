"""
Backtest - First 1-minute candle, 50% retrace strategy (SELL and BUY setups)
----------------------------------------------------------------------------
DATA (one parquet file per stock, same file name in both folders, e.g. RELIANCE.parquet)
    DIR_5MIN   folder with 5-min candles  (whole day, index = candle START time, columns Open High Low Close Volume)
    DIR_1MIN   folder with 1-min candles  (only 09:15-09:19, same columns)
    Set the folder paths in the "FOLDER PATHS" block near the top of this file (DIR_5MIN, DIR_1MIN, OUT_DIR).

STRATEGY
    First 1-min candle of the day (09:15):
      SELL setup: Open == High.  The first candle must CLOSE BELOW the previous day's Low (PREV_DAY_FILTER).
                  Wait for price to trade below the first candle's Low,
                  then for price to retrace UP to the 50% level = (High + Low) / 2.  SELL there.
      BUY  setup: Open == Low.   The first candle must CLOSE ABOVE the previous day's High (PREV_DAY_FILTER).
                  Wait for price to trade above the first candle's High,
                  then for price to retrace DOWN to the 50% level.  BUY there.
    Previous day High/Low = High/Low of the stock's previous trading day in the 5-min file (whole day).
    A stock-day with no previous day in the data (e.g. the first day of the file) is skipped.
    One trade per stock per day is found first; then (ONE_TRADE_PER_DAY = True) only ONE trade per day is kept
    across all stocks.

PICK RULE (which stock is traded when several stocks trigger on the same day)
    The FIRST stock to enter that day is traded, all other stocks are ignored. "First" = earliest entry time.
    If several entered in the same candle (common at 09:20, because 5-min candles do not tell the order inside the
    candle), TIE_BREAK decides: "volume" = highest first-candle volume, "symbol" = alphabetical.
    All candidate trades are still saved in trades_all.log so you can inspect or change the rule.
    Set ONE_TRADE_PER_DAY = False (or pass --all-trades) to take every stock's trade.

HOW THE PRICE PATH IS BUILT
    09:16 - 09:19 : 1-min candles (exact order of events)
    09:20 onwards : 5-min candles (the 5-min candle starting 09:15 is NOT used - the 1-min data covers it)

EXITS (you did not specify them - these are the defaults, all changeable)
    Stop-loss : first candle's opposite extreme (SELL: first High, BUY: first Low)  [--stop first]
                or a fixed percent of the entry price                               [--stop pct --stop-pct 0.5]
    Target    : --target-r 2  means 2 x the risk (entry-to-stop distance). 0 = no target, exit at the time exit only.
    Time exit : close of the last candle before --exit-time (default 15:15)

CONSERVATIVE RULES (a candle only has O/H/L/C, the order of events inside it is unknown)
    * If one candle touches both stop and target  -> the STOP is assumed to be hit first.
    * On the entry candle only the stop is checked (we cannot know the target move came after the entry).
    * If the candle that breaks the level also reaches the 50% level, the entry is skipped (counted as "ambiguous")
      and the strategy waits for the next touch.  Use --same-bar-entry to take those trades anyway (optimistic).
    * Gaps: a candle that opens beyond a stop/target exits at its open price, not at the level.
      An entry candle that opens beyond the 50% level fills at its open.

USAGE
    python backtest_first_candle.py
    python backtest_first_candle.py --target-r 1.5 --stop pct --stop-pct 0.6 --capital 100000 --cost-pct 0.05
    python backtest_first_candle.py --only RELIANCE,TCS --from 2026-01-01 --to 2026-06-30 --workers 4

OUTPUT (OUT_DIR, default ./backtest_results/)
    backtest.log       run settings + full summary (same text as the screen)
    trades.log         the trades taken (one per day when ONE_TRADE_PER_DAY is on)
    trades_all.log     every candidate trade of every stock (before the one-per-day pick)
    per_stock.log      summary per stock
    equity_daily.log   net P&L per day and cumulative
    (no CSV files are written)
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────
# FOLDER PATHS - EDIT THESE
# ─────────────────────────────────────────────
DIR_5MIN = Path(__file__).resolve().parents[2] / "Stocks-database" / "fno_merged_data"
DIR_1MIN = Path(__file__).resolve().parent / "nse_1min_first5_data" / "stocks"
OUT_DIR = r"./backtest_results"

TIE_BREAK = "volume"               # when several stocks enter in the SAME candle: "volume" = highest first-candle volume, "symbol" = alphabetical
PREV_DAY_FILTER = True             # BUY only if the first 1-min candle CLOSES above the previous day's High;
                                   # SELL only if it CLOSES below the previous day's Low
ONE_TRADE_PER_DAY = True           # True: only ONE trade per day across ALL stocks (see PICK RULE in the docstring)

EPS = 1e-6
FIRST_MIN = 9 * 60 + 15            # 09:15 (minute of the day)
ONE_MIN_LAST = 9 * 60 + 19         # last 1-min candle used (09:19)
FIVE_MIN_FIRST = 9 * 60 + 20       # first 5-min candle used (09:20)


# ─────────────────────────────────────────────
# core: one stock, one day
# ─────────────────────────────────────────────
def simulate_day(m1, m5, cfg, prev):
    """m1: arrays of the day's 1-min candles (min, o, h, l, c);  m5: same for 5-min candles.
    prev: (previous day High, previous day Low) or None.
    Returns (trade_dict | None, reason_string)."""
    # ---- first candle -------------------------------------------------
    if len(m1["min"]) == 0 or m1["min"][0] != FIRST_MIN:
        return None, "no_first_candle"
    fo, fh, fl = m1["o"][0], m1["h"][0], m1["l"][0]
    if fh - fl < EPS:
        return None, "flat_first_candle"
    if abs(fo - fh) < EPS:
        side = "SELL"
    elif abs(fo - fl) < EPS:
        side = "BUY"
    else:
        return None, "no_setup"

    # ---- previous-day filter: first candle must CLOSE beyond the previous day's range ----
    fc = m1["c"][0]
    if cfg["prev_day_filter"]:
        if prev is None:
            return None, "no_prev_day"
        if side == "BUY" and not fc > prev[0] + EPS:
            return None, "close_not_above_prev_high"
        if side == "SELL" and not fc < prev[1] - EPS:
            return None, "close_not_below_prev_low"

    # ---- price path: 1-min 09:16-09:19, then 5-min from 09:20 ----------
    k1 = (m1["min"] > FIRST_MIN) & (m1["min"] <= ONE_MIN_LAST)
    k5 = (m5["min"] >= FIVE_MIN_FIRST) & (m5["min"] < cfg["exit_min"])
    o = np.concatenate([m1["o"][k1], m5["o"][k5]])
    h = np.concatenate([m1["h"][k1], m5["h"][k5]])
    l = np.concatenate([m1["l"][k1], m5["l"][k5]])
    c = np.concatenate([m1["c"][k1], m5["c"][k5]])
    t = np.concatenate([m1["min"][k1], m5["min"][k5]])
    if len(o) == 0:
        return None, "no_bars"

    # ---- mirror SELL into a BUY so one piece of logic serves both -------
    # (prices are negated, High and Low swap).  P&L per share in the mirrored world == real P&L per share.
    sgn = 1.0
    if side == "SELL":
        sgn = -1.0
        fh, fl = -fl, -fh
        o, h, l, c = -o, -l, -h, -c
    mid = (fh + fl) / 2.0

    # ---- wait for the break, then the retrace ---------------------------
    state, entry_i, ambiguous, same_bar = 0, None, False, False
    for i in range(len(o)):
        if state == 0:
            if h[i] > fh + EPS:                    # price traded beyond the first candle's extreme
                state = 1
                if l[i] <= mid + EPS:              # break and retrace inside the same candle -> order unknown
                    ambiguous = True
                    if cfg["same_bar_entry"]:
                        entry_i, same_bar = i, True
                        break
            continue
        if l[i] <= mid + EPS:                      # retrace touched the 50% level
            entry_i = i
            break

    if entry_i is None:
        return None, "ambiguous_skipped" if ambiguous else "no_entry"

    entry = min(o[entry_i], mid)                   # candle opened below the level -> filled at the open
    if cfg["stop"] == "pct":
        stop = entry - abs(entry) * cfg["stop_pct"] / 100.0     # always below the entry in the mirrored world
    else:
        stop = fl                                  # first candle's Low (BUY) / High (SELL, mirrored)
    risk = entry - stop
    if risk <= EPS:
        return None, "entry_beyond_stop"
    target = entry + cfg["target_r"] * risk if cfg["target_r"] > 0 else None

    # ---- manage the trade -------------------------------------------------
    exit_px, exit_reason, exit_i = c[-1], "time", len(o) - 1
    if l[entry_i] <= stop + EPS:                   # entry candle: only the stop can be confirmed
        exit_px, exit_reason, exit_i = stop, "stop", entry_i
    else:
        for j in range(entry_i + 1, len(o)):
            if o[j] <= stop + EPS:                 # gap through the stop
                exit_px, exit_reason, exit_i = o[j], "stop", j
                break
            if l[j] <= stop + EPS:                 # stop is checked before target (conservative)
                exit_px, exit_reason, exit_i = stop, "stop", j
                break
            if target is not None:
                if o[j] >= target - EPS:           # gap through the target
                    exit_px, exit_reason, exit_i = o[j], "target", j
                    break
                if h[j] >= target - EPS:
                    exit_px, exit_reason, exit_i = target, "target", j
                    break

    pnl_share = exit_px - entry                    # same in real and mirrored world
    real_entry, real_exit = sgn * entry, sgn * exit_px
    qty = int(cfg["capital"] // real_entry) if cfg["capital"] > 0 else 1
    if qty < 1:
        return None, "qty_zero"
    cost = real_entry * cfg["cost_pct"] / 100.0    # round-trip cost per share
    net_share = pnl_share - cost

    return {
        "side": side,
        "first_volume": int(m1["v"][0]),
        "first_close": fc,
        "prev_high": prev[0] if prev else np.nan, "prev_low": prev[1] if prev else np.nan,
        "first_open": fo, "first_high": float(fh if sgn > 0 else -fl), "first_low": float(fl if sgn > 0 else -fh),
        "level_50": sgn * mid,
        "entry_time": f"{t[entry_i] // 60:02d}:{t[entry_i] % 60:02d}",
        "entry": round(real_entry, 2),
        "stop": round(sgn * stop, 2),
        "target": round(sgn * target, 2) if target is not None else np.nan,
        "exit_time": f"{t[exit_i] // 60:02d}:{t[exit_i] % 60:02d}",
        "exit": round(real_exit, 2),
        "exit_reason": exit_reason,
        "qty": qty,
        "r_multiple": round(pnl_share / risk, 3),
        "ret_pct": round(net_share / real_entry * 100, 3),
        "pnl_rs": round(net_share * qty, 2),
        "entry_candle_ambiguous": same_bar,
    }, "traded"


# ─────────────────────────────────────────────
# one stock: all days
# ─────────────────────────────────────────────
def _arrays(df):
    idx = df.index
    return {
        "min": (idx.hour * 60 + idx.minute).to_numpy(),
        "o": df["Open"].to_numpy(float), "h": df["High"].to_numpy(float),
        "l": df["Low"].to_numpy(float), "c": df["Close"].to_numpy(float),
        "v": df["Volume"].to_numpy(float),
    }


def _slice(arr, a, b):
    return {k: v[a:b] for k, v in arr.items()}


def backtest_stock(args):
    sym, p5, p1, cfg = args
    stats = {}
    trades = []
    try:
        d5, d1 = pd.read_parquet(p5), pd.read_parquet(p1)
    except Exception as e:
        return sym, [], {"read_error": 1}, str(e)
    for d in (d5, d1):
        d.sort_index(inplace=True)
    # previous trading day's High / Low per day, from the FULL 5-min history (before any --from/--to cut)
    daily = d5.groupby(d5.index.normalize()).agg(H=("High", "max"), L=("Low", "min"))
    prev_map = {}
    for i in range(1, len(daily)):
        prev_map[daily.index[i].to_datetime64()] = (float(daily["H"].iloc[i - 1]), float(daily["L"].iloc[i - 1]))
    if cfg["from"]:
        d5, d1 = d5[d5.index.date >= cfg["from"]], d1[d1.index.date >= cfg["from"]]
    if cfg["to"]:
        d5, d1 = d5[d5.index.date <= cfg["to"]], d1[d1.index.date <= cfg["to"]]

    a5, a1 = _arrays(d5), _arrays(d1)
    days5, days1 = d5.index.normalize().to_numpy(), d1.index.normalize().to_numpy()

    def bounds(days):
        out = {}
        if len(days) == 0:
            return out
        edges = np.flatnonzero(days[1:] != days[:-1]) + 1
        starts = np.concatenate([[0], edges])
        ends = np.concatenate([edges, [len(days)]])
        for s, e in zip(starts, ends):
            out[days[s]] = (s, e)
        return out

    b5, b1 = bounds(days5), bounds(days1)
    for day, (s1, e1) in b1.items():
        if day not in b5:
            stats["no_5min_day"] = stats.get("no_5min_day", 0) + 1
            continue
        s5, e5 = b5[day]
        trade, reason = simulate_day(_slice(a1, s1, e1), _slice(a5, s5, e5), cfg, prev_map.get(day))
        stats[reason] = stats.get(reason, 0) + 1
        if trade:
            trade.update(symbol=sym, date=pd.Timestamp(day).date().isoformat())
            trades.append(trade)
    return sym, trades, stats, None


# ─────────────────────────────────────────────
# reporting
# ─────────────────────────────────────────────
_log_file = None


def log(msg=""):
    """Print to the screen AND write to backtest.log."""
    print(msg)
    if _log_file is not None:
        _log_file.write(str(msg) + "\n")
        _log_file.flush()


def write_log_table(df, path, title):
    """Write a DataFrame as a readable fixed-width text table (.log file)."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{title}  ({len(df):,} rows)\n")
        f.write("=" * 100 + "\n")
        f.write(df.to_string(index=False) + "\n")


def summarize(df, label):
    if df.empty:
        log(f"{label}: no trades")
        return
    wins, loss = df[df["pnl_rs"] > 0], df[df["pnl_rs"] <= 0]
    gp, gl = wins["pnl_rs"].sum(), -loss["pnl_rs"].sum()
    pf = gp / gl if gl > 0 else float("inf")
    log(f"{label:<10} trades {len(df):>6} | win {len(wins) / len(df) * 100:5.1f}% | avg R {df['r_multiple'].mean():6.3f} | "
          f"avg ret {df['ret_pct'].mean():6.3f}% | PF {pf:5.2f} | net P&L {df['pnl_rs'].sum():>12,.0f}")


def max_drawdown(daily_pnl):
    cum = daily_pnl.cumsum()
    return float((cum - cum.cummax()).min())


def parse_args():
    p = argparse.ArgumentParser(description="Backtest: first 1-min candle + 50% retrace (SELL / BUY)")
    p.add_argument("--dir-5min", default=DIR_5MIN, help="(optional) overrides DIR_5MIN set in the code")
    p.add_argument("--dir-1min", default=DIR_1MIN, help="(optional) overrides DIR_1MIN set in the code")
    p.add_argument("--out", default=OUT_DIR, help="(optional) overrides OUT_DIR set in the code")
    p.add_argument("--only", help="comma-separated symbols")
    p.add_argument("--limit", type=int, help="only the first N stocks")
    p.add_argument("--from", dest="from_date", help="YYYY-MM-DD")
    p.add_argument("--to", dest="to_date", help="YYYY-MM-DD")
    p.add_argument("--stop", choices=["first", "pct"], default="first", help="first = first candle's opposite extreme; pct = fixed percent")
    p.add_argument("--stop-pct", type=float, default=0.5, help="stop distance in percent of entry (with --stop pct)")
    p.add_argument("--target-r", type=float, default=2.0, help="target as multiple of the risk; 0 = no target")
    p.add_argument("--exit-time", default="15:15", help="time exit HH:MM (default 15:15)")
    p.add_argument("--capital", type=float, default=100000, help="capital per trade for quantity (0 = 1 share)")
    p.add_argument("--cost-pct", type=float, default=0.0, help="round-trip cost in percent of trade value (brokerage, STT, slippage)")
    p.add_argument("--same-bar-entry", action="store_true", help="take trades where the break and the retrace are in the same candle (optimistic)")
    p.add_argument("--no-prev-day-filter", action="store_true", help="turn the previous-day High/Low filter off")
    p.add_argument("--all-trades", action="store_true", help="take every stock's trade (turns ONE_TRADE_PER_DAY off)")
    p.add_argument("--workers", type=int, default=1, help="parallel processes")
    return p.parse_args()


def main():
    global _log_file
    a = parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _log_file = open(out / "backtest.log", "w", encoding="utf-8")
    log(f"Backtest run: {datetime.now():%Y-%m-%d %H:%M:%S}")
    h, m = map(int, a.exit_time.split(":"))
    cfg = {
        "stop": a.stop, "stop_pct": a.stop_pct, "target_r": a.target_r, "exit_min": h * 60 + m,
        "prev_day_filter": PREV_DAY_FILTER and not a.no_prev_day_filter, "capital": a.capital, "cost_pct": a.cost_pct, "same_bar_entry": a.same_bar_entry,
        "from": datetime.strptime(a.from_date, "%Y-%m-%d").date() if a.from_date else None,
        "to": datetime.strptime(a.to_date, "%Y-%m-%d").date() if a.to_date else None,
    }
    d5, d1 = Path(a.dir_5min), Path(a.dir_1min)
    f5 = {p.stem: p for p in d5.glob("*.parquet")}
    f1 = {p.stem: p for p in d1.glob("*.parquet")}
    if not f5 or not f1:
        raise SystemExit(f"No parquet files found (5min: {len(f5)}, 1min: {len(f1)})")
    syms = sorted(set(f5) & set(f1))
    if a.only:
        want = {s.strip().upper() for s in a.only.split(",")}
        syms = [s for s in syms if s.upper() in want]
    if a.limit:
        syms = syms[: a.limit]
    log(f"5-min files: {len(f5)} | 1-min files: {len(f1)} | in both: {len(set(f5) & set(f1))} | testing: {len(syms)}")
    log(f"Previous-day filter: {'ON (BUY: first candle closes above prev day High, SELL: closes below prev day Low)' if cfg['prev_day_filter'] else 'OFF'}")
    log(f"Stop: {cfg['stop']}{f' {a.stop_pct}%' if a.stop == 'pct' else ''} | target: {a.target_r}R | time exit {a.exit_time} | "
          f"capital/trade {a.capital:,.0f} | cost {a.cost_pct}% | same-bar entry: {a.same_bar_entry}")

    jobs = [(s, f5[s], f1[s], cfg) for s in syms]
    all_trades, all_stats, errors = [], {}, []
    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            results = list(ex.map(backtest_stock, jobs, chunksize=4))
    else:
        results = map(backtest_stock, jobs)
    for n, (sym, trades, stats, err) in enumerate(results, 1):
        if err:
            errors.append((sym, err))
        all_trades += trades
        for k, v in stats.items():
            all_stats[k] = all_stats.get(k, 0) + v
        if n % 100 == 0:
            log(f"  {n}/{len(jobs)} stocks done")

    log("\n" + "=" * 100)
    log("STOCK-DAYS BY OUTCOME (before the one-per-day pick)")
    for k, v in sorted(all_stats.items(), key=lambda kv: -kv[1]):
        log(f"  {k:<22} {v:>8,}")
    if errors:
        log(f"  files that could not be read: {len(errors)} (first: {errors[0]})")

    if not all_trades:
        log("\nNo trades.")
        return
    df = pd.DataFrame(all_trades)
    cols = ["symbol", "date", "side", "entry_time", "entry", "stop", "target", "exit_time", "exit", "exit_reason",
            "qty", "r_multiple", "ret_pct", "pnl_rs", "first_volume", "first_open", "first_close", "prev_high", "prev_low", "first_high", "first_low", "level_50",
            "entry_candle_ambiguous"]
    # earliest entry first; ties (same candle) -> TIE_BREAK; then symbol name (so the result is repeatable)
    if TIE_BREAK == "symbol":
        df = df[cols].sort_values(["date", "entry_time", "symbol"]).reset_index(drop=True)
    else:
        df = df[cols].sort_values(["date", "entry_time", "first_volume", "symbol"], ascending=[True, True, False, True]).reset_index(drop=True)
    write_log_table(df, out / "trades_all.log", "ALL CANDIDATE TRADES (before the one-per-day pick)")
    n_candidates = len(df)
    if ONE_TRADE_PER_DAY and not a.all_trades:
        first_time = df.groupby("date")["entry_time"].transform("min")
        tied = df[df["entry_time"] == first_time].groupby("date").size()
        n_tied = int((tied > 1).sum())
        df = df.drop_duplicates("date", keep="first").reset_index(drop=True)
        log(f"\nOne trade per day: {n_candidates:,} candidate trades -> {len(df):,} taken (first stock to enter each day)")
        if n_tied:
            log(f"  {n_tied:,} day(s) had 2+ stocks entering in the same candle - the order inside a candle is unknown, "
                f"so TIE_BREAK = '{TIE_BREAK}' decided those days.")
    write_log_table(df, out / "trades.log", "TRADES TAKEN")
    per_day = df.groupby("date").size()
    log(f"Check: {len(df):,} trades on {len(per_day):,} days | most trades on any single day: {int(per_day.max())}"
        + ("" if (ONE_TRADE_PER_DAY and not a.all_trades) else "  (one-per-day is OFF)"))

    log("\n" + "=" * 100)
    log("RESULTS")
    summarize(df, "ALL")
    summarize(df[df["side"] == "SELL"], "SELL")
    summarize(df[df["side"] == "BUY"], "BUY")
    log("\nBy exit reason:")
    for reason, g in df.groupby("exit_reason"):
        log(f"  {reason:<8} {len(g):>6} trades ({len(g) / len(df) * 100:4.1f}%) | avg R {g['r_multiple'].mean():6.3f} | P&L {g['pnl_rs'].sum():>12,.0f}")

    daily = df.groupby("date")["pnl_rs"].sum()
    eq = pd.DataFrame({"pnl_rs": daily, "cum_pnl_rs": daily.cumsum()})
    write_log_table(eq.round(2).reset_index(), out / "equity_daily.log", "DAILY NET P&L")
    log(f"\nTrading days: {len(daily)} | avg trades/day: {len(df) / len(daily):.1f} | "
          f"best day {daily.max():,.0f} | worst day {daily.min():,.0f} | max drawdown {max_drawdown(daily):,.0f}")

    ps = df.groupby("symbol").agg(trades=("pnl_rs", "size"), win_pct=("pnl_rs", lambda s: (s > 0).mean() * 100),
                                  avg_r=("r_multiple", "mean"), net_pnl=("pnl_rs", "sum")).sort_values("net_pnl", ascending=False)
    write_log_table(ps.round(2).reset_index(), out / "per_stock.log", "SUMMARY PER STOCK")

    amb = int(df["entry_candle_ambiguous"].sum())
    if amb:
        log(f"\nNote: {amb} trade(s) came from candles where the break and the retrace happened in the same candle "
              f"(only present because of --same-bar-entry).")
    skipped = all_stats.get("ambiguous_skipped", 0)
    if skipped:
        log(f"Note: {skipped:,} stock-days were skipped as ambiguous (break + retrace in one candle, no later touch). "
              f"Compare with --same-bar-entry to see how much it matters.")
    log(f"\nLog files saved in {out}: backtest.log, trades.log, trades_all.log, per_stock.log, equity_daily.log")


if __name__ == "__main__":
    main()