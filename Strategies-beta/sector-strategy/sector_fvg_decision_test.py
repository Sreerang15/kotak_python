"""
LOCKED V4 + MOVE-CAP TEST (single file, no other scripts needed).

Locked v4: sector index pick + FVG entry + previous day filter + PVT top-N watch list.
Variation: at the time of entry, if the stock has already moved more than MAX_MOVE_PCT from its previous
close (measured at the entry price, "moved" column in the log), that entry is skipped. A later entry of the
same stock, or another stock, can still be taken. MOVE_BY = "abs" counts a move either way,
"direction" counts only a move in the trade direction.

RUN:  python sector_fvg_movecap_test.py      (needs ./index-data and ./sector-data)
      pip install pandas numpy pyarrow
"""
import glob
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd

# ───────────────────────── CONFIG ─────────────────────────
INDEX_DIR = "./index-data"
STOCK_ROOT = "./sector-data"
LOG_FILE = "movecap_test.log"
WRITE_LOG = True                     # False = do not write the daily log file

MIN_MOVE_PCT = 1.0
TREND_DAYS = 10
MIN_SECTORS = 8
# range % = (previous day high - previous day low) / previous day close x 100
PREV_RANGE_PCT = None                # stock range ranking is OFF in the locked strategy (a number turns it on)
INDEX_RANGE_PCT = 2.0                # indices above this rank last. None = off
RESTRICT_TO_SECTORS_WITH_FOLDER = False
DECISION_START_HM = 9 * 60 + 40      # candle starting 09:40 closes at 09:45
CHECK_HM = DECISION_START_HM + 5

FVG_START_HM = 9 * 60 + 25
FVG_THRESHOLD_PCT = 0.0
FVG_LAST_ENTRY_HM = 14 * 60 + 45
ENTRY_TRIGGER_CANDLES = 1
RETEST_MAX_WAIT_CANDLES = None
STOCK_LATE_ENTRY = True
STOCK_SELECT_BY = "first_trigger"    # or "move"
STOCK_GAP_PCT = 1                    # None = off
STOCK_GAP_ACTION = "demote"          # or "exclude"
STOCK_TS_IS_CANDLE_END = False

SL_PCT = 3.0
TP_PCT = 1.5
BREAKOUT_CANDLE_STOP = True          # stop also counts inside the entry candle
RANK_MODE = "pvt_top_n"               # v4: top PVT stocks watched. "locked" = the v3 ranking
MAX_MOVE_PCT = None                  # skip an entry if the stock has already moved more than this % from its
                                     # previous close at the entry price. None = off (v4)
MOVE_BY = "abs"                      # "abs": a move either way counts, "direction": only a move in the trade direction
PVT_TOP_N = 5                        # stocks watched per sector: the ones with the strongest PVT slope
PVT_SLOPE_OF = "per_volume"          # "raw" = slope of the PVT line as the indicator draws it
                                     # "per_volume" = that slope divided by the average candle volume up to 09:45
                                     #                (stops big-volume stocks winning just because they are big)
EXIT_HM = 15 * 60 + 15

# Charges, Kotak Neo Trade Free Plan, NSE equity intraday (check current rates)
CAPITAL = 100000                 # your money per trade, Rs
LEVERAGE = 1                     # 1 = no leverage. Quantity = whole shares that fit in CAPITAL x LEVERAGE
ORDERS_VIA_API = False           # True: Trade API orders, zero brokerage
BROKERAGE_FLAT = 10.0            # Rs per executed order ...
BROKERAGE_PCT = 0.05             # ... or this % of order value, whichever is lower
STT_SELL_PCT = 0.025             # sell side
EXCHANGE_PCT = 0.00297           # both sides
SEBI_PCT = 0.0001                # both sides
STAMP_BUY_PCT = 0.003            # buy side
GST_PCT = 18.0                   # on brokerage + exchange + SEBI
SLIPPAGE_PCT = 0.02              # assumed price slippage per round trip, not a broker charge

INDEX_TO_FOLDER = {
    "NIFTYAUTO": "Nifty_Auto", "NFTCONSDUR": "Nifty_Consumer_durables",
    "NIFTYFMCG": "Nifty_Fmcg", "NFTHEALTHC": "Nifty_Healthcare", "NIFTYIT": "Nifty_IT",
    "CNXMEDIA": "Nifty_Media", "CNXMETAL": "Nifty_Metal", "NIFTOILGAS": "Nifty_Oil_Gas",
    "NIFTYPHARMA": "Nifty_Pharma", "NIFTYPSUBANK": "Nifty_Psu_bank",
    "NIFPVTBANK": "Nifty_Pvt_Bank", "CNXREALTY": "Nifty_Realty",
}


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
    __slots__ = ("date", "O", "H", "L", "C", "V", "hm", "pc", "pdh", "pdl", "trend", "last")


def build_days(df):
    """5-min DataFrame -> {date_str: Day} with previous close and 10-day trend."""
    days, closes, prev_close, prev = {}, [], None, None
    for date, g in df.groupby(df.index.date):
        d = Day()
        d.date = str(date)
        d.O, d.H, d.L, d.C = (g[c].values.astype(float) for c in ("open", "high", "low", "close"))
        d.V = g["volume"].values.astype(float)
        d.hm = (g.index.hour * 60 + g.index.minute).values
        d.pc = prev_close
        d.pdh = float(prev.H.max()) if prev is not None else None
        d.pdl = float(prev.L.min()) if prev is not None else None
        prev = d
        d.trend = 0
        if len(closes) >= TREND_DAYS and prev_close is not None:
            d.trend = 1 if prev_close > np.mean(closes[-TREND_DAYS:]) else -1
        idx = np.where(d.hm < EXIT_HM)[0]
        d.last = int(idx[-1]) if len(idx) else -1
        days[d.date] = d
        prev_close = float(d.C[-1])
        closes.append(prev_close)
    return days


def load_index_days():
    files = defaultdict(list)
    for f in glob.glob(os.path.join(INDEX_DIR, "*_5min_*.csv")):
        m = re.match(r"(.+)_5min_(\d{4}-\d{2}-\d{2})\.csv$", os.path.basename(f))
        if m:
            files[m[1]].append(f)
    if not files:
        raise SystemExit(f"No index CSVs found in {INDEX_DIR}")
    return {sym: build_days(normalise_ohlc(pd.concat([pd.read_csv(f) for f in sorted(fl)],
                                                     ignore_index=True)))
            for sym, fl in files.items()}


def find_folder(sym):
    if not os.path.isdir(STOCK_ROOT):
        return None
    want = _norm(INDEX_TO_FOLDER.get(sym, sym))
    for name in os.listdir(STOCK_ROOT):
        if os.path.isdir(os.path.join(STOCK_ROOT, name)) and _norm(name) == want:
            return os.path.join(STOCK_ROOT, name)
    return None


_stock_cache = {}
PVT = {}       # id(Day) -> (slope of the PVT line up to the decision time, average candle volume then)


def slope(values):
    """Linear regression slope, x = 0, 1, 2 ..."""
    n = len(values)
    x = np.arange(n, dtype=float)
    denominator = n * (x * x).sum() - x.sum() ** 2
    return float((n * (x * values).sum() - x.sum() * values.sum()) / denominator) if denominator else 0.0


def add_pvt(days):
    """Price-volume trend, as in the Pine script:  vt = cum( change(close) / close[1] * volume )
    one continuous line over all days, like the chart."""
    dates = sorted(days)
    close = np.concatenate([days[x].C for x in dates])
    volume = np.concatenate([days[x].V for x in dates])
    step = np.zeros(len(close))
    step[1:] = np.diff(close) / close[:-1] * volume[1:]
    line = np.cumsum(step)
    n_early = (CHECK_HM - 555) // 5
    pos = 0
    for x in dates:
        d = days[x]
        n = len(d.C)
        early = d.hm < CHECK_HM
        ok = early.sum() == n_early and d.hm[0] == 555
        PVT[id(d)] = (slope(line[pos:pos + n][early]), float(d.V[early].mean())) if ok else None
        pos += n


def load_stock_days(path):
    if path not in _stock_cache:
        try:
            df = normalise_ohlc(pd.read_parquet(path), STOCK_TS_IS_CANDLE_END)
            days = build_days(df)
            add_pvt(days)
            _stock_cache[path] = days
        except Exception as e:
            print(f"  ! skipped {os.path.basename(path)}: {e}")
            _stock_cache[path] = {}
    return _stock_cache[path]


# ───────────────────────── STAGE 1 : INDEX ─────────────────────────
def decision_idx(d):
    w = np.where(d.hm == DECISION_START_HM)[0]
    return int(w[0]) if len(w) else None


def move_pct(d, i):
    return (d.C[i] - d.pc) / d.pc * 100.0 if d.pc else np.nan


def candle_filter(d, side):
    """First two 15-min candles (09:15-09:30, 09:30-09:45)."""
    a = np.where((d.hm >= 555) & (d.hm < 570))[0]
    b = np.where((d.hm >= 570) & (d.hm < 585))[0]
    if len(a) < 3 or len(b) < 3:
        return False
    o1, h1, l1, c1 = d.O[a[0]], d.H[a].max(), d.L[a].min(), d.C[a[-1]]
    o2, h2, l2, c2 = d.O[b[0]], d.H[b].max(), d.L[b].min(), d.C[b[-1]]
    if side == 1:
        return c1 > o1 and c2 > o2 and h2 > h1
    return c1 < o1 and c2 < o2 and l2 < l1


def is_wide(d, limit):
    """True if the previous day's range is above `limit` %."""
    if limit is None or d.pdh is None or not d.pc:
        return False
    return (d.pdh - d.pdl) / d.pc * 100 > limit


def index_signal(date, index_days):
    """Returns dict(sector, side) or None."""
    cands = {}
    for sym, days in index_days.items():
        d = days.get(date)
        if d is None or d.pc is None or d.trend == 0:
            continue
        i = decision_idx(d)
        if i is None:
            continue
        if RESTRICT_TO_SECTORS_WITH_FOLDER and find_folder(sym) is None:
            continue
        cands[sym] = (d, move_pct(d, i))
    if len(cands) < MIN_SECTORS:
        return None
    eligible = [s for s, (d, mv) in cands.items()
                if np.sign(mv) == d.trend and abs(mv) >= MIN_MOVE_PCT]
    if not eligible:
        return None
    sym = min(eligible, key=lambda s: (is_wide(cands[s][0], INDEX_RANGE_PCT), -abs(cands[s][1])))
    side = int(np.sign(cands[sym][1]))
    if not candle_filter(cands[sym][0], side):
        return None
    return dict(sector=sym, side=side)


# ───────────────────────── STAGE 2 : ENTRIES ─────────────────────────
def fvg_kind(d, i):
    thr = FVG_THRESHOLD_PCT / 100
    H, L, C = d.H, d.L, d.C
    if L[i] > H[i - 2] and C[i - 1] > H[i - 2] and (L[i] - H[i - 2]) / H[i - 2] > thr:
        return "bullish"
    if H[i] < L[i - 2] and C[i - 1] < L[i - 2] and (L[i - 2] - H[i]) / H[i] > thr:
        return "bearish"
    return None


def retest_entry(d, i, kind):
    """FVG on candle i -> retest -> trigger (right colour, more volume) -> break of trigger.
    Returns (entry_idx, fill) or None."""
    O, H, L, C, V, hm = d.O, d.H, d.L, d.C, d.V, d.hm
    n = len(C)
    bull = kind == "bullish"
    edge = L[i] if bull else H[i]
    retests = []
    for k in range(i + 1, n):
        if hm[k] >= FVG_LAST_ENTRY_HM:
            break
        triggered = (bool(retests) and retests[-1] == k - 1
                     and (C[k] > O[k] if bull else C[k] < O[k]) and V[k] > V[k - 1])
        is_retest = (L[k] < edge and C[k] > edge) if bull else (H[k] > edge and C[k] < edge)
        if RETEST_MAX_WAIT_CANDLES is not None and k > i + RETEST_MAX_WAIT_CANDLES:
            is_retest = False
        if triggered:
            level = H[k] if bull else L[k]
            for m in range(k + 1, min(k + 1 + ENTRY_TRIGGER_CANDLES, n)):
                if hm[m] >= FVG_LAST_ENTRY_HM:
                    return None
                if (O[m] > level) if bull else (O[m] < level):
                    return m, float(O[m])
                if (H[m] > level) if bull else (L[m] < level):
                    return m, float(level)
        if is_retest:
            retests.append(k)
    return None


def classify(d, i, side):
    """'quick', 'retest' or 'skip' for the FVG completed by candle i."""
    o, h, l, c = d.O[i], d.H[i], d.L[i], d.C[i]
    if (c > d.H[i - 1]) if side == 1 else (c < d.L[i - 1]):
        return "quick"
    body = abs(c - o)
    wick = h - max(o, c) if side == 1 else min(o, c) - l
    wrong_colour = c < o if side == 1 else c > o
    return "skip" if wick > body or wrong_colour else "retest"


def stock_entry(d, i0, side):
    """Earliest entry of the day in the index direction that passes all rules, or None."""
    if d.pdh is None:
        return None
    want = "bullish" if side == 1 else "bearish"
    best = None                                   # (order key, entry)
    for i in range(2, len(d.C)):
        if d.hm[i] < FVG_START_HM or fvg_kind(d, i) != want:
            continue
        action = classify(d, i, side)
        if action == "skip":
            continue
        if action == "quick":
            if d.hm[i] + 5 >= FVG_LAST_ENTRY_HM:
                continue
            j = max(i, i0) + 1                    # first candle after the fill
            if j > d.last:
                continue
            key = (j, 0, i)
            e = dict(j=j, fill=float(d.C[j - 1]), ehm=int(d.hm[j - 1]) + 5,
                     entry_candle=False, how="quick")
        else:
            r = retest_entry(d, i, want)
            if not r:
                continue
            ej, fill = r
            key = (ej, 1, i)
            if d.hm[ej] < CHECK_HM:               # triggered before the 09:45 check
                if not STOCK_LATE_ENTRY or d.last <= i0:
                    continue
                e = dict(j=i0 + 1, fill=float(d.C[i0]), ehm=CHECK_HM,
                         entry_candle=False, how="retest")
            else:
                e = dict(j=ej, fill=fill, ehm=int(d.hm[ej]) + 5,
                         entry_candle=True, how="retest")
        # previous day high / low filter, on the actual entry price
        if not (e["fill"] > d.pdh if side == 1 else e["fill"] < d.pdl):
            continue
        # already moved too far from the previous close at the time of entry
        if MAX_MOVE_PCT is not None and d.pc:
            move = (e["fill"] - d.pc) / d.pc * 100.0
            if (abs(move) if MOVE_BY == "abs" else side * move) > MAX_MOVE_PCT:
                continue
        if best is None or key < best[0]:
            best = (key, e)
    return best[1] if best else None


def pvt_strength(d, side):
    """PVT slope in the trade direction (positive = the PVT line is moving the way of the trade), or None."""
    v = PVT.get(id(d)) if d is not None else None
    if v is None:
        return None
    value = v[0] / v[1] if PVT_SLOPE_OF == "per_volume" and v[1] > 0 else v[0]
    return side * value


def pvt_leaders(sym, date, side):
    """Names of the sector's PVT_TOP_N stocks with the strongest PVT slope in the trade direction
    (buy: steepest rising, sell: steepest falling). Known at 09:45."""
    folder = find_folder(sym)
    scores = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.parquet"))) if folder else []:
        strength = pvt_strength(load_stock_days(f).get(date), side)
        if strength is not None and strength > 0:
            scores[os.path.splitext(os.path.basename(f))[0]] = strength
    return set(sorted(scores, key=scores.get, reverse=True)[:PVT_TOP_N])


def pick_stocks(sym, date, side):
    """All stocks of the sector that pass every filter, elected one first."""
    folder = find_folder(sym)
    if folder is None:
        return []
    passing = []
    for f in sorted(glob.glob(os.path.join(folder, "*.parquet"))):
        d = load_stock_days(f).get(date)
        if d is None:
            continue
        i0 = decision_idx(d)
        if i0 is None:
            continue
        gap = (d.O[0] - d.pc) / d.pc * 100.0 if d.pc else np.nan
        gapped = STOCK_GAP_PCT is not None and np.isfinite(gap) and side * gap > STOCK_GAP_PCT
        if gapped and STOCK_GAP_ACTION == "exclude":
            continue
        entry = stock_entry(d, i0, side)
        if entry is None or quantity(entry["fill"]) < 1:
            continue
        passing.append(dict(name=os.path.splitext(os.path.basename(f))[0], day=d,
                            move=move_pct(d, i0), entry=entry, gapped=gapped,
                            wide=is_wide(d, PREV_RANGE_PCT)))

    def move_key(s):
        return -side * s["move"] if np.isfinite(s["move"]) else 0.0

    for s in passing:
        s["pvt"] = pvt_strength(s["day"], side)
    if RANK_MODE == "pvt_top_n":
        leaders = pvt_leaders(sym, date, side)
        passing = [s for s in passing if s["name"] in leaders]
    if STOCK_SELECT_BY == "first_trigger":
        passing.sort(key=lambda s: (s["wide"], s["gapped"], s["entry"]["ehm"], move_key(s)))
    else:
        passing.sort(key=lambda s: (s["wide"], s["gapped"], move_key(s)))
    return passing


# ───────────────────────── EXIT ─────────────────────────
def quantity(price):
    """Whole shares that fit in CAPITAL x LEVERAGE at this price."""
    return int(CAPITAL * LEVERAGE // price)


def charges_rs(entry, exit_price, side, qty):
    """All charges in rupees for one round trip (entry order + exit order)."""
    first = qty * entry
    second = qty * exit_price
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
        first = e["entry_candle"] and j == e["j"]
        if not first:
            if side * (d.O[j] - sl) <= 0:
                ex, why = d.O[j], "SL (gap)"
                break
            if side * (d.O[j] - tp) >= 0:
                ex, why = d.O[j], "TP (gap)"
                break
        if (not first or BREAKOUT_CANDLE_STOP) and side * (adv[j] - sl) <= 0:
            ex, why = sl, "SL"
            break
        if side * (fav[j] - tp) >= 0:
            ex, why = tp, "TP"
            break
    else:
        j, ex, why = d.last, d.C[d.last], "15:15"
    qty = quantity(en)
    charges = charges_rs(en, ex, side, qty)
    pnl = side * (ex - en) * qty - charges - qty * en * SLIPPAGE_PCT / 100
    return dict(entry=en, exit=ex, exit_hm=int(d.hm[j]) + 5, reason=why, qty=qty,
                net=pnl / CAPITAL * 100, charges=charges, pnl=pnl)


# ───────────────────────── REPORT ─────────────────────────
def hm_str(m):
    return f"{m // 60}:{m % 60:02d}"


def max_move(d, e, side):
    """Best % move in the trade's favour from entry until 15:15, and when (ignores SL/TP)."""
    seg = (d.H if side == 1 else d.L)[e["j"]:d.last + 1]
    k = int(np.argmax(side * seg))
    pct = side * (seg[k] - e["fill"]) / e["fill"] * 100
    if pct <= 0:
        return 0.0, "-"
    return float(pct), hm_str(int(d.hm[e["j"] + k]))


def backtest(signals, log):
    trades = []
    for date, sig in signals:
        side = sig["side"]
        side_s = "BUY" if side == 1 else "SELL"
        passing = pick_stocks(sig["sector"], date, side)
        log.write(f"\n{date}  INDEX {sig['sector']}  {side_s}  index entry {hm_str(CHECK_HM)}\n")
        if not passing:
            log.write("  no stock passed\n")
            continue
        s = passing[0]
        t = exit_sim(s["day"], s["entry"], side)
        log.write(f"  ELECTED: {s['name']}  entry time {hm_str(s['entry']['ehm'])}  "
                  f"price {s['entry']['fill']:.2f}  qty {t['qty']}  exit {t['reason']} at {hm_str(t['exit_hm'])}  "
                  f"net {t['net']:+.2f}%  charges Rs {t['charges']:.0f}  P&L Rs {t['pnl']:+,.0f}\n")
        log.write(f"  ALL PASSED ({len(passing)}):\n")
        log.write(f"    {'stock':<14}{'entry':>6}{'price':>11}{'qty':>7}{'pvt slope':>12}{'moved':>8}{'max move':>10}{'at':>7}  result\n")
        for p in passing:
            e = p["entry"]
            pct, when = max_move(p["day"], e, side)
            reason = exit_sim(p["day"], e, side)["reason"]
            log.write(f"    {p['name']:<14}{hm_str(e['ehm']):>6}{e['fill']:>11.2f}{quantity(e['fill']):>7}"
                      f"{('-' if p['pvt'] is None else format(p['pvt'], '+.4g')):>12}"
                      f"{(e['fill'] - p['day'].pc) / p['day'].pc * 100:>+7.2f}%{pct:>+9.2f}%{when:>7}  {reason}\n")
        if not np.isnan(t["net"]):
            trades.append(dict(date=date, stock=s["name"], side=side_s, how=s["entry"]["how"],
                               entry_hm=s["entry"]["ehm"], **t))
    return trades


def show(title, trades):
    print(f"\n{title} - latest 10 trades")
    print(f"{'date':<11} {'stock':<12} {'side':<4} {'in':>5} {'entry':>10} {'qty':>6} {'out':>5} "
          f"{'exit':>10}  {'reason':<9} {'net%':>6}  {'charges':>7} {'P&L Rs':>8}  type")
    for t in trades[-10:]:
        print(f"{t['date']:<11} {t['stock']:<12} {t['side']:<4} {hm_str(t['entry_hm']):>5} "
              f"{t['entry']:>10.2f} {t['qty']:>6} {hm_str(t['exit_hm']):>5} {t['exit']:>10.2f}  "
              f"{t['reason']:<9} {t['net']:>+6.2f}  {t['charges']:>7.0f} {t['pnl']:>+8.0f}  {t['how']}")


def open_log(path, mode="w"):
    """The log file, or a throwaway sink when WRITE_LOG is False."""
    return open(path if WRITE_LOG else os.devnull, mode, encoding="utf-8")


# ───────────────────────── TEST ─────────────────────────
CAPS_TO_TEST = [2.0,3.0,4.0,5.0]                  # <-- the move limits (%) to compare against v4, e.g. [3.0, 4.0, 5.0]


def stats(trades):
    net = np.array([t["net"] for t in trades], dtype=float)
    if not len(net):
        return ["0", "-", "-", "-", "-", "-"]
    equity = np.concatenate([[0.0], np.cumsum(net)])
    return [str(len(net)), f"{100 * (net > 0).mean():.1f}%", f"{net.mean():+.3f}%",
            f"{net.sum():+.2f}%", f"{(np.maximum.accumulate(equity) - equity).max():.2f}%",
            f"{sum(t['pnl'] for t in trades):+,.0f}"]


def tables(results):
    names = ["Trades", "Win rate", "Avg net/trade", "Total net", "Max drawdown", "Net P&L Rs"]
    years = sorted({t["date"][:4] for trades in results.values() for t in trades})
    groups = [("ALL TRADES", lambda t: True)] + [(y, lambda t, y=y: t["date"].startswith(y)) for y in years]
    out = []
    for title, keep in groups:
        columns = [stats([t for t in trades if keep(t)]) for trades in results.values()]
        out.append(f"\n===== {title} =====")
        out.append(f"{'':<16}" + "".join(f"{k:>16}" for k in results))
        out += [f"{n:<16}" + "".join(f"{c[r]:>16}" for c in columns) for r, n in enumerate(names)]
    return "\n".join(out)


def main():
    global MAX_MOVE_PCT
    index_days = load_index_days()
    signals = []
    for date in sorted({d for days in index_days.values() for d in days}):
        sig = index_signal(date, index_days)
        if sig:
            signals.append((date, sig))

    versions = {"v4": (None, "movecap_test_v4.log")}
    for cap in CAPS_TO_TEST:
        versions[f"Cap {cap}%"] = (cap, f"movecap_test_{cap}.log")
    results = {}
    for name, (cap, log_file) in versions.items():
        MAX_MOVE_PCT = cap
        with open_log(log_file) as log:
            results[name] = backtest(signals, log)

    for name, trades in results.items():
        show(name.upper(), trades)
    header = f"SL {SL_PCT}%  TP {TP_PCT}%  PVT slope {PVT_SLOPE_OF}  top N {PVT_TOP_N}  move by {MOVE_BY}"
    text = tables(results)
    print(f"\n{header}\n{text}")
    for _, log_file in versions.values():
        with open_log(log_file, "a") as log:
            log.write(f"\n{header}\n{text}\n")


if __name__ == "__main__":
    main()