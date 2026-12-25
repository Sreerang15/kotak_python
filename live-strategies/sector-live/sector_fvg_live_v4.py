"""
Kotak Neo - LOCKED V4 LIVE ALERTS (alerts only, no orders are placed)
----------------------------------------------------------------------
Install:   pip install kotakneoapi python-dotenv pandas numpy pyarrow
.env file next to this script:   CONSUMER_KEY=...   MOBILE_NUMBER=+91...   UCC=...
Optional symbols.txt (same format as your other scripts) gives the exact trading symbol of each stock.
Machine clock must be IST. Start any time before 09:15.

RUN        python sector_fvg_live_v4.py              live
CHECK      python sector_fvg_live_v4.py --check      after login: tests every index / stock / margin lookup, prints problems
REPLAY     python sector_fvg_live_v4.py --replay 2026-01-15 [--capital 100000]
           runs the SAME engine on a past day from ./index-data and ./sector-data, no login needed

STRATEGY (locked v4, same rules as sector_fvg_locked_v4.py)
  09:45  ALERT 1 - the index: biggest sector-index move >= 1% that agrees with the 10-day trend, confirmed by the
                   first two 15-min candles; an index whose previous-day range is > INDEX_RANGE_PCT ranks last.
  then   watch list: the PVT_TOP_N stocks of that sector with the steepest PVT slope (PVT = cum(change(close) /
         close[1] * volume), slope over the 5-min candles up to 09:45, divided by their average volume).
  until  14:45  ALERT 2 - the first stock entry. Bull shown, bear mirrored. Candle 3 = the candle completing an FVG:
         close > high of candle 2 -> quick entry at candle 3's close; otherwise retest rule (skip if wick > body or red).
         An entry that already happened before 09:45 is reported at 09:45. Entry price must be above the previous
         day high (sell: below the previous day low). Quantity comes from Kotak's margin API for CAPITAL.
  then   the script exits (one trade per day).

DATA (optimised)
  Kotak historical-candle API  : daily bars (previous close / high / low, 10-day trend) and 09:15-09:40 5-min bars,
                                 fetched once, throttled, so the script also works if started late.
  SFeed WebSocket              : the whole sector universe is subscribed from the start; candles from 09:45 on are
                                 built from ticks and closed by the clock, so a quiet stock cannot stall.
  Only the watch-list stocks are evaluated, and only when a candle closed or the forming candle made a new high/low.

DIFFERENCES FROM THE BACKTEST (know them)
  * Live takes the FIRST valid trigger; the backtest could skip an early gapped stock for a later one.
    Stocks entering at the same instant are separated by gap, then the bigger move.
  * Only stocks in the sector folders of your backtest are used. Candles after 09:45 come from ticks.
  * Index / stock candles from the API may differ slightly from the data your backtest used.
"""
import argparse
import ast
import asyncio
import glob
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time as dtime, timedelta
from types import SimpleNamespace

import logging

import numpy as np

for _name in ("neo_api_client", "neo_api_client.rest"):
    logging.getLogger(_name).setLevel(logging.CRITICAL)

try:                                  # pandas is only needed for --replay
    import pandas as pd
except ImportError:                   # pragma: no cover
    pd = None

# ───────────────────────── CONFIG ─────────────────────────
CAPITAL = 6000                       # Rs you will put in the trade
MARGIN_FALLBACK_LEVERAGE = 1.0       # used only if the margin API answer cannot be read
PROVISIONAL_MARGIN_RATIO = 0.20      # margin / order value (0.20 = 5x, what --check showed) used only to drop stocks
                                     # that are too expensive while scanning; the exact figure is fetched for the stock
                                     # that actually triggers, just before its alert
API_MIN_GAP_S = 1.1                  # seconds between historical-data calls (Kotak answers 429 below ~1 call/second)
PREFER_VENDOR_CANDLES = False        # False: if the script started before 09:15 the 09:15-09:40 candles come from ticks
                                     # (no API calls at 09:45). True: fetch them from the historical API instead (slower)
PRODUCT = "MIS"                      # intraday
SYMBOLS_FILE = "./symbols.txt"
INDEX_DIR = "./index-data"           # replay only
STOCK_ROOT = "./sector-data"         # replay only

ALERT_LOG_FILE = "./alerts.log"
DEBUG_LOG_FILE = "./debug.log"
BEEP = True

CANDLE_MINUTES = 5
DECISION_TIME = dtime(9, 45)         # index + watch list are decided on candles closed by this time
DECISION_DELAY_S = 3                 # wait this long after 09:45:00 before asking for the 09:40 candle
INDEX_WAIT_S = 45                    # how long to wait for the 09:40 index candle to appear
LAST_ENTRY_TIME = dtime(14, 45)      # no entry alerts from this time

MIN_MOVE_PCT = 1.0
TREND_DAYS = 10
MIN_SECTORS = 8
INDEX_RANGE_PCT = 2.0                # index with previous-day range above this ranks last. None = off
PVT_TOP_N = 5
PVT_SLOPE_OF = "per_volume"          # "raw" or "per_volume"

FVG_START_HM = 9 * 60 + 25
FVG_THRESHOLD_PCT = 0.0
FVG_LAST_ENTRY_HM = 14 * 60 + 45
ENTRY_TRIGGER_CANDLES = 1
STOCK_GAP_PCT = 1                    # same-instant tie-break only. None = off
SL_PCT = 2.5                         # shown in the alert (not automated)
TP_PCT = 2
SQUARE_OFF_TIME = dtime(15, 15)

DECISION_HM = DECISION_TIME.hour * 60 + DECISION_TIME.minute        # 585
DECISION_START_HM = DECISION_HM - CANDLE_MINUTES                     # 580
FIRST_HM = 9 * 60 + 15                                               # 555

# index key (as in your backtest) -> sector folder, index names for the API are in INDEX_NAMES below
INDEX_TO_FOLDER = {
    "NIFTYAUTO": "Nifty_Auto", "NFTCONSDUR": "Nifty_Consumer_durables",
    "NIFTYFMCG": "Nifty_Fmcg", "NFTHEALTHC": "Nifty_Healthcare", "NIFTYIT": "Nifty_IT",
    "CNXMEDIA": "Nifty_Media", "CNXMETAL": "Nifty_Metal", "NIFTOILGAS": "Nifty_Oil_Gas",
    "NIFTYPHARMA": "Nifty_Pharma", "NIFTYPSUBANK": "Nifty_Psu_bank",
    "NIFPVTBANK": "Nifty_Pvt_Bank", "CNXREALTY": "Nifty_Realty",
    "NIFTYFINSERVICE": "Nifty_Financial_Services",
    "NIFTYENERGY": "Nifty_Energy",
    "NIFTYINFRA": "Nifty_Infra",
    "NIFTYCONSUMPTION": "Nifty_Consumption",
    "NIFTYCOMMODITIES": "Nifty_Commodities",
}
# Index names that historical_data accepts (after "nse_cm|"). Several names per index are tried in order;
# the first one that returns data is used for the whole day. Add more if --check reports a failure.
INDEX_NAMES = {
    "NFTCONSDUR": ["NIFTY CONSR DURBL", "Nifty Consumer Durables"],
    "NIFTYFMCG": ["Nifty FMCG"],
    "CNXMEDIA": ["Nifty Media"],
    "NIFTYAUTO": ["Nifty Auto"],
    "NIFTOILGAS": ["NIFTY OIL AND GAS", "Nifty Oil & Gas"],
    "NIFTYPSUBANK": ["Nifty PSU Bank"],
    "NFTHEALTHC": ["NIFTY HEALTHCARE", "Nifty Healthcare Index"],
    "NIFTYPHARMA": ["Nifty Pharma"],
    "CNXMETAL": ["Nifty Metal"],
    "NIFTYIT": ["Nifty IT"],
    "CNXREALTY": ["Nifty Realty"],
    "NIFPVTBANK": ["Nifty Pvt Bank", "Nifty Private Bank"],
    "NIFTYFINSERVICE": ["Nifty Fin Service"],
    "NIFTYENERGY": ["Nifty Energy"],
    "NIFTYINFRA": ["Nifty Infra"],
    "NIFTYCONSUMPTION": ["Nifty Consumption"],
    "NIFTYCOMMODITIES": ["Nifty Commodities"],
}
INDEX_NEOSYMBOL = {key: "nse_cm|" + names[0] for key, names in INDEX_NAMES.items()}     # updated at start-up


SECTOR_STOCKS = {
    "Nifty_Auto": ["FORCEMOT", "ASHOKLEY", "ATHERENERG", "BAJAJ-AUTO", "BHARATFORG", "BOSCHLTD", "EICHERMOT", "HEROMOTOCO", "HYUNDAI", "MARUTI", "MOTHERSON", "M_M", "SONACOMS", "TIINDIA", "TMPV", "TVSMOTOR", "UNOMINDA"],
    "Nifty_Consumer_durables": ["AMBER", "KAYNES", "BATAINDIA", "BLUESTARCO", "CROMPTON", "DIXON", "HAVELLS", "KAJARIACER", "KALYANKJIL", "LGEINDIA", "PGEL", "THANGAMAYL", "TITAN", "VOLTAS", "WHIRLPOOL"],
    "Nifty_Fmcg": ["BRITANNIA", "COLPAL", "DABUR", "GODFRYPHLP", "GODREJCP", "HINDUNILVR", "ITC", "MARICO", "NESTLEIND", "PATANJALI", "RADICO", "TATACONSUM", "UBL", "UNITDSPR", "VBL"],
    "Nifty_Healthcare": ["ABBOTINDIA", "ALKEM", "APOLLOHOSP", "AUROPHARMA", "BIOCON", "CIPLA", "DIVISLAB", "DRREDDY", "FORTIS", "GLAND", "GLENMARK", "IPCALAB", "KIMS", "LAURUSLABS", "LUPIN", "MANKIND", "MAXHEALTH", "SUNPHARMA", "TORNTPHARM", "ZYDUSLIFE"],
    "Nifty_IT": ["POLICYBZR", "BHARTIHEXA", "CAMS", "COFORGE", "CYIENT", "HCLTECH", "HEXT", "HFCL", "IKS", "INDUSTOWER", "INFY", "INTELLECT", "KPITTECH", "LTM", "LTTS", "MPHASIS", "NETWEB", "OFSS", "PERSISTENT", "SAGILITY", "TATACOMM", "TATAELXSI", "TATATECH", "TCS", "TECHM", "WIPRO", "ZENSARTECH"],
    "Nifty_Media": ["DBCORP", "MPSLTD", "NAZARA", "PFOCUS", "PVRINOX", "SAREGAMA", "SUNTV", "TIPSMUSIC", "ZEEL"],
    "Nifty_Metal": ["ADANIENT", "APLAPOLLO", "HINDALCO", "HINDCOPPER", "HINDZINC", "JINDALSTEL", "JSL", "JSWSTEEL", "LLOYDSME", "NATIONALUM", "NMDC", "SAIL", "TATASTEEL", "VAML", "VEDL"],
    "Nifty_Oil_Gas": ["AEGISLOG", "AEGISVOPAK", "ATGL", "BPCL", "CASTROLIND", "CHENNPETRO", "GAIL", "HINDPETRO", "IGL", "IOC", "MGL", "OIL", "ONGC", "PETRONET", "RELIANCE"],
    "Nifty_Pharma": ["ABBOTINDIA", "AJANTPHARM", "ALKEM", "AUROPHARMA", "BIOCON", "CIPLA", "DIVISLAB", "DRREDDY", "GLAND", "GLENMARK", "IPCALAB", "LAURUSLABS", "LUPIN", "MANKIND", "PPLPHARMA", "SAILIFE", "SUNPHARMA", "TORNTPHARM", "WOCKPHARMA", "ZYDUSLIFE"],
    "Nifty_Psu_bank": ["BANKBARODA", "BANKINDIA", "CANBK", "CENTRALBK", "INDIANB", "IOB", "MAHABANK", "PNB", "SBIN", "UCOBANK", "UNIONBANK"],
    "Nifty_Pvt_Bank": ["UJJIVANSFB", "AXISBANK", "BANDHANBNK", "FEDERALBNK", "HDFCBANK", "ICICIBANK", "IDFCFIRSTB", "INDUSINDBK", "KOTAKBANK", "RBLBANK"],
    "Nifty_Realty": ["NBCC", "DLF", "GODREJPROP", "LODHA", "OBEROIRLTY", "PHOENIXLTD", "PRESTIGE"],
    "Nifty_Financial_Services": ["LTF", "ANANDRATHI", "MANAPPURAM", "ABCAPITAL", "MFSL", "LICHSGFIN", "BSE", "HDFCLIFE", "RECLTD", "PFC", "PNBHOUSING", "IEX", "KFINTECH", "SBICARD", "JIOFIN", "ICICIGI", "SBILIFE", "SHRIRAMFIN", "MUTHOOTFIN", "BAJAJFINSV", "CHOLAFIN", "BAJFINANCE"],
    "Nifty_Energy": ["ABB", "NHPC", "COALINDIA", "ADANIENSOL", "INOXWIND", "TATAPOWER", "SUZLON", "POWERGRID", "NTPC", "POWERINDIA", "ADANIPOWER", "CGPOWER", "ENRIN", "BHEL", "ADANIGREEN", "JSWENERGY", "SIEMENS", "GVT&D"],
    "Nifty_Infra": ["RVNL", "INDIGO", "GMRAIRPORT", "INDHOTEL", "KARURVYSYA", "BHARTIARTL", "ADANIPORTS", "CUMMINSIND", "CONCOR", "GRASIM", "LT", "TATAPOWER", "SUZLON", "POWERGRID", "NTPC", "ADANIPOWER", "CGPOWER", "ADANIGREEN", "GVT&D", "ULTRACEMCO"],
    "Nifty_Consumption": ["NAUKRI", "PAYTM", "NYKAA", "PAGEIND", "INDIGO", "INDHOTEL", "DMART", "JUBLFOOD", "BHARTIARTL", "ASIANPAINT", "ETERNAL", "TATAPOWER", "TRENT"],
    "Nifty_Commodities": ["GRASIM", "NHPC", "COALINDIA", "ADANIENSOL", "SRF", "TATAPOWER", "NTPC", "ADANIPOWER", "AMBUJACEM", "UPL", "ADANIGREEN", "PIDILITIND", "JSWENERGY", "SHREECEM", "ULTRACEMCO"],
}



# ───────────────────────── HELPERS ─────────────────────────
def norm(text):
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def hm_str(m):
    return f"{m // 60}:{m % 60:02d}"


def load_symbols(path):
    with open(path, "r") as f:
        source = f.read()
    for node in ast.parse(source, filename=path).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SYMBOLS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"Could not find a SYMBOLS = [...] assignment in {path}")


def log_debug(text):
    with open(DEBUG_LOG_FILE, "a") as f:
        f.write(f"[{datetime.now().isoformat()}] {text}\n")


def emit(text, color="", beep=False, tag=""):
    print(f"{color}{tag}{text}\033[0m" if color else f"{tag}{text}")
    if beep and BEEP:
        print("\a", end="", flush=True)
    with open(ALERT_LOG_FILE, "a") as f:
        f.write(f"[{datetime.now().isoformat()}] {tag}{text}\n")


def slope(values):
    """Linear regression slope, x = 0, 1, 2 ..."""
    n = len(values)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=float)
    denominator = n * (x * x).sum() - x.sum() ** 2
    return float((n * (x * values).sum() - x.sum() * values.sum()) / denominator) if denominator else 0.0


# ───────────────────────── STRATEGY LOGIC (same rules as the v4 backtest) ─────────────────────────
def is_wide(pdh, pdl, pc, limit):
    if limit is None or pdh is None or not pc:
        return False
    return (pdh - pdl) / pc * 100 > limit


def candle_filter(hm, O, H, L, C, side):
    """First 15-min candle (09:15-09:30) and the second one (09:30-09:45) of an index, from 5-min bars."""
    a = np.where((hm >= 555) & (hm < 570))[0]
    b = np.where((hm >= 570) & (hm < DECISION_HM))[0]
    if len(a) < 3 or len(b) < (DECISION_HM - 570) // 5:
        return False
    o1, h1, l1, c1 = O[a[0]], H[a].max(), L[a].min(), C[a[-1]]
    o2, h2, l2, c2 = O[b[0]], H[b].max(), L[b].min(), C[b[-1]]
    if side == 1:
        return c1 > o1 and c2 > o2 and h2 > h1
    return c1 < o1 and c2 < o2 and l2 < l1


def select_index(infos):
    """infos: {index key: dict(pc, pdh, pdl, trend, hm, O, H, L, C) or None}.
    Returns (dict(index, side, move) or None, reason text)."""
    cands = {}
    for key, x in infos.items():
        if not x or x["pc"] is None or x["trend"] == 0:
            continue
        w = np.where(x["hm"] == DECISION_START_HM)[0]
        if not len(w):
            continue
        cands[key] = (x, (x["C"][int(w[0])] - x["pc"]) / x["pc"] * 100.0)
    if len(cands) < MIN_SECTORS:
        return None, f"only {len(cands)} indices have data (need {MIN_SECTORS})"
    eligible = [k for k, (x, mv) in cands.items() if np.sign(mv) == x["trend"] and abs(mv) >= MIN_MOVE_PCT]
    if not eligible:
        return None, "no index moved >= %.1f%% in the direction of its 10-day trend" % MIN_MOVE_PCT
    key = min(eligible, key=lambda k: (is_wide(cands[k][0]["pdh"], cands[k][0]["pdl"], cands[k][0]["pc"], INDEX_RANGE_PCT),
                                       -abs(cands[k][1])))
    x, mv = cands[key]
    side = int(np.sign(mv))
    if not candle_filter(x["hm"], x["O"], x["H"], x["L"], x["C"], side):
        return None, f"{key} ({mv:+.2f}%) failed the first-two-15-min-candles check"
    return dict(index=key, side=side, move=mv), "ok"


def pvt_strength(hm, C, V, pc, side):
    """PVT slope (per average volume if PVT_SLOPE_OF = per_volume) in the trade direction, or None."""
    early = hm < DECISION_HM
    if early.sum() != (DECISION_HM - FIRST_HM) // 5 or hm[0] != FIRST_HM or pc is None:
        return None
    c, v = C[early], V[early]
    prev = np.concatenate([[pc], c[:-1]])
    line = np.cumsum((c - prev) / prev * v)
    value = slope(line)
    if PVT_SLOPE_OF == "per_volume":
        if v.mean() <= 0:
            return None
        value /= v.mean()
    return side * value


def fvg_kind(d, i):
    thr = FVG_THRESHOLD_PCT / 100
    H, L, C = d.H, d.L, d.C
    if L[i] > H[i - 2] and C[i - 1] > H[i - 2] and (L[i] - H[i - 2]) / H[i - 2] > thr:
        return "bullish"
    if H[i] < L[i - 2] and C[i - 1] < L[i - 2] and (L[i - 2] - H[i]) / H[i] > thr:
        return "bearish"
    return None


def classify(d, i, side):
    o, h, l, c = d.O[i], d.H[i], d.L[i], d.C[i]
    if (c > d.H[i - 1]) if side == 1 else (c < d.L[i - 1]):
        return "quick"
    body = abs(c - o)
    wick = h - max(o, c) if side == 1 else min(o, c) - l
    wrong_colour = c < o if side == 1 else c > o
    return "skip" if wick > body or wrong_colour else "retest"


def retest_entry(d, i, kind, n_closed):
    """FVG on closed candle i -> retest -> trigger (closed candles) -> break of the trigger level, which may
    happen in the candle that is still forming (index n_closed). Returns (entry idx, fill) or None."""
    O, H, L, C, V, hm = d.O, d.H, d.L, d.C, d.V, d.hm
    n = len(C)
    bull = kind == "bullish"
    edge = L[i] if bull else H[i]
    retests = []
    for k in range(i + 1, n_closed):
        if hm[k] >= FVG_LAST_ENTRY_HM:
            break
        triggered = (bool(retests) and retests[-1] == k - 1
                     and (C[k] > O[k] if bull else C[k] < O[k]) and V[k] > V[k - 1])
        is_retest = (L[k] < edge and C[k] > edge) if bull else (H[k] > edge and C[k] < edge)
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


def live_entry(d, i0, side, n_closed):
    """Earliest entry found so far. d holds the n_closed closed candles plus, optionally, the forming one."""
    if d.pdh is None or d.pdl is None:
        return None
    want = "bullish" if side == 1 else "bearish"
    n = len(d.C)
    best = None
    for i in range(2, n_closed):
        if d.hm[i] < FVG_START_HM or fvg_kind(d, i) != want:
            continue
        action = classify(d, i, side)
        if action == "skip":
            continue
        if action == "quick":
            if d.hm[i] + 5 >= FVG_LAST_ENTRY_HM:
                continue
            j = max(i, i0) + 1
            if j >= n:
                continue
            key = (j, 0, i)
            e = dict(fill=float(d.C[j - 1]), ehm=int(d.hm[j - 1]) + 5, how="quick")
        else:
            r = retest_entry(d, i, want, n_closed)
            if not r:
                continue
            ej, fill = r
            key = (ej, 1, i)
            if d.hm[ej] < DECISION_HM:                  # triggered before the decision time: taken at that time
                e = dict(fill=float(d.C[i0]), ehm=DECISION_HM, how="retest")
            else:
                e = dict(fill=fill, ehm=int(d.hm[ej]) + 5, how="retest")
        if not (e["fill"] > d.pdh if side == 1 else e["fill"] < d.pdl):
            continue
        if best is None or key < best[0]:
            best = (key, e)
    return best[1] if best else None


# ───────────────────────── CANDLES FROM TICKS ─────────────────────────
class TickCandles:
    """5-min candles from ticks, rolled by the clock (not by the next tick). Volume = change of the cumulative
    traded volume. A bucket with no trade gets a flat candle with zero volume."""
    SEC = CANDLE_MINUTES * 60

    def __init__(self):
        self.closed = []                 # dicts: start, O, H, L, C, V
        self.cur = None
        self.last_ltp = None
        self.last_cum = None

    def _bucket(self, ts):
        return int(ts // self.SEC) * self.SEC

    def _advance(self, b):
        if self.cur is None:
            return
        while self.cur["start"] < b:
            c = self.cur
            self.closed.append(dict(start=c["start"], O=c["O"], H=c["H"], L=c["L"], C=c["C"], V=c["cum_end"] - c["cum_start"]))
            base = c["C"]
            self.cur = dict(start=c["start"] + self.SEC, O=base, H=base, L=base, C=base,
                            cum_start=c["cum_end"], cum_end=c["cum_end"], synthetic=True)

    def tick(self, ts, ltp, cum):
        b = self._bucket(ts)
        if self.cur is None:
            self.cur = dict(start=b, O=ltp, H=ltp, L=ltp, C=ltp, cum_start=cum, cum_end=cum, synthetic=False)
        self._advance(b)
        c = self.cur
        if c["synthetic"]:
            c.update(O=ltp, H=ltp, L=ltp, C=ltp, synthetic=False)       # first real trade is the true open
        else:
            c["H"], c["L"], c["C"] = max(c["H"], ltp), min(c["L"], ltp), ltp
        c["cum_end"] = max(c["cum_end"], cum)
        self.last_ltp, self.last_cum = ltp, cum

    def roll(self, ts):
        self._advance(self._bucket(ts))

    @staticmethod
    def hm(start):
        t = datetime.fromtimestamp(start)
        return t.hour * 60 + t.minute


# ───────────────────────── STOCK OBJECT ─────────────────────────
class Stock:
    def __init__(self, name, symbol, token=None):
        self.name, self.symbol, self.token = name, symbol, token
        self.pc = self.pdh = self.pdl = None
        self.vendor = []                 # [(hm, O, H, L, C, V)] from the historical API (closed candles)
        self.feed = TickCandles()
        self.margin_ratio = PROVISIONAL_MARGIN_RATIO
        self.margin_exact = False
        self.excluded = False
        self.candidates = []
        self.sig = None

    def quantity(self, price):
        return int(CAPITAL // (self.margin_ratio * price)) if price > 0 else 0

    def day(self):
        """(day object, n_closed): vendor candles, then tick candles that closed after them, then the forming one."""
        rows = list(self.vendor)
        last_hm = rows[-1][0] if rows else 0
        for c in self.feed.closed:
            hm = TickCandles.hm(c["start"])
            if hm > last_hm and hm >= FIRST_HM:
                rows.append((hm, c["O"], c["H"], c["L"], c["C"], c["V"]))
                last_hm = hm
        n_closed = len(rows)
        cur = self.feed.cur
        if cur is not None and TickCandles.hm(cur["start"]) > last_hm and TickCandles.hm(cur["start"]) >= FIRST_HM:
            rows.append((TickCandles.hm(cur["start"]), cur["O"], cur["H"], cur["L"], cur["C"], 0.0))
        return self._arrays(rows), n_closed

    def _arrays(self, rows):
        a = np.array(rows, dtype=float).reshape(-1, 6)
        return SimpleNamespace(hm=a[:, 0].astype(int), O=a[:, 1], H=a[:, 2], L=a[:, 3], C=a[:, 4], V=a[:, 5],
                               pc=self.pc, pdh=self.pdh, pdl=self.pdl)

    def signature(self):
        cur = self.feed.cur
        return (len(self.feed.closed), None if cur is None else (cur["start"], cur["H"], cur["L"], cur["synthetic"]))


# ───────────────────────── WATCH LIST + ENTRY SCAN ─────────────────────────
def build_watchlist(stocks, side, top_n=None):
    """stocks: Stock objects of the sector with vendor candles loaded. Top PVT_TOP_N by PVT strength."""
    scored = []
    for st in stocks:
        d, _ = st.day()
        if len(d.hm) == 0:
            continue
        s = pvt_strength(d.hm, d.C, d.V, st.pc, side)
        if s is not None and s > 0:
            scored.append((s, st))
    scored.sort(key=lambda x: -x[0])
    return [(st, s) for s, st in scored[: (top_n or PVT_TOP_N)]]


def scan(watch, side):
    """Best entry among the watched stocks right now, or None.
    Order: earliest entry time, then not gapped in the trade direction, then the bigger move."""
    found = []
    for st in watch:
        if st.excluded:
            continue
        d, n_closed = st.day()
        w = np.where(d.hm == DECISION_START_HM)[0]
        if not len(w) or n_closed <= int(w[0]) or st.pc is None:
            continue
        i0 = int(w[0])
        e = live_entry(d, i0, side, n_closed)
        if e is None:
            continue
        qty = st.quantity(e["fill"])
        if qty < 1:
            continue
        gap = (d.O[0] - st.pc) / st.pc * 100.0
        gapped = STOCK_GAP_PCT is not None and side * gap > STOCK_GAP_PCT
        move = (d.C[i0] - st.pc) / st.pc * 100.0
        found.append(((e["ehm"], gapped, -side * move), st, e, qty))
    return min(found, key=lambda x: x[0]) if found else None


def entry_text(side, st, e, qty, ltp=None):
    s = "BUY" if side == 1 else "SELL"
    sign = 1 if side == 1 else -1
    price = e["fill"]
    sl, tp = price * (1 - sign * SL_PCT / 100), price * (1 + sign * TP_PCT / 100)
    margin_note = f"margin {st.margin_ratio * 100:.1f}% (~{1 / st.margin_ratio:.1f}x)"
    return (f"STOCK ENTRY | {s} | {st.name} | {e['how']} entry at {hm_str(e['ehm'])} | price {price:.2f}"
            + (f" (LTP now {ltp:.2f})" if ltp else "")
            + f" | QTY {qty} (value Rs {qty * price:,.0f}, {margin_note}) | SL {sl:.2f} (-{SL_PCT}%) | "
              f"Target {tp:.2f} (+{TP_PCT}%) | square off {SQUARE_OFF_TIME:%H:%M}")


# ───────────────────────── KOTAK API LAYER ─────────────────────────
class QuietSdk:
    """Moves the SDK's own JSON error lines (e.g. the 429 retries we already handle) into debug.log."""

    def __init__(self, real):
        self.real, self.buf = real, ""

    def write(self, text):
        if not self.buf and not text.lstrip().startswith('{"request_id"'):
            return self.real.write(text)
        self.buf += text
        if "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            log_debug("SDK: " + line[:300])
        return len(text)

    def flush(self):
        self.real.flush()

    def __getattr__(self, name):
        return getattr(self.real, name)


class Api:
    """Thin wrapper: throttled, retrying historical-candle calls and the margin lookup."""
    MIN_GAP_S = API_MIN_GAP_S
    _blocked_until = 0.0

    def __init__(self, client):
        self.client = client
        self._lock = threading.Lock()
        self._last = 0.0

    def _gate(self):
        with self._lock:
            wait = max(self._last + self.MIN_GAP_S, self._blocked_until) - time.time()
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()

    def candles(self, neosymbol, interval, d0, d1):
        """Rows [timestamp, O, H, L, C, volume, oi] or None."""
        for attempt in range(4):
            self._gate()
            try:
                r = self.client.historical_data(neosymbol=neosymbol, interval=interval, from_date=d0, to_date=d1)
            except Exception as ex:
                log_debug(f"historical_data {neosymbol} {interval}: {ex}")
                time.sleep(1.5 * (attempt + 1))
                continue
            if isinstance(r, dict) and (r.get("rateLimit") or str(r.get("code")) == "429"):
                log_debug(f"429 {neosymbol} {interval}, attempt {attempt + 1}")
                self._blocked_until = time.time() + 5 * (attempt + 1)      # pauses all threads
                continue
            rows = ((r or {}).get("data") or {}).get("candles") if isinstance(r, dict) else None
            if rows is None:
                log_debug(f"historical_data {neosymbol} {interval}: unexpected answer {str(r)[:200]}")
                time.sleep(2.0)
                continue
            return rows
        return None

    def margin_ratio(self, st, price, side):
        """Margin Kotak asks per Rs of order value for this stock (intraday), or None."""
        q = max(1, int(CAPITAL // price))
        kwargs = dict(exchange_segment="nse_cm", price=str(round(price, 2)), order_type="L", product=PRODUCT,
                      quantity=str(q), transaction_type="B" if side == 1 else "S")
        try:
            try:
                r = self.client.margin_required(instrument_token=str(st.token), **kwargs)
            except TypeError:
                r = self.client.margin_required(trading_symbol=st.symbol, **kwargs)
        except Exception as ex:
            log_debug(f"margin_required {st.symbol}: {ex}")
            return None, None
        log_debug(f"margin_required {st.symbol} qty {q} price {price}: {str(r)[:400]}")
        margin = find_number(r, {"ordmrgn", "reqdmrgn", "requiredmargin", "order_margin", "marginrequired",
                                 "margin_required", "totmrgnused", "margin"})
        if not margin or margin <= 0:
            return None, r
        return margin / (q * price), r


def find_number(obj, keys):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in keys:
                try:
                    x = float(str(v).replace(",", ""))
                    if x > 0:
                        return x
                except ValueError:
                    pass
        for v in obj.values():
            x = find_number(v, keys)
            if x is not None:
                return x
    elif isinstance(obj, list):
        for v in obj:
            x = find_number(v, keys)
            if x is not None:
                return x
    return None


def parse_rows(rows):
    out = []
    for r in rows or []:
        try:
            out.append((datetime.strptime(str(r[0])[:19], "%Y-%m-%dT%H:%M:%S"),
                        float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5] or 0)))
        except (ValueError, IndexError, TypeError):
            continue
    return out


def build_universe():
    """(stocks by symbol, members {index key: [Stock]}) from the embedded sector lists + symbols.txt names."""
    listed = {}
    if os.path.exists(SYMBOLS_FILE):
        listed = {norm(sym.replace("-EQ", "")): sym for sym, _ in load_symbols(SYMBOLS_FILE)}
    by_symbol, members = {}, {}
    for key, folder in INDEX_TO_FOLDER.items():
        members[key] = []
        for stem in SECTOR_STOCKS.get(folder, []):
            symbol = listed.get(norm(stem), stem.replace("_", "&") + "-EQ")
            if symbol not in by_symbol:
                by_symbol[symbol] = Stock(stem, symbol)
            members[key].append(by_symbol[symbol])
    return by_symbol, members


def resolve_tokens(client, by_symbol, pool):
    def one(st):
        stem = st.symbol.replace("-EQ", "")
        try:
            res = client.search_scrip(exchange_segment="nse_cm", symbol=stem)
        except Exception as ex:
            log_debug(f"search_scrip {st.symbol}: {ex}")
            return
        rows = res if isinstance(res, list) else res.get("data", []) if isinstance(res, dict) else []
        match = next((r for r in rows if r.get("pTrdSymbol") == st.symbol), None)
        if not match:
            alt = [r for r in rows if str(r.get("pTrdSymbol", "")).upper().startswith(stem.upper())
                   and str(r.get("pTrdSymbol", "")).upper().endswith("-EQ")]
            if len(alt) == 1:
                match = alt[0]
                log_debug(f"{st.symbol}: matched {match.get('pTrdSymbol')} (not an exact name)")
            st.candidates = [str(r.get("pTrdSymbol")) for r in rows[:6]]
        if match:
            st.token = str(match.get("pSymbol") or match.get("instrument_token"))
            st.symbol = str(match.get("pTrdSymbol") or st.symbol)

    list(pool.map(one, by_symbol.values()))
    for st in [x for x in by_symbol.values() if not x.token]:          # one slower second pass
        time.sleep(0.3)
        one(st)
    return [s.symbol for s in by_symbol.values() if not s.token]


def prefetch_daily(api, today, by_symbol, pool):
    """Index daily bars (previous close / range / 10-day trend) and stock previous close / high / low."""
    index_daily = {}
    d0 = (today - timedelta(days=45)).isoformat()
    for key in INDEX_NAMES:
        daily = []
        for name in INDEX_NAMES[key]:
            daily = [p for p in parse_rows(api.candles("nse_cm|" + name, "D", d0, today.isoformat())) if p[0].date() < today]
            if daily:
                INDEX_NEOSYMBOL[key] = "nse_cm|" + name
                break
        if not daily:
            log_debug(f"index {key}: none of {INDEX_NAMES[key]} returned data")
            index_daily[key] = None
            continue
        closes = [p[4] for p in daily]
        trend = (1 if closes[-1] > np.mean(closes[-TREND_DAYS:]) else -1) if len(closes) >= TREND_DAYS else 0
        index_daily[key] = dict(pc=closes[-1], pdh=daily[-1][2], pdl=daily[-1][3], trend=trend)

    def one(st):
        if not st.token:
            return
        daily = [p for p in parse_rows(api.candles(f"nse_cm|{st.token}", "D", (today - timedelta(days=10)).isoformat(),
                                                   today.isoformat())) if p[0].date() < today]
        if daily:
            st.pc, st.pdh, st.pdl = daily[-1][4], daily[-1][2], daily[-1][3]
    list(pool.map(one, by_symbol.values()))
    return index_daily


def fetch_index_today(api, today, index_daily):
    """09:15-09:40 5-min bars of every index that has daily data; waits for the 09:40 bar to appear."""
    out, pending = {}, [k for k, v in index_daily.items() if v]
    deadline = time.time() + INDEX_WAIT_S
    while pending and time.time() < deadline:
        for k in list(pending):
            rows = [p for p in parse_rows(api.candles(INDEX_NEOSYMBOL[k], "5min", today.isoformat(), today.isoformat()))
                    if p[0].date() == today]
            a = np.array([[p[0].hour * 60 + p[0].minute, p[1], p[2], p[3], p[4]] for p in rows
                          if p[0].hour * 60 + p[0].minute < DECISION_HM], dtype=float).reshape(-1, 5)
            if len(a) and (a[:, 0] == DECISION_START_HM).any():
                out[k] = dict(hm=a[:, 0].astype(int), O=a[:, 1], H=a[:, 2], L=a[:, 3], C=a[:, 4])
                pending.remove(k)
        if pending:
            time.sleep(2.0)
    return out


def fetch_stock_candles(api, st, today):
    """Closed 5-min bars of today for one stock (everything before the bar that is forming now)."""
    now = datetime.now()
    bucket_hm = (now.hour * 60 + now.minute) // CANDLE_MINUTES * CANDLE_MINUTES
    rows = [p for p in parse_rows(api.candles(f"nse_cm|{st.token}", "5min", today.isoformat(), today.isoformat()))
            if p[0].date() == today]
    st.vendor = [(p[0].hour * 60 + p[0].minute, p[1], p[2], p[3], p[4], p[5]) for p in rows
                 if FIRST_HM <= p[0].hour * 60 + p[0].minute < bucket_hm]


def fetch_stock_daily(api, st, today):
    daily = [p for p in parse_rows(api.candles(f"nse_cm|{st.token}", "D", (today - timedelta(days=10)).isoformat(),
                                               today.isoformat())) if p[0].date() < today]
    if daily:
        st.pc, st.pdh, st.pdl = daily[-1][4], daily[-1][2], daily[-1][3]


def incomplete(st):
    """True if any 09:15-09:40 candle is missing or has no volume."""
    d, _ = st.day()
    early = d.hm < DECISION_HM
    return bool(early.sum() != (DECISION_HM - FIRST_HM) // CANDLE_MINUTES or (d.V[early] <= 0).any())


# ───────────────────────── LIVE RUNNER ─────────────────────────
class State:
    def __init__(self):
        self.phase = "wait"              # wait -> deciding -> watch -> done
        self.side = 0
        self.index_key = None
        self.watch = []
        self.last_bucket = None
        self.done = asyncio.Event()
        self.lock = asyncio.Lock()
        self.start_before_open = False
        self.result = None
        self.last_tick = time.time()
        self.last_warn = 0.0


def finish(state, text=None, color="\033[96m"):
    if text:
        emit(text, color)
    state.phase = "done"
    state.done.set()


async def check_entry(state, stocks, api, pool):
    """Scan the given stocks; on a hit, fetch that stock's exact margin, size the order, alert once, finish."""
    if state.phase != "watch":
        return
    async with state.lock:
        for _ in range(8):
            if state.phase != "watch":
                return
            hit = scan(stocks, state.side)
            if not hit:
                return
            _, st, e, qty = hit
            if not st.margin_exact:
                ratio, _raw = await asyncio.get_running_loop().run_in_executor(pool, api.margin_ratio, st, e["fill"], state.side)
                st.margin_exact = True
                st.margin_ratio = ratio if ratio else 1.0 / MARGIN_FALLBACK_LEVERAGE
                if not ratio:
                    log_debug(f"margin not readable for {st.symbol}, using {MARGIN_FALLBACK_LEVERAGE}x fallback")
                qty = st.quantity(e["fill"])
            if qty < 1:
                st.excluded = True            # price too high for the capital: look at the next stock
                continue
            d, _ = st.day()
            side, price = state.side, e["fill"]
            sl = price * (1 - side * SL_PCT / 100)
            tp = price * (1 + side * TP_PCT / 100)
            now = datetime.now()
            late_min = now.hour * 60 + now.minute - e["ehm"]
            text = entry_text(side, st, e, qty, st.feed.last_ltp)
            for j in np.where(d.hm >= e["ehm"])[0]:            # candles after the entry
                worst = d.L[j] if side == 1 else d.H[j]
                best = d.H[j] if side == 1 else d.L[j]
                hit_sl, hit_tp = side * (worst - sl) <= 0, side * (best - tp) >= 0
                if hit_sl or hit_tp:                           # stop first, as in the backtest
                    finish(state, f"MISSED ({'stop' if hit_sl else 'target'} already hit in the "
                                  f"{hm_str(int(d.hm[j]))} candle), DO NOT ENTER | {text}")
                    return
            if late_min > CANDLE_MINUTES:
                text = f"LATE by {late_min} min, check the current price first | {text}"
            emit(text, "\033[92m" if side == 1 else "\033[91m", beep=True)
            finish(state)
            return


async def keep_only_watch(state, ws, stocks):
    """Stop the feed for every stock that is not on the watch list. A failure only costs bandwidth."""
    keep = {st.token for st in state.watch}
    drop = [st for st in stocks if st.token not in keep]
    if not drop:
        return
    try:
        from neo_api_client.websocket.feed import WsToken
        await ws.unsubscribe_scrips([WsToken("nse_cm", st.token) for st in drop])
        emit(f"Unsubscribed {len(drop)} stocks, {len(keep)} still live")
    except Exception as ex:
        log_debug(f"unsubscribe failed: {ex!r}")


async def decide(state, api, today, index_daily_task, members, pool, ws, subscribed):
    loop = asyncio.get_running_loop()
    try:
        index_daily = await index_daily_task
        idx_today = await loop.run_in_executor(pool, fetch_index_today, api, today, index_daily)
        infos = {k: ({**index_daily[k], **idx_today[k]} if index_daily.get(k) and k in idx_today else None)
                 for k in INDEX_TO_FOLDER}
        missing = [k for k, v in infos.items() if v is None]
        if missing:
            log_debug(f"indices without data: {missing}")
        result, reason = select_index(infos)
        if not result:
            finish(state, f"NO INDEX SIGNAL today - {reason}. Nothing to do, exiting.")
            return
        key, side = result["index"], result["side"]
        state.side, state.index_key = side, key
        emit(f"INDEX SELECTED | {INDEX_NEOSYMBOL[key].split('|')[1]} ({key}) | {'BUY' if side == 1 else 'SELL'} | "
             f"move {result['move']:+.2f}% at {DECISION_TIME:%H:%M} | 10-day trend {'up' if infos[key]['trend'] == 1 else 'down'}",
             "\033[93m", beep=True)
        sector = [s for s in members.get(key, []) if s.token]
        for s in [x for x in sector if x.pc is None]:                 # retry failed daily bars
            await loop.run_in_executor(pool, fetch_stock_daily, api, s, today)
        no_daily = [s.name for s in sector if s.pc is None]
        if no_daily:
            emit(f"WARNING: no daily data, skipped: {', '.join(no_daily)}", "\033[91m")
        stocks = [s for s in sector if s.pc is not None]
        if not stocks:
            finish(state, f"No stocks mapped for {key} (no stock folder / no tokens) - no trade today. Exiting.")
            return
        if PREFER_VENDOR_CANDLES or not state.start_before_open:
            await asyncio.gather(*[loop.run_in_executor(pool, fetch_stock_candles, api, s, today) for s in stocks])
        for attempt in range(3):                                      # fill whatever the ticks missed
            bad = [s for s in stocks if incomplete(s)]
            if not bad:
                break
            emit(f"Candles incomplete for {len(bad)} stocks, fetching from API (try {attempt + 1})", "\033[93m")
            await asyncio.gather(*[loop.run_in_executor(pool, fetch_stock_candles, api, s, today) for s in bad])
        bad = [s.name for s in stocks if incomplete(s)]
        if bad:
            emit(f"WARNING: still incomplete: {', '.join(bad)}", "\033[91m")
        watch = build_watchlist(stocks, side)
        if not watch and len(bad) == len(stocks):
            finish(state, "DATA ERROR: could not get complete candles. This is NOT a strategy result. "
                          "Check internet and restart.", "\033[91m")
            return
        if not watch:
            finish(state, "No stock in the sector has a PVT slope in the trade direction - no trade today. Exiting.")
            return
        state.watch = [st for st, _ in watch]
        for st in state.watch:
            st.sig = st.signature()
        print("Watching: " + " , ".join(f"{st.name} (PVT {s:+.4g})" for st, s in watch))
        state.phase = "watch"
        await keep_only_watch(state, ws, subscribed)
        await check_entry(state, state.watch, api, pool)
    except Exception as ex:
        log_debug(f"decide failed: {ex!r}")
        finish(state, f"ERROR while deciding: {ex!r}. Exiting.", "\033[91m")


async def run_live():
    from dotenv import load_dotenv
    from neo_api_client import NeoAPI
    from neo_api_client.websocket.feed import WsToken, SFeedScrip

    load_dotenv()

    def need(name):
        value = os.getenv(name, "").strip()
        if not value:
            raise SystemExit(f"Missing {name} in .env file")
        return value

    sys.stdout = QuietSdk(sys.stdout)
    client = NeoAPI(consumer_key=need("CONSUMER_KEY"), environment="prod")
    client.totp_login(mobile_number=need("MOBILE_NUMBER"), ucc=need("UCC"), totp=input("Enter current 6-digit TOTP: ").strip())
    print("TOTP accepted.")
    client.totp_validate(mpin=input("Enter your 6-digit MPIN: ").strip())
    print("Logged in.")

    today = datetime.now().date()
    pool = ThreadPoolExecutor(max_workers=4)
    api = Api(client)
    by_symbol, members = build_universe()
    missing = resolve_tokens(client, by_symbol, pool)
    if missing:
        print(f"Could not resolve {len(missing)} symbols (skipped): {', '.join(missing)}")
    stocks = [s for s in by_symbol.values() if s.token]
    by_token = {s.token: s for s in stocks}
    print(f"{len(stocks)} stocks in {sum(1 for v in members.values() if v)} sectors. Reference data loading ...")

    state = State()
    state.start_before_open = datetime.now().time() < dtime(9, 15, 5)
    loop = asyncio.get_running_loop()
    daily_task = loop.run_in_executor(pool, prefetch_daily, api, today, by_symbol, pool)

    async with client.create_websocket() as ws:
        await ws.subscribe_scrips([WsToken("nse_cm", s.token) for s in stocks])
        print(f"Subscribed {len(stocks)} stocks. Index decision at {DECISION_TIME:%H:%M}. Alerts only - no orders.")
        if not state.start_before_open:
            print("Started after 09:15: the 09:15-09:40 stock candles will be fetched from the historical API.")

        async def ticks():
            async for message in ws:
                if not isinstance(message, SFeedScrip):
                    continue
                state.last_tick = time.time()
                st = by_symbol.get(message.trading_symbol or "") or by_token.get(str(message.instrument_token))
                if st is None or (state.phase == "watch" and st not in state.watch):
                    continue                    # late ticks of unsubscribed stocks are ignored
                st.feed.tick(time.time(), float(message.last_traded_price), float(message.volume_traded_today or 0))
                if state.phase == "watch" and st in state.watch:
                    sig = st.signature()
                    if sig != st.sig:
                        st.sig = sig
                        await check_entry(state, [st], api, pool)

        async def clock():
            while state.phase != "done":
                ts = time.time()
                for st in (state.watch if state.phase == "watch" else stocks):
                    if st.feed.cur is not None:
                        st.feed.roll(ts)
                now = datetime.now()
                if state.phase == "wait" and now >= datetime.combine(now.date(), DECISION_TIME) + timedelta(seconds=DECISION_DELAY_S):
                    state.phase = "deciding"
                    asyncio.create_task(decide(state, api, today, daily_task, members, pool, ws, stocks))
                silent = ts - state.last_tick > 60 and dtime(9, 16) <= now.time() < dtime(15, 30)
                if silent and ts - state.last_warn > 60:
                    state.last_warn = ts
                    emit("WARNING: no ticks for 60s. Check internet; restart if this repeats.", "\033[91m", beep=True)
                if state.phase == "watch":
                    bucket = int(ts // (CANDLE_MINUTES * 60))
                    if bucket != state.last_bucket:
                        state.last_bucket = bucket
                        if ts - state.last_tick > 60:           # feed down: use API candles
                            await asyncio.gather(*[loop.run_in_executor(pool, fetch_stock_candles, api, s, today)
                                                   for s in state.watch])
                        await check_entry(state, state.watch, api, pool)
                    if now.time() >= LAST_ENTRY_TIME:
                        finish(state, f"No entry before {LAST_ENTRY_TIME:%H:%M} - no trade today. Exiting.")
                await asyncio.sleep(0.5)

        workers = [asyncio.create_task(ticks()), asyncio.create_task(clock())]
        await state.done.wait()
        for w in workers:
            w.cancel()
    print("Done. Script finished.")


# ───────────────────────── REPLAY (past day through the same engine) ─────────────────────────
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


class ReplayStock(Stock):
    """A stock whose whole day is known; step f shows candles 0..f-1 as closed and candle f as the forming one."""

    def __init__(self, name, arrays, pc, pdh, pdl):
        super().__init__(name, name)
        self.margin_ratio, self.margin_exact = 1.0, True
        self.full, self.pc, self.pdh, self.pdl, self.step = arrays, pc, pdh, pdl, 5
        self.vendor = [(int(arrays.hm[i]), arrays.O[i], arrays.H[i], arrays.L[i], arrays.C[i], arrays.V[i])
                       for i in range(len(arrays.hm)) if arrays.hm[i] < DECISION_HM]

    def day(self):
        f, a = self.step, self.full
        return SimpleNamespace(hm=a.hm[:f + 1], O=a.O[:f + 1], H=a.H[:f + 1], L=a.L[:f + 1], C=a.C[:f + 1],
                               V=a.V[:f + 1], pc=self.pc, pdh=self.pdh, pdl=self.pdl), f


def replay(date, capital):
    global CAPITAL
    from collections import defaultdict
    if capital:
        CAPITAL = capital

    def days_of(df):
        out = {}
        for d, g in df.groupby(df.index.date):
            out[str(d)] = SimpleNamespace(hm=(g.index.hour * 60 + g.index.minute).values,
                                          O=g["open"].values.astype(float), H=g["high"].values.astype(float),
                                          L=g["low"].values.astype(float), C=g["close"].values.astype(float),
                                          V=g["volume"].values.astype(float))
        return out

    files = defaultdict(list)
    for f in glob.glob(os.path.join(INDEX_DIR, "*_5min_*.csv")):
        m = re.match(r"(.+)_5min_(\d{4}-\d{2}-\d{2})\.csv$", os.path.basename(f))
        if m:
            files[m[1]].append(f)
    if not files:
        raise SystemExit(f"No index CSVs found in {INDEX_DIR}")
    infos = {}
    for key, fl in files.items():
        days = days_of(normalise_ohlc(pd.concat([pd.read_csv(f) for f in sorted(fl)], ignore_index=True)))
        prior = [d for d in sorted(days) if d < date]
        if date not in days or not prior:
            infos[key] = None
            continue
        closes = [float(days[d].C[-1]) for d in prior]
        today, last = days[date], days[prior[-1]]
        early = today.hm < DECISION_HM
        infos[key] = dict(pc=closes[-1], pdh=float(last.H.max()), pdl=float(last.L.min()),
                          trend=(1 if closes[-1] > np.mean(closes[-TREND_DAYS:]) else -1) if len(closes) >= TREND_DAYS else 0,
                          hm=today.hm[early], O=today.O[early], H=today.H[early], L=today.L[early], C=today.C[early])
    tag = f"[REPLAY {date}] "
    result, reason = select_index(infos)
    if not result:
        emit(f"NO INDEX SIGNAL - {reason}", "\033[96m", tag=tag)
        return None
    key, side = result["index"], result["side"]
    emit(f"INDEX SELECTED | {key} | {'BUY' if side == 1 else 'SELL'} | move {result['move']:+.2f}% at {DECISION_TIME:%H:%M}",
         "\033[93m", tag=tag)

    want = norm(INDEX_TO_FOLDER[key])
    folder = next((os.path.join(STOCK_ROOT, n) for n in (os.listdir(STOCK_ROOT) if os.path.isdir(STOCK_ROOT) else [])
                   if os.path.isdir(os.path.join(STOCK_ROOT, n)) and norm(n) == want), None)
    stocks = []
    for f in sorted(glob.glob(os.path.join(folder, "*.parquet"))) if folder else []:
        days = days_of(normalise_ohlc(pd.read_parquet(f), False))
        prior = [d for d in sorted(days) if d < date]
        if date not in days or not prior:
            continue
        last = days[prior[-1]]
        stocks.append(ReplayStock(os.path.splitext(os.path.basename(f))[0], days[date], float(last.C[-1]),
                                  float(last.H.max()), float(last.L.min())))
    if not stocks:
        emit(f"No stocks for {key} - no trade", "\033[96m", tag=tag)
        return None
    watch = build_watchlist(stocks, side)
    emit("Watching: " + " , ".join(f"{st.name} (PVT {s:+.4g})" for st, s in watch), "", tag=tag)
    stocks_w = [st for st, _ in watch]
    n = max((len(st.full.hm) for st in stocks_w), default=0)
    for f in range(DECISION_START_HM_INDEX() + 1, n):
        for st in stocks_w:
            st.step = min(f, len(st.full.hm) - 1)
        if int(max(st.full.hm[st.step] for st in stocks_w)) >= FVG_LAST_ENTRY_HM:
            break
        hit = scan(stocks_w, side)
        if hit:
            _, st, e, qty = hit
            emit(entry_text(side, st, e, qty), "\033[92m" if side == 1 else "\033[91m", tag=tag)
            return dict(index=key, stock=st.name, ehm=e["ehm"], fill=e["fill"], how=e["how"], qty=qty)
    emit("No entry before %s - no trade" % hm_str(FVG_LAST_ENTRY_HM), "\033[96m", tag=tag)
    return None


def DECISION_START_HM_INDEX():
    return (DECISION_START_HM - FIRST_HM) // CANDLE_MINUTES        # 5


# ───────────────────────── CHECK MODE ─────────────────────────
def run_check():
    from dotenv import load_dotenv
    from neo_api_client import NeoAPI
    load_dotenv()
    sys.stdout = QuietSdk(sys.stdout)
    client = NeoAPI(consumer_key=os.getenv("CONSUMER_KEY", "").strip(), environment="prod")
    client.totp_login(mobile_number=os.getenv("MOBILE_NUMBER", "").strip(), ucc=os.getenv("UCC", "").strip(),
                      totp=input("Enter current 6-digit TOTP: ").strip())
    client.totp_validate(mpin=input("Enter your 6-digit MPIN: ").strip())
    today = datetime.now().date()
    pool = ThreadPoolExecutor(max_workers=4)
    api = Api(client)
    print("\nINDICES (daily bars)")
    for key, names in INDEX_NAMES.items():
        for name in names:
            daily = [p for p in parse_rows(api.candles("nse_cm|" + name, "D", (today - timedelta(days=45)).isoformat(),
                                                       today.isoformat())) if p[0].date() < today]
            if daily:
                print(f"  {key:<13} {name:<26} OK  last {daily[-1][0].date()} close {daily[-1][4]:.2f}  ({len(daily)} days)")
                break
            print(f"  {key:<13} {name:<26} no data")
        else:
            print(f"  {key:<13} FAILED for all names - add the right name to INDEX_NAMES")
    by_symbol, members = build_universe()
    missing = resolve_tokens(client, by_symbol, pool)
    print(f"\nSTOCKS: {len(by_symbol) - len(missing)} of {len(by_symbol)} resolved")
    if missing:
        print("  not found (fix the name in symbols.txt):", ", ".join(missing))
        for st in by_symbol.values():
            if not st.token:
                print(f"    {st.symbol}: Kotak search returned {st.candidates or 'nothing'}")
    for key, folder in INDEX_TO_FOLDER.items():
        print(f"  {key:<13} {len(members[key]):>2} stocks" + ("   (no stock folder in the backtest data)" if not members[key] else ""))
    sample = next((s for s in by_symbol.values() if s.token), None)
    if sample:
        d = [p for p in parse_rows(api.candles(f"nse_cm|{sample.token}", "D", (today - timedelta(days=10)).isoformat(),
                                               today.isoformat())) if p[0].date() < today]
        price = d[-1][4] if d else 100.0
        ratio, raw = api.margin_ratio(sample, price, 1)
        print(f"\nMARGIN test on {sample.symbol} at {price:.2f}: " +
              (f"margin = {ratio * 100:.1f}% of order value (~{1 / ratio:.1f}x)" if ratio else "NOT READABLE"))
        print("  raw answer:", str(raw)[:400])


# ───────────────────────── MAIN ─────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--replay", metavar="YYYY-MM-DD")
    parser.add_argument("--capital", type=float)
    args = parser.parse_args()
    if args.check:
        run_check()
    elif args.replay:
        replay(args.replay, args.capital)
    else:
        asyncio.run(run_live())


if __name__ == "__main__":
    main()