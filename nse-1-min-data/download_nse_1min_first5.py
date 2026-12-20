"""
Bulk downloader - NSE stocks, 1-min candles, ONLY the first 5 minutes of each day (09:15-09:19), last 1 year,
saved as Parquet (Kotak Neo historical_data)
------------------------------------------------------------------------------------------------------
Install:
    pip install kotakneoapi python-dotenv pandas numpy pyarrow

.env:
    CONSUMER_KEY=...
    MOBILE_NUMBER=+91...
    UCC=...
    MPIN=...                       (the TOTP is typed when the script starts)

USAGE
    1) First run - give it the list of stocks (one symbol per line, or NSE's EQUITY_L.csv which has a SYMBOL column):
         python download_nse_1min_first5.py --symbols-file EQUITY_L.csv
       "-EQ" is appended to every symbol (SYMBOL-EQ). Use --series auto to also try other series / index names.
       (best effort alternative, untested guess at the API's instrument master:  --scrip-master)
    2) If it stops (Ctrl+C, internet, logout, crash) just run the SAME command again - it resumes.
         python download_nse_1min_first5.py
    3) Later, to bring the data up to date, run it again - it only downloads the days that are missing.
    4) Progress at any time (no login needed):
         python download_nse_1min_first5.py --status

    Other options:  --days 365   --from 2025-11-26 --to 2026-11-25   --chunk-days 28   --sleep 1.0
                    --only RELIANCE,TCS   --limit 20 (first 20 stocks, for a trial)   --retry-no-data

OUTPUT (./nse_1min_first5_data/)
    stocks/RELIANCE.parquet   one file per stock: index = candle START time (IST), columns Open High Low Close Volume
                              only 5 rows per trading day (09:15, 09:16, 09:17, 09:18, 09:19)
    state.json                what is finished / failed per stock (this is what makes it resumable)
    universe.csv, tokens.json the stock list and instrument tokens
    _parts/                   temporary chunk files of the stock being downloaded (removed when the stock is finished)

    Read a stock:  df = pd.read_parquet("nse_1min_first5_data/stocks/RELIANCE.parquet")

HOW RESUME WORKS
    * A stock is "done" when its whole date range is downloaded and merged into its parquet file.
    * Each stock is downloaded in chunks of calendar days; every finished chunk is saved to _parts/,
      so even a stock that was interrupted halfway continues from its next chunk.
    * state.json remembers the date range already covered per stock, so a later run only fetches the new days
      (or the older days, if you ask for a longer range).
    * If the API says the range is too long (1-min data usually allows fewer days per request than 5-min),
      the script halves the chunk and keeps using the smaller size for the rest of the run.
    * If the API returns less than a chunk asked for, the script splits that chunk and, after that, uses smaller chunks.
    * Today's (possibly incomplete) day is never downloaded: --to defaults to yesterday.
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
from datetime import date, datetime, timedelta, time as dtime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
EXCHANGE_SEGMENT = "nse_cm"
INTERVAL = "1min"                  # if the API rejects this string, check the Kotak Neo docs for the accepted value
FIRST_MINUTES = 5                  # keep only the first N minutes of each session
SESSION_OPEN = dtime(9, 15)        # NSE open (candle START time). Use dtime(9, 16) if the API stamps candles with END time
SESSION_CUTOFF = (datetime.combine(date.today(), SESSION_OPEN) + timedelta(minutes=FIRST_MINUTES)).time()  # 09:20, exclusive

DAYS_BACK = 365                    # default range: this many calendar days ending at --to
MAX_CHUNK_DAYS = 28                # upper limit for a request; the script shrinks it by itself if the API says "too long"
CHUNK_DAYS = 28                    # calendar days per historical_data request
MIN_CHUNK_DAYS = 1
API_SLEEP_SECONDS = 1.0            # pause after every API call; raised automatically after a 429 and eased back later
MAX_RETRIES = 5
MAX_CONSECUTIVE_FAILED_SYMBOLS = 10    # stop the run if this many stocks in a row fail (logged out? API down?)
SERIES = ("EQ",)                   # which series to download when the stock list has a SERIES column
GAP_WARN_RATIO = 0.85              # warn when a stock has fewer trading days than this share of the weekdays it spans

DATA_DIR = Path("./nse_1min_first5_data")
STOCKS_DIR = DATA_DIR / "stocks"
PARTS_DIR = DATA_DIR / "_parts"
STATE_FILE = DATA_DIR / "state.json"
UNIVERSE_FILE = DATA_DIR / "universe.csv"
TOKEN_FILE = DATA_DIR / "tokens.json"

load_dotenv()


class AbortRun(Exception):
    pass


class RangeTooLong(Exception):
    pass


# ─────────────────────────────────────────────
# small helpers
# ─────────────────────────────────────────────
def safe_name(sym):
    return re.sub(r"[^A-Za-z0-9_-]", "_", sym)


def read_json(path, default):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)                      # atomic: a crash never leaves a half-written state file


def d2s(d):
    return d.isoformat() if d else None


def s2d(s):
    return date.fromisoformat(s) if s else None


# ─────────────────────────────────────────────
# Kotak API (same login / calls as the backtest scripts)
# ─────────────────────────────────────────────
_client = None
_sleep = API_SLEEP_SECONDS
_ok_streak = 0
api_calls = 0


def _require_env(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise SystemExit(f"Missing {name} in .env file")
    return value


def get_client():
    global _client
    if _client is not None:
        return _client
    from neo_api_client import NeoAPI

    for name in ("CONSUMER_KEY", "MOBILE_NUMBER", "UCC"):
        _require_env(name)
    client = NeoAPI(consumer_key=os.getenv("CONSUMER_KEY").strip(), environment="prod")
    totp = input("Enter current 6-digit TOTP: ").strip()
    client.totp_login(mobile_number=os.getenv("MOBILE_NUMBER").strip(), ucc=os.getenv("UCC").strip(), totp=totp)
    client.totp_validate(mpin=_require_env("MPIN"))
    print("Logged in.")
    _client = client
    return client


def is_rate_limited(resp):
    return isinstance(resp, dict) and (
        resp.get("code") == 429
        or "rate limit" in str(resp.get("error", "")).lower()
        or "too many" in str(resp.get("message", "")).lower()
    )


def _pause(rate_limited=False):
    """Sleep after a call. A 429 slows the whole run down; a long streak of successes speeds it up again."""
    global _sleep, _ok_streak
    if rate_limited:
        _sleep, _ok_streak = min(_sleep * 1.5, 8.0), 0
    else:
        _ok_streak += 1
        if _ok_streak >= 50 and _sleep > API_SLEEP_SECONDS:
            _sleep, _ok_streak = max(API_SLEEP_SECONDS, _sleep * 0.9), 0
    time.sleep(_sleep)


last_search_raw = None


def search_scrip(text):
    global last_search_raw
    result = None
    for attempt in range(MAX_RETRIES):
        result = get_client().search_scrip(exchange_segment=EXCHANGE_SEGMENT, symbol=text)
        if not is_rate_limited(result):
            break
        wait = 10 * (attempt + 1)
        print(f"    rate limited on search_scrip - waiting {wait}s")
        _pause(rate_limited=True)
        time.sleep(wait)
    _pause()
    last_search_raw = result
    return result if isinstance(result, list) else result.get("data", []) if isinstance(result, dict) else []


def _norm_name(x):
    return re.sub(r"[^A-Z0-9&]", "", str(x).upper())


def _norm(x):
    """Same normalisation as index_backtest.py: upper case, letters and digits only."""
    return re.sub(r"[^A-Z0-9]", "", str(x).upper())


def _matches(r, sym, series):
    """A search_scrip row is the wanted stock when its trading symbol is SYMBOL-<series> (ignoring case/punctuation),
    or its name is the symbol and its group is <series>. Both ways give the same -EQ stock."""
    if _norm(r.get("pTrdSymbol", "")) == _norm(f"{sym}-{series}"):
        return True
    return _norm(r.get("pSymbolName", "")) == _norm(sym) and str(r.get("pGroup") or "").strip().upper() == series.upper()


def check_cli(symbols):
    """python download_nse_1min_first5.py --check WAAREERTL,SOLARWORLD,RELIANCE
    Shows exactly what search_scrip returns for the plain symbol and for SYMBOL-EQ, and whether a row matches."""
    for sym in [x.strip() for x in symbols.split(",") if x.strip()]:
        sym = sym[:-3] if sym.upper().endswith("-EQ") else sym
        for q in (sym, f"{sym}-EQ"):
            rows = search_scrip(q)
            print(f"\n--- searched '{q}': {len(rows)} row(s) ---")
            if not rows:
                print(f"  raw response: {str(last_search_raw)[:300]}")
            for r in rows[:12]:
                print(f"  pSymbol={r.get('pSymbol')!s:<9} pTrdSymbol={r.get('pTrdSymbol')!s:<20} "
                      f"pSymbolName={r.get('pSymbolName')!s:<20} group={r.get('pGroup')}"
                      f"{'   <-- MATCH' if _matches(r, sym, 'EQ') else ''}")


def get_token(sym, series="EQ"):
    """Instrument token via search_scrip, cached in tokens.json.
    series "EQ" (default): "-EQ" is appended to every symbol - searches the plain SYMBOL, then SYMBOL-EQ, and
    accepts only the SYMBOL-EQ row (matched on its trading symbol or on its name with group EQ).
    series "AUTO": tries SYM-EQ first, then the plain name (indices such as BANKNIFTY have no series), then
    SYM-BE / -BZ / -SM / -ST, then a row with the same company name."""
    cache = read_json(TOKEN_FILE, {})
    key = f"{sym}-{series}"
    if key in cache:
        return cache[key]
    auto = series in ("AUTO", "", None)
    wanted = [f"{sym}-EQ", sym, f"{sym}-BE", f"{sym}-BZ", f"{sym}-SM", f"{sym}-ST"] if auto else [f"{sym}-{series}"]
    # like index_backtest.py / the project script: search the plain symbol first, then SYMBOL-<series>
    queries = [sym] if auto else [sym, f"{sym}-{series}"]

    match, rows, seen = None, [], []
    for q in queries:
        rows = search_scrip(q)
        seen += rows
        if auto:
            for w in wanted:
                match = next((r for r in rows if r.get("pTrdSymbol") == w), None)
                if match:
                    break
        else:
            match = next((r for r in rows if _matches(r, sym, series)), None)
        if match:
            break
    if match is None and auto and rows:             # AUTO only: same company name in any other series
        pref = {"EQ": 0, "BE": 1, "BZ": 2, "SM": 3, "ST": 4}
        same = [r for r in rows if _norm_name(r.get("pSymbolName")) == _norm_name(sym)]
        if same:
            match = sorted(same, key=lambda r: pref.get(str(r.get("pGroup")), 9))[0]
            print(f"    {sym}: matched by name -> {match.get('pTrdSymbol')} (group {match.get('pGroup')})")
    if match is None:
        if not seen:
            print(f"    {sym}: search_scrip returned NO rows for {queries}. Raw response: {str(last_search_raw)[:300]}")
        else:
            print(f"    {sym}: no {wanted[0]} row (searched {queries}). search_scrip returned: "
                  f"{[(r.get('pTrdSymbol'), r.get('pGroup')) for r in seen[:6]]}  -> try --series auto if it trades in another series")
        return None
    token = str(match.get("pSymbol") or match.get("instrument_token"))
    cache[key] = token
    write_json(TOKEN_FILE, cache)
    return token


def history_request(neosymbol, a, b):
    """One historical_data call for a..b (inclusive). Returns a DataFrame (indexed by candle start; may be empty)
    holding only the first FIRST_MINUTES minutes of each day, or None on an API error.
    Raises RangeTooLong when the API says the date range exceeds its maximum."""
    global api_calls
    resp = None
    for attempt in range(MAX_RETRIES):
        try:
            api_calls += 1
            resp = get_client().historical_data(
                neosymbol=neosymbol, interval=INTERVAL,
                from_date=str(a), to_date=str(b + timedelta(days=1)),   # +1 day: works whether to_date is inclusive or not
            )
        except Exception as e:
            print(f"    attempt {attempt + 1} failed: {e}")
            time.sleep(2 * (attempt + 1))
            continue
        if is_rate_limited(resp):
            wait = 10 * (attempt + 1)
            print(f"    rate limited - waiting {wait}s, retry {attempt + 1}/{MAX_RETRIES} (pace slowed to {min(_sleep * 1.5, 8.0):.1f}s)")
            _pause(rate_limited=True)
            time.sleep(wait)
            continue
        break
    _pause()

    if not (isinstance(resp, dict) and str(resp.get("status", "")).lower() == "success"):
        if "exceed" in str(resp).lower() and a != b:
            raise RangeTooLong()
        print(f"    API error for {neosymbol} ({a} -> {b}): {str(resp)[:200]}")
        return None
    rows = [r[:6] for r in resp["data"]["candles"]]
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if not rows:
        return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], name="ts"))
    df = pd.DataFrame(rows, columns=["ts"] + cols)
    df["ts"] = pd.to_datetime(df["ts"].astype(str).str[:19])          # wall-clock IST
    df = df.drop_duplicates("ts").set_index("ts").sort_index()
    day_of = df.index.date
    df = df[(day_of >= a) & (day_of <= b)]            # to_date was b+1: drop any candles of the next day (e.g. today, still trading)
    # keep only the first FIRST_MINUTES minutes of the session: 09:15, 09:16, 09:17, 09:18, 09:19
    keep = np.array([SESSION_OPEN <= t < SESSION_CUTOFF for t in df.index.time], dtype=bool)
    df = df[keep].copy()
    df[cols] = df[cols].astype(float)
    df["Volume"] = df["Volume"].fillna(0).astype("int64")
    return df


chunk_days = CHUNK_DAYS


def _concat(left, right):
    return pd.concat([x for x in (left, right) if len(x)]) if (len(left) or len(right)) else left


def fetch_chunk(neosymbol, a, b):
    """Download a..b.
    * If the API says the range is too long, the range is halved and the chunk size is reduced for the rest of the run.
    * If the API clearly returned less than asked for (no candles near the end of the range), the range is split
      in two and each half is fetched separately."""
    global chunk_days
    try:
        df = history_request(neosymbol, a, b)
    except RangeTooLong:
        span = (b - a).days + 1
        chunk_days = max(MIN_CHUNK_DAYS, span // 2)
        print(f"    API says range too long - chunk size reduced to {chunk_days} day(s)")
        mid = a + timedelta(days=span // 2 - 1)
        left, right = fetch_chunk(neosymbol, a, mid), fetch_chunk(neosymbol, mid + timedelta(days=1), b)
        if left is None or right is None:
            return None
        return _concat(left, right)
    if df is None:
        return None
    span = (b - a).days + 1
    if span > 5 and len(df):
        first, last = df.index.min().date(), df.index.max().date()
        end_short, start_short = (b - last).days > 5, (first - a).days > 5   # weekend + holidays are at most ~5 days
        if end_short or start_short:
            mid = a + timedelta(days=span // 2 - 1)
            if end_short and chunk_days > MIN_CHUNK_DAYS and span >= chunk_days:
                chunk_days = max(MIN_CHUNK_DAYS, chunk_days // 2)
                print(f"    API returned less than requested - chunk size reduced to {chunk_days} day(s)")
            left, right = fetch_chunk(neosymbol, a, mid), fetch_chunk(neosymbol, mid + timedelta(days=1), b)
            if left is None or right is None:
                return None
            return _concat(left, right)
    return df


# ─────────────────────────────────────────────
# stock list
# ─────────────────────────────────────────────
def universe_from_file(path, default_series="EQ"):
    """.txt (symbols separated by commas / spaces / new lines) or .csv with a SYMBOL column (optionally SERIES)."""
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"Symbols file not found: {p}")
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p, skipinitialspace=True)
        df.columns = [str(c).strip().upper() for c in df.columns]
        if "SYMBOL" not in df.columns:
            raise SystemExit(f"{p} has no SYMBOL column (columns: {list(df.columns)})")
        if "SERIES" in df.columns:
            df = df[df["SERIES"].astype(str).str.strip().isin(SERIES)]
        syms = df["SYMBOL"].astype(str).str.strip()
        series = df["SERIES"].astype(str).str.strip() if "SERIES" in df.columns else pd.Series("EQ", index=df.index)
        out = pd.DataFrame({"symbol": syms, "series": series, "token": ""})
    else:
        text = "\n".join(l for l in p.read_text().splitlines() if not l.strip().startswith("#"))
        syms = [x for x in re.split(r"[,;\s]+", text) if x]               # commas, semicolons, spaces and new lines
        syms = [x[:-3] if x.upper().endswith("-EQ") else x for x in syms]
        out = pd.DataFrame({"symbol": syms, "series": default_series, "token": ""})   # EQ: "-EQ" is appended to every symbol
    return out.drop_duplicates("symbol").reset_index(drop=True)


def universe_from_scrip_master():
    """BEST EFFORT, untested: ask the SDK for the instrument master of nse_cm and keep the EQ rows."""
    client = get_client()
    res = client.scrip_master(exchange_segment=EXCHANGE_SEGMENT)

    def urls(x):
        if isinstance(x, str) and x.startswith("http"):
            return [x]
        if isinstance(x, dict):
            return [u for v in x.values() for u in urls(v)]
        if isinstance(x, (list, tuple)):
            return [u for v in x for u in urls(v)]
        return []

    for u in urls(res):
        try:
            df = pd.read_csv(u, sep=None, engine="python")
        except Exception as e:
            print(f"    could not read {u}: {e}")
            continue
        df.columns = [str(c).strip().rstrip(";") for c in df.columns]
        if {"pSymbol", "pTrdSymbol"} <= set(df.columns):
            trd = df["pTrdSymbol"].astype(str).str.strip()
            keep = trd[trd.str.endswith(tuple(f"-{s}" for s in SERIES))]
            out = pd.DataFrame({"symbol": keep.str.rsplit("-", n=1).str[0],
                                "series": keep.str.rsplit("-", n=1).str[1],
                                "token": df.loc[keep.index, "pSymbol"].astype(str)})
            return out.drop_duplicates("symbol").reset_index(drop=True)
    raise SystemExit("--scrip-master did not return a readable instrument file. Use --symbols-file instead "
                     "(for example NSE's EQUITY_L.csv).")


def load_universe(args):
    DATA_DIR.mkdir(exist_ok=True)
    if args.symbols_file:
        uni = universe_from_file(args.symbols_file, "AUTO" if args.series.lower() == "auto" else args.series.upper())
    elif args.scrip_master:
        uni = universe_from_scrip_master()
    elif UNIVERSE_FILE.exists():
        uni = pd.read_csv(UNIVERSE_FILE, dtype=str, keep_default_na=False)
    else:
        raise SystemExit("No stock list yet. Run once with  --symbols-file <file>  (symbols one per line, or NSE EQUITY_L.csv).")
    uni.to_csv(UNIVERSE_FILE, index=False)
    print(f"Stock list: {len(uni)} symbol(s) ({UNIVERSE_FILE})")
    return uni


# ─────────────────────────────────────────────
# per-stock download
# ─────────────────────────────────────────────
def chunk_ranges(a, b, n):
    out, cur = [], a
    while cur <= b:
        end = min(cur + timedelta(days=n - 1), b)
        out.append((cur, end))
        cur = end + timedelta(days=1)
    return out


def needed_segments(start, end, cf, ct):
    """Parts of start..end that are not already covered by cf..ct."""
    if cf is None or ct is None:
        return [(start, end)]
    segs = []
    if start < cf:
        segs.append((start, min(end, cf - timedelta(days=1))))
    if end > ct:
        segs.append((max(start, ct + timedelta(days=1)), end))
    return segs


def merge_parts(sym):
    """Merge _parts/<sym>/*.parquet (+ the existing stock file) into stocks/<sym>.parquet, atomically."""
    pdir, target = PARTS_DIR / safe_name(sym), STOCKS_DIR / f"{safe_name(sym)}.parquet"
    frames = [pd.read_parquet(p) for p in sorted(pdir.glob("*.parquet"))] if pdir.exists() else []
    if target.exists():
        frames.insert(0, pd.read_parquet(target))
    frames = [f for f in frames if len(f)]
    if not frames:
        return None
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    STOCKS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, compression="zstd")
    os.replace(tmp, target)
    return df


def process_symbol(sym, series, known_token, ent, start, end):
    """Download what is missing for one stock. Returns True on success. Updates the state entry `ent`."""
    token = known_token or ent.get("token") or get_token(sym, series)
    if not token:
        ent.update(status="no_token", error="not found in search_scrip")
        return False
    ent["token"] = token
    ent.setdefault("status", "in_progress")
    cf, ct = s2d(ent.get("covered_from")), s2d(ent.get("covered_to"))
    segs = needed_segments(start, end, cf, ct)
    neosymbol = f"{EXCHANGE_SEGMENT}|{token}"
    pdir = PARTS_DIR / safe_name(sym)

    for a, b in segs:
        for ca, cb in chunk_ranges(a, b, chunk_days):
            stem = f"{ca:%Y%m%d}_{cb:%Y%m%d}"
            if (pdir / f"{stem}.parquet").exists() or (pdir / f"{stem}.empty").exists():
                continue                                   # chunk finished in an earlier run
            df = fetch_chunk(neosymbol, ca, cb)
            if df is None:
                ent.update(status="error", error=f"API error for {ca} -> {cb}")
                return False
            pdir.mkdir(parents=True, exist_ok=True)
            if len(df):
                tmp = pdir / f"{stem}.tmp"
                df.to_parquet(tmp, compression="zstd")
                os.replace(tmp, pdir / f"{stem}.parquet")
            else:
                (pdir / f"{stem}.empty").touch()

    merged = merge_parts(sym)
    shutil.rmtree(pdir, ignore_errors=True)
    ent["covered_from"] = d2s(min(start, cf) if cf else start)
    ent["covered_to"] = d2s(max(end, ct) if ct else end)
    ent.pop("error", None)
    ent.pop("warn", None)
    if merged is None or merged.empty:
        ent.update(status="no_data", rows=0, days=0)
        return True
    days = sorted(set(merged.index.date))
    weekdays = int(np.busday_count(days[0], days[-1] + timedelta(days=1)))
    ent.update(status="done", rows=int(len(merged)), days=len(days), first=d2s(days[0]), last=d2s(days[-1]))
    warns = []
    if weekdays >= 20 and len(days) < GAP_WARN_RATIO * weekdays:
        warns.append(f"only {len(days)} trading days between {days[0]} and {days[-1]} ({weekdays} weekdays) - possible gaps")
    short_days = int((merged.groupby(merged.index.date).size() < FIRST_MINUTES).sum())
    if short_days:
        warns.append(f"{short_days} day(s) have fewer than {FIRST_MINUTES} candles (illiquid minutes or missing data)")
    if warns:
        ent["warn"] = "; ".join(warns)
    return True


# ─────────────────────────────────────────────
# status / main
# ─────────────────────────────────────────────
def status_cli():
    st = read_json(STATE_FILE, {})
    if not st:
        print("No state yet (nothing downloaded).")
        return
    uni = pd.read_csv(UNIVERSE_FILE, dtype=str, keep_default_na=False) if UNIVERSE_FILE.exists() else None
    counts = {}
    for e in st.values():
        counts[e.get("status", "?")] = counts.get(e.get("status", "?"), 0) + 1
    total = len(uni) if uni is not None else len(st)
    print(f"Stocks in list: {total} | in state: {len(st)} | " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    if uni is not None:
        print(f"Not started: {total - len(st)}")
    rows = sum(e.get("rows", 0) for e in st.values())
    size = sum(f.stat().st_size for f in STOCKS_DIR.glob("*.parquet")) / 1e6 if STOCKS_DIR.exists() else 0
    print(f"Candles stored: {rows:,} | parquet size: {size:,.0f} MB")
    bad = [(s, e) for s, e in st.items() if e.get("status") in ("error", "no_token")]
    if bad:
        print("\nFailed (retried automatically on the next run):")
        for s, e in bad[:30]:
            print(f"  {s:<14} {e.get('status')}: {e.get('error', '')}")
        if len(bad) > 30:
            print(f"  ... and {len(bad) - 30} more")
    warn = [(s, e["warn"]) for s, e in st.items() if e.get("warn")]
    if warn:
        print("\nWarnings:")
        for s, w in warn[:30]:
            print(f"  {s:<14} {w}")
        if len(warn) > 30:
            print(f"  ... and {len(warn) - 30} more")


def parse_args():
    p = argparse.ArgumentParser(description="Bulk NSE 1-min (first 5 minutes of each day) downloader (Parquet, resumable)")
    p.add_argument("--symbols-file", help="text file (one symbol per line) or NSE EQUITY_L.csv")
    p.add_argument("--scrip-master", action="store_true", help="try to build the stock list from the API's instrument master (untested)")
    p.add_argument("--days", type=int, default=DAYS_BACK, help="calendar days back from --to (default 365)")
    p.add_argument("--from", dest="from_date", help="start date YYYY-MM-DD (overrides --days)")
    p.add_argument("--to", dest="to_date", help="end date YYYY-MM-DD (default: yesterday)")
    p.add_argument("--chunk-days", type=int, default=CHUNK_DAYS, help="calendar days per request (shrinks by itself if the API says too long)")
    p.add_argument("--sleep", type=float, default=API_SLEEP_SECONDS, help="seconds to pause after each API call")
    p.add_argument("--series", default="EQ", help='series appended to every symbol of a text list (default EQ -> SYMBOL-EQ). '
                   '"auto" = try SYM-EQ, the plain name, then BE/BZ/SM/ST')
    p.add_argument("--only", help="comma-separated symbols to download")
    p.add_argument("--limit", type=int, help="only the first N stocks (trial run)")
    p.add_argument("--retry-no-data", action="store_true", help="also retry stocks that earlier returned no data at all")
    p.add_argument("--status", action="store_true", help="show progress and exit")
    p.add_argument("--check", help="comma-separated symbols: show what search_scrip returns for each, then exit")
    return p.parse_args()


def main():
    global chunk_days, API_SLEEP_SECONDS, _sleep
    args = parse_args()
    if args.status:
        return status_cli()
    if args.check:
        return check_cli(args.check)
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        raise SystemExit("pyarrow is needed for Parquet files:  pip install pyarrow")
    if args.chunk_days > MAX_CHUNK_DAYS:
        print(f"Note: --chunk-days {args.chunk_days} is above the limit set in the script - using {MAX_CHUNK_DAYS}.")
    chunk_days = min(max(MIN_CHUNK_DAYS, args.chunk_days), MAX_CHUNK_DAYS)
    API_SLEEP_SECONDS = _sleep = args.sleep

    end = datetime.strptime(args.to_date, "%Y-%m-%d").date() if args.to_date else date.today() - timedelta(days=1)
    start = datetime.strptime(args.from_date, "%Y-%m-%d").date() if args.from_date else end - timedelta(days=args.days - 1)
    if end < start:
        raise SystemExit("--to must not be before --from")

    uni = load_universe(args)
    if args.only:
        wanted = {s.strip().upper() for s in args.only.split(",")}
        uni = uni[uni["symbol"].str.upper().isin(wanted)]
    if args.limit:
        uni = uni.head(args.limit)

    st = read_json(STATE_FILE, {})
    junk = [k for k in st if re.search(r"[,;\s]", k)]            # entries left by an old run that read a comma-separated list as ONE symbol
    for k in junk:
        del st[k]
    if junk:
        write_json(STATE_FILE, st)
        print(f"Removed {len(junk)} invalid entry/entries from state.json (a whole symbol list had been stored as one symbol).")

    def complete(sym):
        e = st.get(sym, {})
        if e.get("status") == "no_data" and not args.retry_no_data:
            cf, ct = s2d(e.get("covered_from")), s2d(e.get("covered_to"))
            return cf is not None and cf <= start and ct >= end
        if e.get("status") not in ("done", "no_data"):
            return False
        cf, ct = s2d(e.get("covered_from")), s2d(e.get("covered_to"))
        return cf is not None and cf <= start and ct >= end

    todo = [r for r in uni.to_dict("records") if not complete(r["symbol"])]
    print(f"Range {start} -> {end} | {len(uni)} stock(s) selected, {len(uni) - len(todo)} already complete, "
          f"{len(todo)} to download | chunk {chunk_days} days, pace {_sleep}s | "
          f"interval {INTERVAL}, keeping {SESSION_OPEN:%H:%M}-{SESSION_CUTOFF:%H:%M}")
    if not todo:
        print("Nothing to do.")
        return status_cli()

    t0, done_now, failed_in_row, failed = time.time(), 0, 0, []
    try:
        for n, r in enumerate(todo, 1):
            sym, series, token = r["symbol"], r.get("series") or "EQ", (r.get("token") or "").strip()
            ent = st.setdefault(sym, {})
            t_sym, calls0 = time.time(), api_calls
            ok = process_symbol(sym, series, token, ent, start, end)
            ent["updated"] = datetime.now().isoformat(timespec="seconds")
            write_json(STATE_FILE, st)
            done_now += 1
            avg = (time.time() - t0) / done_now
            eta_h = avg * (len(todo) - n) / 3600
            if ok:
                failed_in_row = 0
                print(f"[{n}/{len(todo)}] {sym:<14} {ent.get('status'):<8} {ent.get('rows', 0):>7,} candles, "
                      f"{ent.get('days', 0)} days | {api_calls - calls0} call(s), {time.time() - t_sym:.0f}s | "
                      f"ETA {eta_h:.1f} h" + (f" | WARN {ent['warn']}" if ent.get("warn") else ""))
            else:
                failed.append(sym)
                failed_in_row = failed_in_row + 1 if ent.get("status") == "error" else 0   # "no_token" is not an outage
                print(f"[{n}/{len(todo)}] {sym:<14} FAILED ({ent.get('error')})")
                if failed_in_row >= MAX_CONSECUTIVE_FAILED_SYMBOLS:
                    raise AbortRun(f"{failed_in_row} stocks failed in a row - possibly logged out or the API is down.")
    except KeyboardInterrupt:
        print("\nInterrupted. Progress is saved - run the same command again to resume.")
    except AbortRun as e:
        print(f"\nSTOPPED: {e}\nProgress is saved - fix the problem and run the same command again to resume.")
    finally:
        write_json(STATE_FILE, st)

    print(f"\nThis run: {done_now} stock(s) processed, {len(failed)} failed, {api_calls} API call(s), "
          f"{(time.time() - t0) / 60:.1f} min")
    status_cli()


if __name__ == "__main__":
    main()

    # python download_nse_1min_first5.py --symbols-file symbols.txt --limit 3
