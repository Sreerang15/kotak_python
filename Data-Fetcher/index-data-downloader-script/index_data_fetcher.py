"""
Index 5-min historical data fetcher (Kotak Neo)
-----------------------------------------------
Downloads candles for the indices below and caches them as one CSV per index per day in
./hist_cache_index  (the same layout the FVG backtest reads).

Install:
    pip install kotakneoapi python-dotenv pandas

.env:
    CONSUMER_KEY=...
    MOBILE_NUMBER=+91...
    UCC=...
    MPIN=...

USAGE
    python index_data_fetcher.py                                   # uses FROM_DATE / TO_DATE below
    python index_data_fetcher.py --from 2026-11-01 --to 2026-11-25
    python index_data_fetcher.py --symbols BANKNIFTY,NIFTYIT
    python index_data_fetcher.py --find                            # search every word in FIND_KEYWORDS
    python index_data_fetcher.py --find nft cnx                    # only these words (add --all for stocks too)
    python index_data_fetcher.py --list-indices
    python index_data_fetcher.py --probe-names --to 2026-11-25

Candle timestamps = candle START times (IST). Today's candles are not fetched (the day may still be trading).
Days with no data (holidays) get an .empty marker so they are not requested again.
"""

import argparse
import json
import os
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
SYMBOLS = [
    "NFTCONSDUR", "NIFTYFMCG", "CNXMEDIA", "NIFTYAUTO", "NIFTOILGAS",
    "NIFTYPSUBANK", "NIFPVTBANK", "NFTHEALTHC",
    "NIFTYPHARMA", "CNXMETAL", "NIFTYIT", "CNXREALTY",
]
SEARCH_ALIASES = {                 # other names tried when the symbol itself finds nothing
    "NFTCONSDUR":   ["Nifty Consumer Durables", "NIFTY CONSUMER DURABLES", "NIFTY CONSR DURBL"],
    "NIFTYFMCG":    ["Nifty FMCG", "NIFTY FMCG"],
    "CNXMEDIA":     ["Nifty Media", "NIFTY MEDIA"],
    "NIFTYAUTO":    ["Nifty Auto", "NIFTY AUTO"],
    "NIFTOILGAS":   ["Nifty Oil & Gas", "NIFTY OIL AND GAS", "NIFTY OIL GAS"],
    "NIFTYPSUBANK": ["Nifty PSU Bank", "NIFTY PSU BANK"],
    "NIFPVTBANK":   ["Nifty Pvt Bank", "Nifty PVT Bank", "Nifty Private Bank", "NIFTY PRIVATE BANK", "NIFTY PVT BANK",
                     "NIFTY PRIVATE BK", "Nifty Priv Bank", "NIFTYPVTBANK", "Nifty Private Banks", "Nifty Pvt. Bank"],
    "BANKNIFTY":    ["Nifty Bank", "NIFTY BANK"],
    "NFTHEALTHC":   ["Nifty Healthcare Index", "NIFTY HEALTHCARE", "Nifty Healthcare"],
    "FINNIFTY":     ["Nifty Financial Services", "NIFTY FIN SERVICE", "Nifty Fin Service"],
    "NIFTYPHARMA":  ["Nifty Pharma", "NIFTY PHARMA"],
    "CNXMETAL":     ["Nifty Metal", "NIFTY METAL"],
    "NIFTYIT":      ["Nifty IT", "NIFTY IT"],
    "CNXREALTY":    ["Nifty Realty", "NIFTY REALTY"],
}
FIND_KEYWORDS = ["NFT", "CNX", "NIF", "NIFTY", "BANK", "FIN", "MEDIA", "CONS", "NSE"]
SYMBOL_OVERRIDES = {               # symbol -> value used in 'nse_cm|<value>'
    "BANKNIFTY": "26009",              # tokens from search_scrip
    "FINNIFTY": "26037",
    "NFTCONSDUR": "NIFTY CONSR DURBL",  # index NAMES that historical_data accepts
    "NIFTYFMCG": "Nifty FMCG",
    "CNXMEDIA": "Nifty Media",
    "NIFTYAUTO": "Nifty Auto",
    "NIFTOILGAS": "NIFTY OIL AND GAS",
    "NIFTYPSUBANK": "Nifty PSU Bank",
    "NFTHEALTHC": "NIFTY HEALTHCARE",
    "NIFTYPHARMA": "Nifty Pharma",
    "CNXMETAL": "Nifty Metal",
    "NIFTYIT": "Nifty IT",
    "CNXREALTY": "Nifty Realty",
    "NIFPVTBANK": "Nifty Pvt Bank",
}

FROM_DATE = "2026-11-01"           # default date range (overridden by --from / --to)
TO_DATE = "2026-11-25"

EXCHANGE_SEGMENT = "nse_cm"
INTERVAL = "5min"
API_SLEEP_SECONDS = 1.5
MAX_RETRIES = 5
CACHE_DIR = Path(".././hist_cache_index")
TOKEN_CACHE_FILE = CACHE_DIR / "tokens.json"
REFRESH_CACHE = False
CHUNK_DAYS = 10                    # calendar days per historical_data request (1 = one request per day)
OUT_DIR = Path("./index_backtest_output")


# ─────────────────────────────────────────────
# Kotak API helpers
# ─────────────────────────────────────────────
_client = None

load_dotenv()  # reads .env from the current directory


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

    consumer_key = _require_env("CONSUMER_KEY")
    mobile = _require_env("MOBILE_NUMBER")
    ucc = _require_env("UCC")
    mpin = _require_env("MPIN")
    client = NeoAPI(consumer_key=consumer_key, environment="prod")
    totp = input("Enter current 6-digit TOTP: ").strip()
    client.totp_login(mobile_number=mobile, ucc=ucc, totp=totp)
    client.totp_validate(mpin=mpin)
    print("Logged in.")
    _client = client
    return client


def is_rate_limited(resp):
    return isinstance(resp, dict) and (
        resp.get("code") == 429
        or "rate limit" in str(resp.get("error", "")).lower()
        or "too many" in str(resp.get("message", "")).lower()
    )


def _norm(x):
    return re.sub(r"[^A-Z0-9]", "", str(x).upper())


def _search(client, text):
    """search_scrip with rate-limit retries; returns a list of rows."""
    result = None
    for attempt in range(MAX_RETRIES):
        result = client.search_scrip(exchange_segment=EXCHANGE_SEGMENT, symbol=text)
        if not is_rate_limited(result):
            break
        wait = 10 * (attempt + 1)
        print(f"    rate limited on search_scrip - waiting {wait}s")
        time.sleep(wait)
    time.sleep(API_SLEEP_SECONDS)
    return result if isinstance(result, list) else result.get("data", []) if isinstance(result, dict) else []


def _row_names(r):
    return {_norm(r.get("pTrdSymbol", "")), _norm(r.get("pSymbolName", ""))}


def get_token(client, sym):
    """Token (or accepted name) of an index: SYMBOL_OVERRIDES, then tokens.json, then search_scrip."""
    if sym in SYMBOL_OVERRIDES:
        return str(SYMBOL_OVERRIDES[sym])
    CACHE_DIR.mkdir(exist_ok=True)
    cache = json.loads(TOKEN_CACHE_FILE.read_text()) if TOKEN_CACHE_FILE.exists() else {}
    if sym in cache:
        return cache[sym]

    queries = [sym] + SEARCH_ALIASES.get(sym, [])
    wanted = {_norm(q) for q in queries}
    seen, match = [], None
    for q in queries:
        rows = _search(client, q)
        seen += rows
        match = next((r for r in rows if _row_names(r) & wanted), None)
        if match:
            break
    if match is None:
        print(f"    could not find {sym} (tried searches: {queries}). Candidates returned: "
              f"{[(r.get('pTrdSymbol'), r.get('pSymbolName')) for r in seen[:6]] or 'none'}")
        print("    Run:  python index_data_fetcher.py --find <part of the index name>   to list the real names/tokens,")
        print(f"    then set SYMBOL_OVERRIDES[\"{sym}\"] = \"<pSymbol>\" at the top of the file.")
        return None
    token = str(match.get("pSymbol") or match.get("instrument_token"))
    print(f"    {sym}: token {token} ({match.get('pTrdSymbol')} / {match.get('pSymbolName')})")
    cache[sym] = token
    TOKEN_CACHE_FILE.write_text(json.dumps(cache, indent=2))
    return token


# ─────────────────────────────────────────────
# Symbol discovery tools
# ─────────────────────────────────────────────
def _is_index(r):
    """Index rows have no pGroup (stocks/ETFs have EQ, BE, SM, ...)."""
    return not str(r.get("pGroup") or "").strip() or str(r.get("pGroup")).strip().lower() == "none"


def find_cli(keywords):
    """Search search_scrip for keywords, print the hits and save them to a CSV."""
    show_all = "--all" in keywords
    keywords = [k for k in keywords if k != "--all"]
    words = [w.strip() for k in keywords for w in k.split(",") if w.strip()] or FIND_KEYWORDS
    client = get_client()
    print(f"Searching {len(words)} keyword(s) one by one: {words}")
    all_rows = []
    for w in words:
        rows = _search(client, w)
        total = len(rows)
        if not show_all:
            rows = [r for r in rows if _is_index(r)]
        print(f"\n--- '{w}': {len(rows)} {'row(s)' if show_all else 'index row(s)'} of {total} returned ---")
        if not rows:
            print("  (none)")
        for r in rows:
            print(f"  pSymbol={r.get('pSymbol')!s:<10} pTrdSymbol={r.get('pTrdSymbol')!s:<22} "
                  f"pSymbolName={r.get('pSymbolName')!s:<28} group={r.get('pGroup')} inst={r.get('pInstType')}")
            all_rows.append({"keyword": w, "pSymbol": r.get("pSymbol"), "pTrdSymbol": r.get("pTrdSymbol"),
                             "pSymbolName": r.get("pSymbolName"), "pGroup": r.get("pGroup"), "pInstType": r.get("pInstType")})
    if all_rows:
        OUT_DIR.mkdir(exist_ok=True)
        out = OUT_DIR / "index_search_results.csv"
        pd.DataFrame(all_rows).to_csv(out, index=False)
        print(f"\nAll results saved to {out}")


def list_indices_cli():
    """Sweep search_scrip with A-Z, 0-9 and index words, keep only index rows and save them."""
    client = get_client()
    queries = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") + ["NIFTY", "NIFTY ", "NSE", "CNX", "NFT", "SENSEX", "INDIA"]
    found = {}
    print(f"Sweeping {len(queries)} search texts for index rows (one call each, ~{len(queries) * API_SLEEP_SECONDS:.0f}s)...")
    for q in queries:
        try:
            rows = _search(client, q)
        except Exception as e:
            print(f"  '{q}': failed ({e})")
            continue
        new = [r for r in rows if _is_index(r) and str(r.get("pSymbol")) not in found]
        for r in new:
            found[str(r.get("pSymbol"))] = r
        print(f"  '{q}': {len(rows)} rows, {len(new)} new index row(s)")
    print(f"\n=== {len(found)} index row(s) found ===")
    for k, r in sorted(found.items(), key=lambda kv: str(kv[1].get("pTrdSymbol"))):
        print(f"  pSymbol={k:<10} pTrdSymbol={r.get('pTrdSymbol')!s:<24} pSymbolName={r.get('pSymbolName')}")
    if found:
        OUT_DIR.mkdir(exist_ok=True)
        out = OUT_DIR / "all_indices.csv"
        pd.DataFrame([{"pSymbol": k, "pTrdSymbol": r.get("pTrdSymbol"), "pSymbolName": r.get("pSymbolName")}
                      for k, r in found.items()]).to_csv(out, index=False)
        print(f"\nSaved to {out}")


def probe_names_cli(end_day):
    """Try historical_data with index NAMES for symbols that have no token; save the ones that work."""
    client = get_client()
    CACHE_DIR.mkdir(exist_ok=True)
    cache = json.loads(TOKEN_CACHE_FILE.read_text()) if TOKEN_CACHE_FILE.exists() else {}
    start_day = end_day - timedelta(days=7)
    for sym in SYMBOLS:
        if sym in SYMBOL_OVERRIDES or sym in cache:
            print(f"{sym:<13} already known ({SYMBOL_OVERRIDES.get(sym) or cache.get(sym)})")
            continue
        worked = None
        for cand in [sym] + SEARCH_ALIASES.get(sym, []):
            neosymbol = f"{EXCHANGE_SEGMENT}|{cand}"
            resp = None
            for attempt in range(MAX_RETRIES):
                try:
                    resp = client.historical_data(neosymbol=neosymbol, interval=INTERVAL,
                                                  from_date=str(start_day), to_date=str(end_day + timedelta(days=1)))
                except Exception as e:
                    resp = {"error": str(e)}
                    break
                if is_rate_limited(resp):
                    time.sleep(10 * (attempt + 1))
                    continue
                break
            time.sleep(API_SLEEP_SECONDS)
            ok = isinstance(resp, dict) and str(resp.get("status", "")).lower() == "success" \
                and resp.get("data", {}).get("candles")
            print(f"  {sym:<13} {neosymbol!r:<42} -> {'CANDLES: ' + str(len(resp['data']['candles'])) if ok else 'no data'}")
            if ok:
                worked = cand
                break
        if worked:
            cache[sym] = worked
            TOKEN_CACHE_FILE.write_text(json.dumps(cache, indent=2))
            print(f"{sym:<13} WORKS with name '{worked}' (saved to tokens.json)")
        else:
            print(f"{sym:<13} no candidate name returned data")


# ─────────────────────────────────────────────
# Fetching and caching
# ─────────────────────────────────────────────
def _cache_path(sym, day):
    return CACHE_DIR / f"{re.sub(r'[^A-Za-z0-9_-]', '_', sym)}_{INTERVAL}_{day}.csv"


def _empty_path(sym, day):
    """Marker file: this day was requested and the API has no candles (holiday etc.)."""
    return CACHE_DIR / f"{re.sub(r'[^A-Za-z0-9_-]', '_', sym)}_{INTERVAL}_{day}.empty"


def _history_request(neosymbol, from_day, to_day):
    """One historical_data call for from_day..to_day (inclusive), with retries.
    Returns a DataFrame indexed by candle start (may be empty), or None on an API error."""
    client = get_client()
    resp = None
    for attempt in range(MAX_RETRIES):
        try:
            # to_date = next day so it works whether the API treats to_date as inclusive or not
            resp = client.historical_data(
                neosymbol=neosymbol, interval=INTERVAL,
                from_date=str(from_day), to_date=str(to_day + timedelta(days=1)),
            )
        except Exception as e:
            print(f"    attempt {attempt + 1} failed: {e}")
            time.sleep(2 * (attempt + 1))
            continue
        if is_rate_limited(resp):
            wait = 10 * (attempt + 1)
            print(f"    rate limited - waiting {wait}s, retry {attempt + 1}/{MAX_RETRIES}")
            time.sleep(wait)
            continue
        break
    time.sleep(API_SLEEP_SECONDS)

    if not (isinstance(resp, dict) and str(resp.get("status", "")).lower() == "success"):
        print(f"    no data returned for {neosymbol} ({from_day} -> {to_day}): {resp}")
        return None
    rows = [r[:6] for r in resp["data"]["candles"]]
    if not rows:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"], index=pd.DatetimeIndex([], name="ts"))
    df = pd.DataFrame(rows, columns=["ts", "Open", "High", "Low", "Close", "Volume"])
    df["ts"] = pd.to_datetime(df["ts"].astype(str).str[:19])  # wall-clock IST
    return df.drop_duplicates("ts").set_index("ts").sort_index().astype(float)


def _store(sym, df, wanted, exact):
    """Cache each wanted day of df. An .empty marker is written only when certain (single-day request,
    or a gap between returned days). Returns the days that could not be decided."""
    CACHE_DIR.mkdir(exist_ok=True)
    got = set(df.index.date) if df is not None and len(df) else set()
    lo, hi = (min(got), max(got)) if got else (None, None)
    undecided = []
    for day in wanted:
        if day in got:
            df[df.index.date == day].to_csv(_cache_path(sym, day))
            _empty_path(sym, day).unlink(missing_ok=True)
        elif exact or (lo is not None and lo < day < hi):
            _empty_path(sym, day).write_text("no data")
        else:
            undecided.append(day)
    return undecided


def prefetch(symbols, days):
    """Download every missing (index, day) in chunks of CHUNK_DAYS calendar days and cache it day by day."""
    today = date.today()
    t0 = time.time()
    total_calls = 0
    CACHE_DIR.mkdir(exist_ok=True)
    for sym in symbols:
        missing = [d for d in days if d < today and (REFRESH_CACHE or not (_cache_path(sym, d).exists()
                                                                          or _empty_path(sym, d).exists()))]
        if not missing:
            print(f"{sym:<13} nothing to fetch")
            continue
        token = get_token(get_client(), sym)
        if token is None:
            continue
        neosymbol = f"{EXCHANGE_SEGMENT}|{token}"
        chunk, i, calls = max(1, CHUNK_DAYS), 0, 0
        print(f"{sym:<13} fetching {len(missing)} missing day(s), chunk = {chunk} calendar day(s)")
        while i < len(missing):
            wanted = [d for d in missing[i:] if d <= missing[i] + timedelta(days=chunk - 1)]
            i += len(wanted)
            df = _history_request(neosymbol, wanted[0], wanted[-1])
            calls += 1
            if df is None:
                continue                              # API error: retried next run
            undecided = _store(sym, df, wanted, exact=len(wanted) == 1)
            for d in undecided:                       # edge days: ask for exactly that day to be sure
                single = _history_request(neosymbol, d, d)
                calls += 1
                if single is not None:
                    _store(sym, single, [d], exact=True)
            if len(wanted) > 1 and len(undecided) > len(wanted) * 0.3 and chunk > 2:
                chunk = max(2, chunk // 2)
                print(f"    API returned less than requested - chunk reduced to {chunk} day(s)")
        total_calls += calls
        print(f"    {sym}: {calls} API call(s), {len(missing)} day(s) processed")
    print(f"Fetch finished: {total_calls} API call(s) in {(time.time() - t0) / 60:.1f} min")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Index 5-min historical data fetcher")
    p.add_argument("--from", dest="from_date", default=FROM_DATE, help="start date YYYY-MM-DD")
    p.add_argument("--to", dest="to_date", default=TO_DATE, help="end date YYYY-MM-DD (inclusive)")
    p.add_argument("--find", nargs="*", default=None, help="search_scrip keyword(s), then exit")
    p.add_argument("--list-indices", action="store_true", help="list every index the API exposes, then exit")
    p.add_argument("--probe-names", action="store_true", help="test index names against historical_data, then exit")
    p.add_argument("--symbols", default=None, help="comma-separated subset of the index symbols")
    # parse_known_args so that "--find nft --all" reaches find_cli
    args, extra = p.parse_known_args()
    if extra:
        if extra == ["--all"] and args.find is not None:
            args.find.append("--all")
        else:
            p.error(f"unrecognized arguments: {' '.join(extra)}")
    return args


def main():
    args = parse_args()
    if args.probe_names:
        return probe_names_cli(datetime.strptime(args.to_date, "%Y-%m-%d").date())
    if args.list_indices:
        return list_indices_cli()
    if args.find is not None:
        return find_cli(args.find)

    start = datetime.strptime(args.from_date, "%Y-%m-%d").date()
    end = datetime.strptime(args.to_date, "%Y-%m-%d").date()
    if end < start:
        raise SystemExit("--to must not be before --from")
    symbols = [s.strip().upper() for s in args.symbols.split(",")] if args.symbols else SYMBOLS

    days, d = [], start
    while d <= end:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)

    print(f"Fetching {INTERVAL} candles | {start} -> {end} | {len(days)} weekday(s) | {len(symbols)} index(es)")
    prefetch(symbols, days)
    print(f"Cache folder: {CACHE_DIR.resolve()}")


if __name__ == "__main__":
    main()


    # python index_data_fetcher.py