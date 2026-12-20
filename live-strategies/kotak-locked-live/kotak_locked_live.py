"""
Kotak Neo - LOCKED MODEL, LIVE ENTRY ALERTS (no orders are placed)
--------------------------------------------------------------------
Install:
    pip install kotakneoapi python-dotenv

.env file next to this script:
    CONSUMER_KEY=your-consumer-key-token
    MOBILE_NUMBER=+919876543210
    UCC=YOUR_UCC

symbols.txt (same format as before):
    SYMBOLS = [("HAL-EQ", "nse_cm"), ("TCS-EQ", "nse_cm"), ...]

Start it manually at/just before 9:15 AM. Machine clock must be IST.

STRATEGY (5-minute candles, candles 1-3 = 9:15, 9:20, 9:25)

STEP 1 - Kotak VWAP rules (no FVG)
  Bearish: C1 close > VWAP | C2 body < upper wick AND C2 high > C1 high |
           C3 bearish, C3 close < VWAP, C3 volume > C2 volume
  Bullish: C1 close < VWAP | C2 body < lower wick AND C2 low  < C1 low  |
           C3 bullish, C3 close > VWAP, C3 volume > C2 volume

STEP 2 - filters, checked when candle 3 closes (~9:30)
  a) Skip rule      : bull -> skip if C3 high > C1 high ; bear -> skip if C3 low < C1 low
  b) VWAP distance  : bull -> (C3 high - VWAP)/VWAP must be < 0.35%
                      bear -> (VWAP - C3 low)/VWAP  must be < 0.35%
  c) Gap filter     : bull -> (C1 high - C3 high)/C1 high must be <= 0.30%
                      bear -> (C3 low - C1 low)/C1 low   must be <= 0.30%
  d) Open filter (BULLISH ONLY): C2 green -> C3 open > C2 open
                                 C2 red   -> C3 open > C2 close

STEP 3 - ENTRY (from 9:30 until 15:00, one alert per stock per day)
  Bullish: price crosses ABOVE first-candle high -> BUY alert
  Bearish: price crosses BELOW first-candle low  -> SELL alert

EXITS (for your information, printed inside the alert; NOT automated)
  Stop-loss 0.6% from entry, target 0.9% (full quantity), square off 15:15.

AUTO-EXIT: at ~9:31 the VWAP 3-candle list (Kotak rules, before the extra filters) is printed. If it is
EMPTY, the script prints a message, closes the websocket feed and exits (EXIT_IF_NO_VWAP_LIST). It waits until
every stock has finished candle 3, or 9:35 at the latest, before deciding. Optionally also exit when stocks
passed the VWAP rules but none survived the filters (EXIT_IF_NO_ARMED = True).

Everything printed to the console is also appended to alerts.log.
Diagnostics (why a stock was rejected, raw first tick) go to debug.log only.

NOTE: VWAP here is computed from live ticks (LTP weighted by traded-quantity
delta), the same method as your earlier script. The backtest used candle
typical price, so a few borderline stocks may differ live.
"""

import ast
import asyncio
import os
from datetime import datetime, time as dtime, timedelta

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
SYMBOLS_FILE = "./symbols.txt"
CANDLE_INTERVAL_MINUTES = 5
FIRST_CANDLE_START = dtime(9, 15)
ENTRY_CUTOFF = dtime(15, 0)          # no new entry alerts at/after this time
SQUARE_OFF_TIME = dtime(15, 15)      # shown in the alert text
SUMMARY_TIME = dtime(9, 31)          # one-time print of the VWAP 3-candle list + armed list
EXIT_IF_NO_VWAP_LIST = True          # if NO stock passes the Kotak VWAP 3-candle rules -> close the feed and exit
EXIT_DECISION_DEADLINE = dtime(9, 35)  # wait for slow-ticking stocks to finish candle 3, but decide by this time
EXIT_IF_NO_ARMED = False             # optional: also exit if stocks passed the VWAP rules but all were rejected by the filters

VWAP_DISTANCE_MAX = 0.0035           # 0.35%
GAP_MAX = 0.003                      # 0.30%
SL_PCT = 0.006                       # 0.6%
TARGET_PCT = 0.009                   # 0.9%

ALERT_LOG_FILE = "./alerts.log"
DEBUG_LOG_FILE = "./debug.log"
BEEP = True                          # terminal bell on entry alert


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def load_symbols(path):
    with open(path, "r") as f:
        source = f.read()
    for node in ast.parse(source, filename=path).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "SYMBOLS" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"Could not find a SYMBOLS = [...] assignment in {path}")


def clean_symbol(symbol: str) -> str:
    return symbol.replace("-EQ", "")


def log_debug(text: str):
    with open(DEBUG_LOG_FILE, "a") as f:
        f.write(f"[{datetime.now().isoformat()}] {text}\n")


def emit(text: str, color: str = ""):
    print(f"{color}{text}\033[0m" if color else text)
    with open(ALERT_LOG_FILE, "a") as f:
        f.write(f"[{datetime.now().isoformat()}] {text}\n")


# ─────────────────────────────────────────────
# Candle builder + tick VWAP (same logic as your earlier script)
# ─────────────────────────────────────────────
class CandleBuilder:
    def __init__(self, interval_minutes):
        self.interval_s = interval_minutes * 60
        self.current = None

    def update(self, ts, ltp, cum_volume):
        bucket = int(ts // self.interval_s) * self.interval_s
        closed = None
        if self.current is None or self.current["start"] != bucket:
            if self.current is not None:
                c = self.current
                closed = {
                    "start": c["start"], "open": c["open"], "high": c["high"],
                    "low": c["low"], "close": c["close"],
                    "volume": c["cum_end"] - c["cum_start"],
                }
            self.current = {
                "start": bucket, "open": ltp, "high": ltp, "low": ltp, "close": ltp,
                "cum_start": cum_volume, "cum_end": cum_volume,
            }
        else:
            c = self.current
            c["high"] = max(c["high"], ltp)
            c["low"] = min(c["low"], ltp)
            c["close"] = ltp
            c["cum_end"] = cum_volume
        return closed


class VWAPCalculator:
    def __init__(self):
        self.day = None
        self.cum_pv = 0.0
        self.cum_vol = 0.0
        self.last_seen_volume = 0.0
        self.vwap = None

    def update_tick(self, ts, ltp, cum_volume_today):
        day = datetime.fromtimestamp(ts).date()
        if self.day != day:
            self.day = day
            self.cum_pv = self.cum_vol = self.last_seen_volume = 0.0
        delta = max(cum_volume_today - self.last_seen_volume, 0)
        self.last_seen_volume = cum_volume_today
        if delta > 0:
            self.cum_pv += ltp * delta
            self.cum_vol += delta
        self.vwap = (self.cum_pv / self.cum_vol) if self.cum_vol > 0 else ltp
        return self.vwap


# ─────────────────────────────────────────────
# Locked model (one instance per symbol)
# ─────────────────────────────────────────────
def evaluate_setup(c1, c2, c3, vwap1, vwap3):
    """Return (direction, trigger_level, reason, step1_direction).
    step1_direction = 'bullish'/'bearish' if the Kotak VWAP 3-candle rules passed (before the extra filters),
    else None. direction = same, but only if the extra filters also passed."""
    def parts(c):
        body = abs(c["close"] - c["open"])
        upper = c["high"] - max(c["open"], c["close"])
        lower = min(c["open"], c["close"]) - c["low"]
        return body, upper, lower

    body2, upper2, lower2 = parts(c2)

    # ---- Step 1: Kotak VWAP rules ----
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
        return None, None, "C1 close equals VWAP", None
    if not ok:
        return None, None, f"{direction}: Kotak VWAP rules failed", None

    # ---- Step 2: filters ----
    if direction == "bullish":
        if c3["high"] > c1["high"]:
            return None, None, "bullish: skip rule (C3 high above C1 high)", "bullish"
        if not ((c3["high"] - vwap3) / vwap3 < VWAP_DISTANCE_MAX):
            return None, None, "bullish: VWAP-distance filter", "bullish"
        if (c1["high"] - c3["high"]) / c1["high"] > GAP_MAX:
            return None, None, "bullish: gap filter", "bullish"
        green = c2["close"] > c2["open"]
        open_ok = (c3["open"] > c2["open"]) if green else (c3["open"] > c2["close"])
        if not open_ok:
            return None, None, "bullish: candle2/3 open filter", "bullish"
        return "bullish", c1["high"], "passed", "bullish"

    if c3["low"] < c1["low"]:
        return None, None, "bearish: skip rule (C3 low below C1 low)", "bearish"
    if not ((vwap3 - c3["low"]) / vwap3 < VWAP_DISTANCE_MAX):
        return None, None, "bearish: VWAP-distance filter", "bearish"
    if (c3["low"] - c1["low"]) / c1["low"] > GAP_MAX:
        return None, None, "bearish: gap filter", "bearish"
    return "bearish", c1["low"], "passed", "bearish"


class LockedModel:
    def __init__(self, symbol):
        self.symbol = symbol
        self.day = None
        self._reset(None)

    def _reset(self, day):
        self.day = day
        self.candles = []        # up to 3 closed candles
        self.vwaps = []          # VWAP at each of those closes
        self.valid = True        # False if the first 3 candles are not 9:15/9:20/9:25
        self.evaluated = False
        self.step1 = None        # direction if the Kotak VWAP 3-candle rules passed
        self.direction = None
        self.level = None
        self.alerted = False

    def on_candle_close(self, candle, vwap_at_close):
        day = datetime.fromtimestamp(candle["start"]).date()
        if self.day != day:
            self._reset(day)
        if self.evaluated or not self.valid:
            return
        start_t = datetime.fromtimestamp(candle["start"]).time()
        if start_t < FIRST_CANDLE_START:
            return  # pre-open (09:00-09:14) candle: ignore it, same as your working 3-candle script
        expected = (datetime.combine(datetime.min, FIRST_CANDLE_START)
                    + timedelta(minutes=CANDLE_INTERVAL_MINUTES * len(self.candles))).time()
        if start_t != expected:
            self.valid = False
            log_debug(f"[{self.symbol}] candle #{len(self.candles) + 1} started {start_t}, "
                      f"expected {expected} - skipped for today")
            return
        self.candles.append(candle)
        self.vwaps.append(vwap_at_close)
        if len(self.candles) == 3:
            self.evaluated = True
            c1, c2, c3 = self.candles
            direction, level, reason, step1 = evaluate_setup(c1, c2, c3, self.vwaps[0], self.vwaps[2])
            self.step1 = step1
            log_debug(f"[{self.symbol}] setup check -> {reason}"
                      + (f" | {direction} trigger {level}" if direction else ""))
            if direction:
                self.direction, self.level = direction, level

    @property
    def armed(self):
        return self.direction is not None and not self.alerted

    def check_entry(self, ltp, now: datetime):
        """Called on every tick once candle 3 has closed. Returns an alert string or None."""
        if not self.armed or now.time() >= ENTRY_CUTOFF:
            return None
        if self.direction == "bullish" and ltp >= self.level:
            side, sign = "BUY", 1
        elif self.direction == "bearish" and ltp <= self.level:
            side, sign = "SELL", -1
        else:
            return None
        self.alerted = True
        sl = ltp * (1 - sign * SL_PCT)
        tgt = ltp * (1 + sign * TARGET_PCT)
        return (
            f"ENTRY ALERT | {side} | {clean_symbol(self.symbol)} | "
            f"trigger {self.level:.2f} | LTP {ltp:.2f} | "
            f"SL {sl:.2f} (-{SL_PCT*100:.1f}%) | Target {tgt:.2f} (+{TARGET_PCT*100:.1f}%) | "
            f"square off {SQUARE_OFF_TIME:%H:%M} | {now:%H:%M:%S}",
            sign,
        )


def summarise(models):
    """Returns (vwap_list_bull, vwap_list_bear, armed_bull, armed_bear) as lists of clean symbol names."""
    vb = [clean_symbol(s) for s, m in models.items() if m.step1 == "bullish"]
    vs = [clean_symbol(s) for s, m in models.items() if m.step1 == "bearish"]
    ab = [clean_symbol(s) for s, m in models.items() if m.direction == "bullish"]
    as_ = [clean_symbol(s) for s, m in models.items() if m.direction == "bearish"]
    return vb, vs, ab, as_


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
async def main():
    from dotenv import load_dotenv
    from neo_api_client import NeoAPI
    from neo_api_client.websocket.feed import WsToken, SFeedScrip

    load_dotenv()

    def require_env(name):
        value = os.getenv(name, "").strip()
        if not value:
            raise SystemExit(f"Missing {name} in .env file")
        return value

    consumer_key = require_env("CONSUMER_KEY")
    mobile = require_env("MOBILE_NUMBER")
    ucc = require_env("UCC")

    symbols = load_symbols(SYMBOLS_FILE)
    client = NeoAPI(consumer_key=consumer_key, environment="prod")

    totp = input("Enter current 6-digit TOTP: ").strip()
    client.totp_login(mobile_number=mobile, ucc=ucc, totp=totp)
    print("TOTP accepted.")
    mpin = input("Enter your 6-digit MPIN: ").strip()
    client.totp_validate(mpin=mpin)
    print("Logged in.")

    ws_tokens, symbol_by_token = [], {}
    for symbol, seg in symbols:
        result = client.search_scrip(exchange_segment=seg, symbol=symbol.replace("-EQ", ""))
        rows = result if isinstance(result, list) else result.get("data", []) if isinstance(result, dict) else []
        match = next((r for r in rows if r.get("pTrdSymbol") == symbol), rows[0] if rows else None)
        if not match:
            log_debug(f"Could not resolve token for {symbol} - skipping.")
            continue
        token = str(match.get("pSymbol") or match.get("instrument_token"))
        symbol_by_token[token] = symbol
        ws_tokens.append(WsToken(seg, token))

    names = list(symbol_by_token.values())
    builders = {s: CandleBuilder(CANDLE_INTERVAL_MINUTES) for s in names}
    vwaps = {s: VWAPCalculator() for s in names}
    models = {s: LockedModel(s) for s in names}
    last_vwap = {s: None for s in names}
    first_tick_seen = set()
    summary_done = False
    exit_checked = False

    print(f"Watching {len(names)} symbols. Entry alerts only - no orders are placed.")

    async with client.create_websocket() as ws:
        await ws.subscribe_scrips(ws_tokens)

        async for message in ws:
            if not isinstance(message, SFeedScrip):
                continue
            symbol = message.trading_symbol or symbol_by_token.get(str(message.instrument_token))
            if symbol not in models:
                continue

            if symbol not in first_tick_seen:
                first_tick_seen.add(symbol)
                try:
                    raw = message.model_dump()
                except AttributeError:
                    raw = str(message)
                log_debug(f"[{symbol}] RAW first tick: {raw}")

            ltp = float(message.last_traded_price)
            cum_vol = float(message.volume_traded_today or 0)
            now = datetime.now()
            ts = now.timestamp()

            # VWAP snapshot BEFORE this tick = VWAP as of the previous candle's close
            vwap_snapshot = last_vwap[symbol]
            closed = builders[symbol].update(ts, ltp, cum_vol)
            new_vwap = vwaps[symbol].update_tick(ts, ltp, cum_vol)
            last_vwap[symbol] = new_vwap

            model = models[symbol]
            if closed:
                model.on_candle_close(closed, vwap_snapshot if vwap_snapshot is not None else new_vwap)

            # Entry check on every tick (includes the very tick that closed candle 3)
            if model.evaluated:
                result = model.check_entry(ltp, now)
                if result:
                    msg, sign = result
                    emit(msg, "\033[92m" if sign == 1 else "\033[91m")
                    if BEEP:
                        print("\a", end="")

            # One-time print at SUMMARY_TIME: VWAP 3-candle list + armed list
            if not summary_done and now.time() >= SUMMARY_TIME:
                summary_done = True
                vb, vs, ab, as_ = summarise(models)
                emit("VWAP 3-CANDLE LIST\nBullish\n" + " , ".join(vb) + "\n\nBearish\n" + " , ".join(vs), "\033[93m")
                emit("ARMED (waiting for breakout)\nBullish\n" + " , ".join(ab)
                     + "\n\nBearish\n" + " , ".join(as_), "\033[93m")

            # Shutdown decision: only once every stock has finished candle 3 (or at the deadline,
            # so a slow-ticking stock cannot block the decision for ever).
            if summary_done and not exit_checked:
                pending = sum(1 for m in models.values() if m.valid and not m.evaluated)
                if pending == 0 or now.time() >= EXIT_DECISION_DEADLINE:
                    exit_checked = True
                    vb, vs, ab, as_ = summarise(models)
                    if EXIT_IF_NO_VWAP_LIST and not (vb or vs):
                        emit("No stock passed the VWAP 3-candle rules today - nothing to do. Closing the feed and exiting.", "\033[96m")
                        break
                    if EXIT_IF_NO_ARMED and not (ab or as_):
                        emit("Stocks passed the VWAP rules but none survived the filters - nothing to watch. Closing the feed and exiting.", "\033[96m")
                        break

    print("Feed closed. Script finished.")


if __name__ == "__main__":
    asyncio.run(main())

#    python kotak_locked_live.py