"""
Variation on the locked version (sector_fvg_locked_v3.py, not modified):
  BUY : at least MIN_OPPOSITE_CANDLES red 5-min candles between 09:15 and 09:45, else skip the stock
  SELL: at least MIN_OPPOSITE_CANDLES green 5-min candles in the same window
Known by 09:45, so no future information is used.

Keep next to sector_fvg_locked_v3.py and run:  python candle_test.py
"""
import numpy as np

import sector_fvg_locked_v3 as m

MIN_OPPOSITE_CANDLES = 1      # <-- change and re-run

_pick = m.pick_stocks


def opposite_candles(d, side):
    window = d.hm < m.CHECK_HM                       # candles that closed by 09:45
    against = (d.C < d.O) if side == 1 else (d.C > d.O)
    return int(np.sum(window & against))


def pick_with_candle_rule(sym, date, side):
    return [s for s in _pick(sym, date, side)
            if opposite_candles(s["day"], side) >= MIN_OPPOSITE_CANDLES]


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
    groups = [("ALL TRADES", lambda t: True), ("BUY ONLY", lambda t: t["side"] == "BUY"),
              ("SELL ONLY", lambda t: t["side"] == "SELL")]
    groups += [(y, lambda t, y=y: t["date"].startswith(y)) for y in years]
    out = []
    for title, keep in groups:
        columns = [stats([t for t in trades if keep(t)]) for trades in results.values()]
        out.append(f"\n===== {title} =====")
        out.append(f"{'':<16}" + "".join(f"{k:>16}" for k in results))
        out += [f"{n:<16}" + "".join(f"{c[r]:>16}" for c in columns) for r, n in enumerate(names)]
    return "\n".join(out)


def main():
    index_days = m.load_index_days()
    signals = []
    for date in sorted({x for days in index_days.values() for x in days}):
        sig = m.index_signal(date, index_days)
        if sig:
            signals.append((date, sig))

    versions = {"Locked v3": (_pick, "candle_test_locked.log"),
                f"Opposite >= {MIN_OPPOSITE_CANDLES}": (pick_with_candle_rule, "candle_test_new.log")}
    results = {}
    for name, (picker, log_file) in versions.items():
        m.pick_stocks = picker
        with open(log_file, "w", encoding="utf-8") as log:
            results[name] = m.backtest(signals, log)

    for name, trades in results.items():
        m.show(name.upper(), trades)
    header = f"SL {m.SL_PCT}%  TP {m.TP_PCT}%  MIN_OPPOSITE_CANDLES {MIN_OPPOSITE_CANDLES}"
    text = tables(results)
    print(f"\n{header}\n{text}")
    for _, log_file in versions.values():
        with open(log_file, "a", encoding="utf-8") as log:
            log.write(f"\n{header}\n{text}\n")


if __name__ == "__main__":
    main()