"""Study of the rule-based styles in signalbot/styles.py. Run: python scripts/style_study.py [out.csv | --follow-up]

Nothing is fitted: parameters are fixed in styles.py; TP = SL = 1.5 ATR, default horizons and costs from config.py, one trade at a
time, entry at next open. p-values are one-sided (mean R after costs > 0) and corrected for all tests (BH). Gold 15m history is
PAXG while the gold market is open (GC=F has only 60 days of 15m bars; those are a separate, small confirmation row).
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signalbot.backtest import run_backtest, trade_r  # noqa: E402
from signalbot.config import Config, default_cost_bps  # noqa: E402
from signalbot.data import BINANCE_URL, HEADERS, INTERVAL_MS, drop_unclosed, fetch_yahoo  # noqa: E402
from signalbot.features import atr  # noqa: E402
from signalbot.health import t_stat  # noqa: E402
from signalbot.labels import barrier_outcomes  # noqa: E402
from signalbot.learn import bh_adjust  # noqa: E402
from signalbot.markets import gold_open  # noqa: E402
from signalbot.styles import INTRADAY_ONLY, STYLES  # noqa: E402

SETS = [("XAUUSD", i, src) for i, src in (("15m", "PAXGUSDT"), ("1h", "GC=F"), ("4h", "GC=F"))] + \
       [(s, i, s) for s in ("BTCUSDT", "ETHUSDT") for i in ("15m", "1h", "4h")]
CONFIRM = [("XAUUSD", "15m", "GC=F")]


def fetch_binance_range(symbol, interval, start, end, workers=6) -> pd.DataFrame:
    """Same data as data.fetch_binance, downloaded in parallel chunks of 1000 bars."""
    step = 1000 * INTERVAL_MS[interval]
    lo, hi = (int(pd.Timestamp(x).timestamp() * 1000) for x in (start, end))

    def chunk(t):
        for attempt in range(3):
            try:
                r = requests.get(BINANCE_URL, headers=HEADERS, timeout=30, params=dict(
                    symbol=symbol, interval=interval, startTime=t, endTime=min(t + step, hi) - 1, limit=1000))
                r.raise_for_status()
                return r.json()
            except requests.RequestException:
                if attempt == 2:
                    raise

    with ThreadPoolExecutor(workers) as ex:
        rows = [x[:6] for part in ex.map(chunk, range(lo, hi, step)) for x in part]
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    return df.set_index("time").astype(float)


def get(src, interval) -> pd.DataFrame:
    now = pd.Timestamp.now(tz="UTC")
    df = fetch_yahoo("XAUUSD", interval) if src == "GC=F" else \
        fetch_binance_range(src, interval, now - pd.Timedelta(days=3 * 365), now)
    return drop_unclosed(df[~df.index.duplicated()].sort_index(), interval)


def one(df, sig, symbol, interval):
    cost = default_cost_bps(symbol)
    a = atr(df)
    cfg = Config(symbol=symbol, interval=interval, cost_bps=cost)
    b = barrier_outcomes(df, a, cfg.tp_mult, cfg.horizon)
    tr = run_backtest(df, b, a, None, cfg, sides=sig).trades
    if len(tr) < 30:
        return dict(n=len(tr))
    fee = cost / 1e4 / tr["stop_frac"]
    r, gross = tr["r"], tr["r"] + fee
    days = (df.index[-1] - df.index[0]).days
    half = tr["time"] < df.index[0] + (df.index[-1] - df.index[0]) / 2
    t = t_stat(r)
    return dict(n=len(r), per_week=7 * len(r) / days, win=(r > 0).mean(), gross=gross.mean(), t_gross=t_stat(gross), fee=fee.mean(),
                net=r.mean(), t=t, half1=r[half].mean(), half2=r[~half].mean(),
                last_year=r[tr["time"] > df.index[-1] - pd.Timedelta(days=365)].mean(), p=0.5 * erfc(t / sqrt(2)))


def run(sets):
    rows = []
    for symbol, interval, src in sets:
        df = get(src, interval)
        for name, fn in STYLES.items():
            if interval == "4h" and name in INTRADAY_ONLY:
                continue
            sig = fn(df)
            if symbol == "XAUUSD":
                sig = np.where([gold_open(x) for x in df.index], sig, 0)
            rows.append(dict(symbol=symbol, tf=interval, src=src, style=name, **one(df, sig, symbol, interval)))
        print(f"{symbol} {interval} {src}: {len(df)} bars {df.index[0]:%Y-%m-%d} - {df.index[-1]:%Y-%m-%d}", flush=True)
    return pd.DataFrame(rows)


def follow_up():
    """The one style that passed (gold momentum): untouched earlier period, long/short split, and drift.
    drift = mean R of entering at EVERY bar on the same side; a style that only rides a gold bull market does not beat it."""
    periods = [("PAXG, untouched", "PAXGUSDT", "2020-09-01", "2024-08-01"), ("PAXG, study period", "PAXGUSDT", "2024-08-01", None),
               ("GC=F, study period", "GC=F", None, None)]
    rows = []
    for interval in ("4h", "1h"):
        for label, src, start, end in periods:
            if src == "GC=F":
                df = get(src, interval)
            else:
                end = end or pd.Timestamp.now(tz="UTC")
                df = drop_unclosed(fetch_binance_range(src, interval, pd.Timestamp(start, tz="UTC"),
                                                       pd.Timestamp(end) if pd.Timestamp(end).tzinfo else pd.Timestamp(end, tz="UTC")), interval)
            is_open = np.array([gold_open(x) for x in df.index])
            sig = np.where(is_open, STYLES["momentum"](df), 0)
            a, cost = atr(df), default_cost_bps("XAUUSD") / 1e4
            cfg = Config(symbol="XAUUSD", interval=interval, cost_bps=default_cost_bps("XAUUSD"))
            b = barrier_outcomes(df, a, cfg.tp_mult, cfg.horizon)
            tr = run_backtest(df, b, a, None, cfg, sides=sig).trades
            stop = cfg.tp_mult * a.to_numpy() / b.entry
            bars = np.flatnonzero(b.valid & is_open)
            drift = {sd: np.mean([trade_r(sd, b, t, stop[t], cost) for t in bars]) for sd in (1, -1)}
            excess = tr["r"] - tr["side"].map(drift)
            row = dict(tf=interval, data=label, price=f"{df['close'].iloc[-1] / df['close'].iloc[0] - 1:+.0%}", n=len(tr),
                       net=tr["r"].mean(), t=t_stat(tr["r"]), net_3x_cost=(tr["r"] - 2 * cost / tr["stop_frac"]).mean(),
                       excess=excess.mean(), t_excess=t_stat(excess))
            for sd, nm in ((1, "long"), (-1, "short")):
                r = tr.loc[tr["side"] == sd, "r"]
                row |= {f"n_{nm}": len(r), nm: r.mean(), f"drift_{nm}": drift[sd]}
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["--follow-up"]:
        pd.set_option("display.width", 240, "display.max_columns", 30)
        print(follow_up().round(3).to_string(index=False))
        sys.exit()
    pd.set_option("display.width", 220, "display.max_columns", 30)
    main = run(SETS)
    ok = main["p"].notna()
    main.loc[ok, "q"] = bh_adjust(main.loc[ok, "p"].to_numpy())
    print(main.round(3).to_string(index=False))
    print(f"\ntests: {ok.sum()}; net > 0: {(main['net'] > 0).sum()}; q <= 0.10: {(main['q'] <= 0.10).sum()}")
    print("\nConfirmation on real gold 15m (about 60 days, small sample):")
    print(run(CONFIRM).round(3).to_string(index=False))
    if len(sys.argv) > 1:
        main.to_csv(sys.argv[1], index=False)
