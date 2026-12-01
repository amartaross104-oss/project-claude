"""Do different TP / SL placements (and break-even rules) improve the same entries? (python scripts/exit_study.py SYMBOL ...)

Entries are the walk-forward ML signals (fixed). Only the EXIT rule changes. Every signal is simulated independently with
each profile (entry at the next open, SL first when both are touched, gap fills at the open, fixed horizon), and results are
measured in ATR units of price so that profiles with different stop distances are comparable. Fees are charged in price.
Reported: mean P&L per signal, win rate, t-stat vs 0, and the PAIRED difference vs the baseline (1.5 / 1.5 ATR), also on the
last 40% of the history (holdout). With ~20 profiles tested, expect a couple of 'significant' ones by luck: Bonferroni threshold shown.
"""
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from signalbot.backtest import pick_side  # noqa: E402
from signalbot.config import Config, default_cost_bps  # noqa: E402
from signalbot.model import walk_forward  # noqa: E402
from signalbot.pipeline import build  # noqa: E402

TPS, SLS = (0.75, 1.0, 1.5, 2.0, 3.0), (1.0, 1.5, 2.0, 3.0)
BASE = (1.5, 1.5, None)


def simulate(o, h, l, c, t, side, atr, tp_m, sl_m, horizon, be, cost_frac):
    entry = o[t + 1]
    tp, sl = entry + side * tp_m * atr, entry - side * sl_m * atr
    moved = False
    last = min(t + horizon, len(o) - 1)
    for j in range(t + 1, last + 1):
        hit_sl = (l[j] <= sl) if side == 1 else (h[j] >= sl)
        hit_tp = (h[j] >= tp) if side == 1 else (l[j] <= tp)
        if hit_sl:
            gap = j > t + 1 and ((o[j] < sl) if side == 1 else (o[j] > sl))
            px = o[j] if gap else sl
            return side * (px - entry) / atr - cost_frac * entry / atr
        if hit_tp:
            return side * (tp - entry) / atr - cost_frac * entry / atr
        if be is not None and not moved:
            fav = (h[j] - entry) if side == 1 else (entry - l[j])
            if fav >= be * atr:                      # break-even: protect the trade from the NEXT bar on
                sl, moved = entry, True
    return side * (c[last] - entry) / atr - cost_frac * entry / atr


def study(symbol, interval="1h"):
    cfg = Config(symbol=symbol, interval=interval)
    ds = build(cfg)
    p = walk_forward(ds.X, ds.y, ds.barriers.valid, cfg)
    o, h, l, c = (ds.df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    a = ds.atr.to_numpy(float)
    ts = [t for t in range(len(o) - cfg.horizon - 2) if not np.isnan(p[t, 0]) and np.isfinite(a[t]) and pick_side(p[t], cfg) != 0]
    sides = {t: pick_side(p[t], cfg) for t in ts}
    cost = cfg.cost_bps / 1e4
    profiles = [(tp, sl, None) for tp in TPS for sl in SLS] + [(1.5, 1.5, be) for be in (0.5, 0.75, 1.0)] + [(2.0, 1.5, 0.75)]
    res = {pr: np.array([simulate(o, h, l, c, t, sides[t], a[t], pr[0], pr[1], cfg.horizon, pr[2], cost) for t in ts]) for pr in profiles}
    return cfg, ts, res


def report(symbol):
    cfg, ts, res = study(symbol)
    n = len(ts)
    cut = int(n * 0.6)
    base = res[BASE]
    thr = NormalDist().inv_cdf(1 - 0.05 / (2 * (len(res) - 1)))
    print(f"\n=== {symbol} 1h | {n} signals | cost {cfg.cost_bps:g} bps | Bonferroni |t| >= {thr:.2f} for the paired difference ===")
    print(f"{'TP/SL (ATR) [BE]':18s} {'win':>5s} {'P&L/sig':>9s} {'t(vs 0)':>8s} {'d vs base':>10s} {'t(d)':>6s} {'d holdout':>10s} {'t(d)hold':>9s}")
    rows = []
    for pr, x in res.items():
        d = x - base
        se = lambda v: v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 and v.std() > 0 else np.nan
        rows.append((pr, (x > 0).mean(), x.mean(), x.mean() / se(x), d.mean(), d.mean() / se(d) if pr != BASE else 0.0,
                     d[cut:].mean(), d[cut:].mean() / se(d[cut:]) if pr != BASE else 0.0))
    for pr, win, m, t0, dm, td, dh, tdh in sorted(rows, key=lambda r: -r[2]):
        tag = f"{pr[0]:.2f}/{pr[1]:.2f}" + (f" BE{pr[2]}" if pr[2] else "")
        mark = "  <== baseline" if pr == BASE else ""
        print(f"{tag:18s} {win:5.0%} {m:+9.3f} {t0:+8.1f} {dm:+10.3f} {td:+6.1f} {dh:+10.3f} {tdh:+9.1f}{mark}")


if __name__ == "__main__":
    for sym in sys.argv[1:] or ["XAUUSD"]:
        report(sym)
