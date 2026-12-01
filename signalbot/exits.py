"""Alternative exit placements ('shadow profiles') evaluated on the SAME entries.

Each real signal is also simulated with several (TP, SL, break-even) profiles once its horizon has passed, so the bot can
learn from live paper data which exit works best (learn --exits), instead of trusting one anecdote or one historical study.
P&L is in ATR units of price (comparable across profiles with different stop distances); fees are charged in price.
Rules: entry at the next bar's open, SL first when both are touched, a gap through the SL fills at the open, a fixed horizon.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BASE = "base"
# name -> (tp ATR multiple, sl ATR multiple, break-even trigger in ATR or None)
PROFILES = {
    "base": (1.5, 1.5, None),
    "tp2_sl1.5": (2.0, 1.5, None),
    "tp3_sl1.5": (3.0, 1.5, None),
    "tp3_sl1": (3.0, 1.0, None),
    "tp1_sl1.5": (1.0, 1.5, None),
    "tp1.5_sl2.5": (1.5, 2.5, None),
    "base_be0.75": (1.5, 1.5, 0.75),
}


def simulate(o, h, l, c, t, side, atr, tp_m, sl_m, horizon, be, cost_frac) -> float:
    """P&L in ATR units of one trade signalled at bar t (entry at o[t+1]). Needs bars up to t+horizon."""
    entry = o[t + 1]
    tp, sl = entry + side * tp_m * atr, entry - side * sl_m * atr
    moved = False
    last = min(t + horizon, len(o) - 1)
    fee = cost_frac * entry / atr
    for j in range(t + 1, last + 1):
        hit_sl = (l[j] <= sl) if side == 1 else (h[j] >= sl)
        hit_tp = (h[j] >= tp) if side == 1 else (l[j] <= tp)
        if hit_sl:
            gap = j > t + 1 and ((o[j] < sl) if side == 1 else (o[j] > sl))
            return side * ((o[j] if gap else sl) - entry) / atr - fee
        if hit_tp:
            return side * (tp - entry) / atr - fee
        if be is not None and not moved:
            fav = (h[j] - entry) if side == 1 else (entry - l[j])
            if fav >= be * atr:                       # protect the trade from the NEXT bar on
                sl, moved = entry, True
    return side * (c[last] - entry) / atr - fee


def shadow_pnls(df: pd.DataFrame, signal_time, side: int, atr: float, horizon: int, cost_frac: float,
                profiles: dict = PROFILES) -> dict | None:
    """P&L (ATR units) of every profile for one signal, or None while the horizon has not fully passed yet."""
    signal_time = pd.Timestamp(signal_time)
    if signal_time not in df.index or not np.isfinite(atr) or atr <= 0:
        return None
    t = df.index.get_loc(signal_time)
    if t + horizon > len(df) - 1:
        return None
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    return {name: float(simulate(o, h, l, c, t, side, atr, tp, sl, horizon, be, cost_frac))
            for name, (tp, sl, be) in profiles.items()}
