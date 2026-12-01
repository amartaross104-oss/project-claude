"""Causal market context at a signal bar: the raw material for the 'why' explanations and for learning.

Everything at bar t uses only data up to the close of bar t (same rule as the features).
`context_frame` is vectorised (one row per bar) so history and live use the exact same numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import atr as atr_fn, rsi
from .patterns import candlestick_patterns
from .sop import htf_direction


def context_frame(df: pd.DataFrame, interval: str = "1h") -> pd.DataFrame:
    c, h, l = df["close"], df["high"], df["low"]
    a = atr_fn(df)
    f = pd.DataFrame(index=df.index)
    f["atr"] = a
    pct = a / c
    q = pct.rolling(200)
    f["low_vol"] = (pct <= q.quantile(0.25)).fillna(False)
    f["high_vol"] = (pct >= q.quantile(0.75)).fillna(False)
    bw = 4 * c.rolling(20).std() / c.rolling(20).mean()
    f["squeeze"] = (bw <= bw.rolling(200).quantile(0.25)).fillna(False)
    f["rsi"] = rsi(c)
    f["room_up"] = (h.shift(1).rolling(20).max() - c) / a       # ATRs to the 20-bar high (resistance above)
    f["room_dn"] = (c - l.shift(1).rolling(20).min()) / a       # ATRs to the 20-bar low (support below)
    f["stretch"] = (c - c.ewm(span=20, adjust=False).mean()) / a
    f["mom3"] = (c - c.shift(3)) / a
    f["mom12"] = (c - c.shift(12)) / a
    f["hour"], f["dow"] = df.index.hour, df.index.day_of_week
    cd = np.sign(sum(v.astype(int) for v in candlestick_patterns(df).values()))
    f["candle"] = cd
    for name, htf in (("trend_4h", "4h"), ("trend_1d", "1d")):
        d = htf_direction(df, interval, 20, htf=htf)
        f[name] = d if d is not None else 0
    return f


def session_of(hour: int) -> str:
    return "asia" if hour < 7 else "london" if hour < 13 else "ny" if hour < 21 else "late"


def context_for(frame: pd.DataFrame, i: int, side: int, margin: float | None = None) -> dict:
    """Direction-aware context for a trade in direction `side` signalled at bar i."""
    r = frame.iloc[i]
    room = r["room_up"] if side == 1 else r["room_dn"]
    ctx = dict(
        side=int(side), atr=float(r["atr"]), rsi=float(r["rsi"]),
        trend_4h=int(r["trend_4h"]) * side, trend_1d=int(r["trend_1d"]) * side,   # +1 with us, -1 against us, 0 unknown
        room_atr=float(room), stretch_atr=float(r["stretch"]) * side, mom3=float(r["mom3"]) * side,
        mom12=float(r["mom12"]) * side, candle=int(r["candle"]) * side,
        squeeze=bool(r["squeeze"]), low_vol=bool(r["low_vol"]), high_vol=bool(r["high_vol"]),
        hour=int(r["hour"]), dow=int(r["dow"]), session=session_of(int(r["hour"])), margin=margin,
    )
    return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in ctx.items()}
