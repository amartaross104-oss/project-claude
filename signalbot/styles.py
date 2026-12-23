"""Rule-based trading styles (textbook parameters, fixed before any result was seen; do not tune them on the study data).

Every function returns an int8 array: +1 long, -1 short, 0 nothing. The value at bar t uses only data up to the close of t;
the trade is entered at the open of t+1. Status of each style: see docs/trading-knowledge.md section 5.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import rsi

BB_N, BB_K, RSI_N, RSI_LO, RSI_HI = 20, 2.0, 14, 30.0, 70.0
ASIA_END, LONDON_END = 7, 12                             # UTC hours: range 00:00-07:00, breakout allowed 07:00-12:00
MOM_N, EMA_FAST, EMA_SLOW = 20, 50, 200


def _events(long, short) -> np.ndarray:
    """First bar of each condition only (a condition that stays true is one signal, not many)."""
    lo, sh = np.asarray(long, bool), np.asarray(short, bool)
    first = lambda x: x & ~np.r_[False, x[:-1]]
    return first(lo).astype(np.int8) - first(sh).astype(np.int8)


def mean_reversion(df: pd.DataFrame) -> np.ndarray:
    """Fade a close outside the Bollinger band (20, 2) when RSI(14) is also extreme (<30 / >70)."""
    c = df["close"]
    mid, sd, r = c.rolling(BB_N).mean(), c.rolling(BB_N).std(), rsi(c, RSI_N)
    return _events((c < mid - BB_K * sd) & (r < RSI_LO), (c > mid + BB_K * sd) & (r > RSI_HI))


def asia_breakout(df: pd.DataFrame) -> np.ndarray:
    """First close beyond the 00:00-07:00 UTC range between 07:00 and 12:00 UTC; at most one signal per day. Intraday bars only."""
    day, hour = df.index.normalize(), df.index.hour
    asia = hour < ASIA_END
    # Bars of the window come after all Asian bars of the same day, so the per-day max/min is already known there.
    hi = df["high"].where(asia).groupby(day).transform("max").to_numpy()
    lo = df["low"].where(asia).groupby(day).transform("min").to_numpy()
    c = df["close"].to_numpy()
    window = (hour >= ASIA_END) & (hour < LONDON_END)
    raw = pd.Series(np.where(window & (c > hi), 1, np.where(window & (c < lo), -1, 0)), index=df.index)
    earlier = (raw != 0).groupby(day).cumsum() - (raw != 0)
    return raw.where(earlier == 0, 0).to_numpy(np.int8)


def momentum(df: pd.DataFrame) -> np.ndarray:
    """Close beyond the previous 20-bar high/low in the direction of the trend (EMA50 vs EMA200)."""
    c = df["close"]
    fast, slow = c.ewm(span=EMA_FAST, adjust=False).mean(), c.ewm(span=EMA_SLOW, adjust=False).mean()
    ready = np.arange(len(df)) >= EMA_SLOW
    return _events((c > df["high"].rolling(MOM_N).max().shift(1)) & (fast > slow) & ready,
                   (c < df["low"].rolling(MOM_N).min().shift(1)) & (fast < slow) & ready)


STYLES = {"mean_reversion": mean_reversion, "asia_breakout": asia_breakout, "momentum": momentum}
INTRADAY_ONLY = {"asia_breakout"}                        # needs several bars inside the Asian session (15m / 1h)
