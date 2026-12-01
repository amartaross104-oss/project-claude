"""Which instrument to trade now: gold while its market is open, crypto while it is closed (weekend).

Gold (COMEX) trades from Sunday ~22:00 UTC to Friday ~21:00 UTC. In Malaysia time that is Monday 06:00 to Saturday 05:00,
so 'weekend crypto' is exactly the window in which gold cannot be traded. The weekend crypto pair is picked by a transparent
rule (movement per fee, with a liquidity floor) once per weekend and then kept for stability.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATA_DIR, fetch_binance

GOLD = "XAUUSD"
CRYPTO_CANDIDATES = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT",
                     "LINKUSDT", "TRXUSDT", "DOTUSDT", "LTCUSDT"]
WEEKEND_FILE = DATA_DIR / "weekend_pairs.json"


def gold_open(ts) -> bool:
    ts = pd.Timestamp(ts)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    wd, hr = ts.day_of_week, ts.hour
    if wd == 5:
        return False
    if wd == 6:
        return hr >= 22
    if wd == 4:
        return hr < 21
    return True


def weekend_key(ts) -> str:
    """Identifier of the weekend window a crypto-time timestamp belongs to (the Saturday date of that weekend)."""
    ts = pd.Timestamp(ts)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    if ts.day_of_week == 6:                       # Sunday belongs to the weekend that started the day before
        ts = ts - pd.Timedelta(days=1)
    elif ts.day_of_week < 5:                      # Monday..Friday after the gold close (Fri 21:00+) -> upcoming Saturday
        ts = ts + pd.Timedelta(days=5 - ts.day_of_week)
    return ts.strftime("%Y-%m-%d")


def rank_crypto(candidates=CRYPTO_CANDIDATES, days: int = 60, cost_bps: float = 20.0, min_quote_volume: float = 5e7,
                loader=None) -> pd.DataFrame:
    """Movement per fee: cost in R = cost / (1.5 ATR%). Lower is better. Weekend bars only (weekends move less)."""
    loader = loader or (lambda s: fetch_binance(s, "1h", years=days / 365.0))
    rows = []
    for s in candidates:
        try:
            df = loader(s)
        except Exception:
            continue
        a = (df["high"] - df["low"]).rolling(14).mean() / df["close"]            # simple ATR%
        we = a[df.index.day_of_week >= 5].dropna()
        if len(we) < 48:
            continue
        atr_pct = float(we.median())
        qv24 = float((df["volume"] * df["close"]).iloc[-24:].sum())
        rows.append(dict(symbol=s, atr_pct=atr_pct * 100, cost_r=cost_bps / 1e4 / (1.5 * atr_pct), quote_vol_24h=qv24))
    out = pd.DataFrame(rows, columns=["symbol", "atr_pct", "cost_r", "quote_vol_24h"])
    out["liquid"] = out["quote_vol_24h"] >= min_quote_volume
    return out.sort_values(["liquid", "cost_r"], ascending=[False, True]).reset_index(drop=True)


def pick_weekend_crypto(now, k: int = 2, path=WEEKEND_FILE, ranker=rank_crypto) -> list[str]:
    """The k pairs for this weekend; decided once per weekend and then kept."""
    key = weekend_key(now)
    path = Path(path)
    try:
        saved = json.loads(path.read_text())
    except (OSError, ValueError):
        saved = {}
    if saved.get("week") == key and saved.get("pairs"):
        return saved["pairs"][:k]
    table = ranker()
    pairs = [s for s, ok in zip(table["symbol"], table["liquid"]) if ok][:k] or ["BTCUSDT"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"week": key, "pairs": pairs, "table": table.round(4).to_dict("records")}))
    return pairs


def plan(now, k: int = 2, **kw) -> dict:
    """{'market': 'gold'|'crypto', 'symbols': [...]} for the given moment."""
    if gold_open(now):
        return {"market": "gold", "symbols": [GOLD]}
    return {"market": "crypto", "symbols": pick_weekend_crypto(now, k, **kw)}
