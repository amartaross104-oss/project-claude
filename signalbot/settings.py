"""Small user settings stored in data/settings.json (never secrets).

gold_offset: broker price minus futures price (GC=F). Gold signals are computed on futures prices; adding the offset makes
the DISPLAYED levels match the user's broker. Only the message text changes: ledger, backtests and the account stay in
futures prices. Environment variable SIGNALBOT_GOLD_OFFSET overrides the file.
"""
from __future__ import annotations

import json
import os

from .data import DATA_DIR

SETTINGS_FILE = DATA_DIR / "settings.json"


def _load() -> dict:
    try:
        return json.loads(SETTINGS_FILE.read_text())
    except (OSError, ValueError):
        return {}


def gold_offset() -> float:
    env = os.environ.get("SIGNALBOT_GOLD_OFFSET")
    try:
        return float(env) if env not in (None, "") else float(_load().get("gold_offset", 0.0))
    except (TypeError, ValueError):
        return 0.0


def set_gold_offset(value: float) -> None:
    cfg = _load()
    cfg["gold_offset"] = float(value)
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(cfg, indent=1))


def shown(symbol: str, price: float) -> float:
    """Price as displayed to the user (gold gets the broker offset)."""
    return price + gold_offset() if symbol == "XAUUSD" else price


def set_value(key: str, value) -> None:
    cfg = _load()
    cfg[key] = value
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(cfg, indent=1))


def load_account():
    """The simulated account with the user's saved settings (lot size, broker leverage, cent account, start balance)."""
    from .account import Account

    c = _load()
    kw = {}
    for src, dst in (("lot", "lot"), ("broker_leverage", "broker_leverage"), ("start", "start")):
        if c.get(src) is not None:
            kw[dst] = float(c[src])
    if c.get("cent") is not None:
        kw["cent"] = bool(c["cent"])
    return Account(**kw)
