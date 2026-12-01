"""Autopilot: gold while its market is open, a chosen crypto pair on weekends; every signal is tracked with its 'why'."""
from __future__ import annotations

import pandas as pd

from . import data as data_mod
from . import ledger as ledger_mod
from . import markets
from .config import Config, default_cost_bps
from .signals import _ledger_update, check_once

AUTO_LABEL = "EKSPLORASI: strategi belum terbukti. Paper sahaja."


def open_trade_targets(path) -> set[tuple[str, str]]:
    led = ledger_mod.load(path)
    o = led[(led["status"] == "open") & (led["mode"] == "auto")]
    return set(zip(o["symbol"], o["interval"]))


def run_auto(now, send, log=print, persist: bool = True, k: int = 2, interval: str = "1h", max_per_day: int = 6,
             ledger_path=None, state_path=None, plan_fn=markets.plan, gold_interval: str | None = None,
             stack: int = 1) -> dict:
    lp = ledger_path or ledger_mod.LEDGER_FILE
    p = plan_fn(now, k)
    log(f"[auto] {pd.Timestamp(now):%Y-%m-%d %H:%M} UTC -> {p['market']}: {', '.join(p['symbols'])}")
    itv = gold_interval if (p["market"] == "gold" and gold_interval) else interval
    cfgs = [Config(symbol=s, interval=itv, horizon=16 if itv == "15m" else None) for s in p["symbols"]]   # scalping: 4 h horizon
    kw = dict(persist=persist, max_per_day=max_per_day, label=AUTO_LABEL, style="simple", track=True, mode="auto",
              ledger_path=lp, log=log, max_stack=stack)
    if state_path is not None:
        kw["state_path"] = state_path
    for cfg in cfgs:                                # one instrument at a time; its fee shown in the close message
        check_once([cfg], send, fee_bps=default_cost_bps(cfg.symbol), **kw)
    # trades still open on instruments that are not in today's plan (e.g. a weekend crypto trade on Monday)
    others = [(s, i) for s, i in open_trade_targets(lp) if s not in p["symbols"]]
    if persist:
        for s, i in others:
            try:
                data_mod.load(s, i, refresh=True)
                _ledger_update(Config(symbol=s, interval=i), send, lp, default_cost_bps(s), log)
            except Exception as e:
                log(f"[error] update {s}: {e}")
    return p
