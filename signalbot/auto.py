"""Autopilot: gold while its market is open, a chosen crypto pair on weekends; every signal is tracked with its 'why'."""
from __future__ import annotations

import pandas as pd

from . import data as data_mod
from . import ledger as ledger_mod
from . import markets
from .config import Config, default_cost_bps
from .signals import _ledger_update, check_once

AUTO_LABEL = "EKSPLORASI: strategi belum terbukti. Paper sahaja."
# Rule-based styles run beside the ML signal: (ledger mode, style in styles.py, symbol, interval). Only styles that were not
# negative in scripts/style_study.py belong here (docs/trading-knowledge.md section 5).
LIVE_STYLES = [("momentum", "momentum", "XAUUSD", "4h")]
STYLE_FRESH = pd.Timedelta(minutes=70)               # an entry is only sent soon after its bar closed (fits an hourly task too)


def check_style(now, send, mode: str, style: str, symbol: str, interval: str, ledger_path, log=print, persist: bool = True) -> None:
    """One rule-based style: resolve its open paper trade, then send a signal if the bar that JUST closed gives one.
    One trade at a time (as in the study), own ledger mode, so its results never mix with the ML signals or their learning."""
    from .context import context_for, context_frame
    from .features import atr
    from .signals import Signal
    from .styles import STYLES

    cfg = Config(symbol=symbol, interval=interval)
    df = data_mod.load(symbol, interval, refresh=True)
    if persist:
        _ledger_update(cfg, send, ledger_path, default_cost_bps(symbol), log, modes=[mode])
    bar = df.index[-1]
    side = int(STYLES[style](df)[-1])
    age = pd.Timestamp(now) - (bar + pd.Timedelta(milliseconds=data_mod.INTERVAL_MS[interval]))
    if side == 0 or age > STYLE_FRESH:
        return
    led = ledger_mod.load(ledger_path)
    mine = led[led["mode"] == mode]
    if (mine["status"] == "open").any() or (mine["id"] == ledger_mod.make_id(mode, symbol, interval, bar, side)).any():
        return
    close, a = float(df["close"].iloc[-1]), float(atr(df).iloc[-1])
    frame = context_frame(df, interval)
    sig = Signal(symbol, interval, bar, side, close, close + side * cfg.tp_mult * a, close - side * cfg.tp_mult * a, None,
                 cfg.horizon, cfg.risk, atr=a, style="simple", context=context_for(frame, len(frame) - 1, side),
                 label=f"EKSPLORASI (gaya {mode} {interval}): belum terbukti. Paper sahaja.")
    send(sig.message())
    if persist:
        z = sig.zone_atr * a
        ledger_mod.add_signal(ledger_path, mode, symbol, interval, bar, side, close, sig.tp, sig.sl, cfg.horizon, close - z, close + z,
                              context=sig.context)
    log(f"[{'sent' if persist else 'dry-run'}] {symbol} {interval} {mode} {'LONG' if side == 1 else 'SHORT'} @ {close:.5g}")


def open_trade_targets(path) -> set[tuple[str, str]]:
    led = ledger_mod.load(path)
    o = led[(led["status"] == "open") & (led["mode"] == "auto")]
    return set(zip(o["symbol"], o["interval"]))


def run_auto(now, send, log=print, persist: bool = True, k: int = 2, interval: str = "1h", max_per_day: int = 3,
             ledger_path=None, state_path=None, plan_fn=markets.plan, gold_interval: str | None = None,
             stack: int = 1, use_sop: bool = True, cooldown_bars: int | None = None,
             zone_atr: float | None = None, styles: bool = True) -> dict:
    from .sop import SOP

    lp = ledger_path or ledger_mod.LEDGER_FILE
    p = plan_fn(now, k)
    log(f"[auto] {pd.Timestamp(now):%Y-%m-%d %H:%M} UTC -> {p['market']}: {', '.join(p['symbols'])}")
    itv = gold_interval if (p["market"] == "gold" and gold_interval) else interval
    is_scalp = itv == "15m"
    cfgs = [Config(symbol=s, interval=itv, horizon=16 if is_scalp else None,
                   thr=0.50 if is_scalp else 0.45, margin=0.15 if is_scalp else 0.10) for s in p["symbols"]]
    cd = (4 if is_scalp else 0) if cooldown_bars is None else cooldown_bars
    za = (0.40 if is_scalp else None) if zone_atr is None else zone_atr
    kw = dict(persist=persist, max_per_day=max_per_day, label=AUTO_LABEL, style="simple", track=True, mode="auto",
              ledger_path=lp, log=log, max_stack=stack, sop=SOP() if use_sop else None,
              cooldown_bars=cd, zone_atr=za)
    if state_path is not None:
        kw["state_path"] = state_path
    for cfg in cfgs:                                # one instrument at a time; its fee shown in the close message
        check_once([cfg], send, fee_bps=default_cost_bps(cfg.symbol), **kw)
    for mode, style, sym, s_itv in LIVE_STYLES if styles else []:
        if sym in p["symbols"]:                     # only while that market is in today's plan (gold: market open)
            try:
                check_style(now, send, mode, style, sym, s_itv, lp, log=log, persist=persist)
            except Exception as e:                  # a style must never stop the main signal or the open-trade updates
                log(f"[error] {mode} {sym}: {e}")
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
