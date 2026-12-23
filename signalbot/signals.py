"""Compute the latest signal and run the periodic watcher (with de-duplication)."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from .backtest import pick_side
from .config import Config
from .health import assess
from . import sop as sop_mod
from . import data as data_mod
from . import account as account_mod
from . import ledger as ledger_mod
from .data import DATA_DIR, INTERVAL_MS, is_crypto
from .model import fit_final, predict_last, walk_forward
from .pipeline import build

STATE_FILE = DATA_DIR / "last_signals.json"
# Gold 15m: Yahoo keeps only 60 days of GC=F 15m bars, so the model is trained on PAXG (gold-backed token, years of 15m
# history) and applied to GC=F features. Validated out-of-sample on real gold (see docs/trading-knowledge.md).
PROXY_TRAIN = {("XAUUSD", "15m"): "PAXGUSDT"}


@dataclass
class Signal:
    symbol: str
    interval: str
    bar_time: object
    side: int            # +1 long, -1 short, 0 none
    close: float
    tp: float | None
    sl: float | None
    proba: tuple
    horizon: int
    risk: float
    checks: dict | None = None     # SOP checklist for the chosen side
    health_line: str = ""
    blocked: str = ""              # why a model signal was NOT sent
    context: dict | None = None    # market context at the signal bar (for the "why" engine)
    exit_note: str = ""            # e.g. "Profil TP/SL dipelajari: tp3_sl1.5"
    label: str = ""                # optional one-line warning prepended to the message
    footer: str = ""               # optional extra line (e.g. daily counter)
    atr: float = 0.0               # ATR at the signal bar (entry zone width)
    style: str = "full"            # "full" | "simple" (scalp-style short message)
    zone_atr: float = 0.25         # entry zone = reference price +/- zone_atr * ATR

    def head(self) -> str:
        return (f"{self.symbol} {self.interval} | bar closed {self.bar_time:%Y-%m-%d %H:%M} UTC"
                f" | close {self.close:.5g}")

    def probs(self) -> str:
        if self.proba is None:
            return "Model probabilities: n/a (test message)"
        return f"P(down)={self.proba[0]:.2f} P(none)={self.proba[1]:.2f} P(up)={self.proba[2]:.2f}"

    def _simple(self) -> str:
        """Short message: direction, entry, entry zone, TP, SL, expiry. ASCII only (Windows log files)."""
        half = self.zone_atr * self.atr
        mins = self.horizon * INTERVAL_MS[self.interval] // 60_000
        dur = f"{mins // 60} jam" if mins >= 60 and mins % 60 == 0 else f"{mins} minit"
        d = "LONG" if self.side == 1 else "SHORT"
        if self.symbol == "XAUUSD":      # actual price levels; futures price + the user's broker offset (settings)
            from .settings import gold_offset

            off = gold_offset()
            entry = self.close + off
            note = ("Nota: harga futures (GC=F); laraskan jika harga broker anda beza." if off == 0
                    else f"Nota: paras sudah dilaraskan {off:+.1f} ke harga broker anda.")
            lines = [f"{d} XAUUSD {self.interval}",
                     f"Entry: {entry:.1f} (zon masuk {entry - half:.1f} - {entry + half:.1f})",
                     f"TP: {self.tp + off:.1f} ({self.tp - self.close:+.1f})",
                     f"SL: {self.sl + off:.1f} ({self.sl - self.close:+.1f})"]
            from .settings import load_account

            acct = load_account()
            if acct.lot > 0:                       # position size in LOTS with the dollar risk it implies
                oz = acct.lot * acct.lot_oz * (0.01 if acct.cent else 1.0)
                lines.append(f"Lot {acct.lot:g}{' (cent)' if acct.cent else ''}: rugi ~${oz * abs(self.sl - self.close):.2f} jika SL, "
                             f"untung ~${oz * abs(self.tp - self.close):.2f} jika TP, margin ~${oz * self.close / acct.broker_leverage:.2f} "
                             f"({acct.broker_leverage:g}x)")
            lines += [f"Tamat: {self.horizon} bar ({dur})", note]
        else:
            lines = [f"{d} {self.symbol} {self.interval}",
                     f"Entry: {self.close:.5g}",
                     f"Julat masuk: {self.close - half:.5g} - {self.close + half:.5g}",
                     f"TP: {self.tp:.5g}",
                     f"SL: {self.sl:.5g}",
                     f"Tamat: {self.horizon} bar ({dur})"]
        ctx_line = self.context_line()
        if ctx_line:
            lines.append(ctx_line)
        if self.exit_note:
            lines.append(self.exit_note)
        if self.label:
            lines.append(self.label)
        if self.footer:
            lines.append(self.footer)
        return "\n".join(lines)

    def context_line(self) -> str:
        """'Konteks: ...' with up to three notable factors (detected context, not proof of cause)."""
        if not self.context:
            return ""
        from .why import label, tags_from

        tags = tags_from(self.context)
        keys = ["with_4h", "against_4h", "with_1d", "against_1d", "room_small", "room_big", "extended", "rsi_stretched",
                "squeeze", "low_vol", "high_vol"]
        picked = [label(k, self.context) for k in keys if tags[k]][:3]
        return ("Konteks: " + "; ".join(picked)) if picked else ""

    def message(self) -> str:
        if self.style == "simple" and self.side != 0:
            return self._simple()
        body = self._body()
        if self.label:
            body = self.label + "\n" + body
        return body + ("\n" + self.footer if self.footer and self.side else "")

    def _body(self) -> str:
        if self.side == 0:
            why = f"  [{self.blocked}]" if self.blocked else ""
            return f"{self.head()}\nNO TRADE{why}  {self.probs()}"
        checks = ""
        if self.checks:
            checks = "SOP: " + " ".join(f"{k} {'OK' if v else 'X'}" for k, v in self.checks.items()) + "\n"
        health = self.health_line + "\n" if self.health_line else ""
        return (f"{'LONG' if self.side == 1 else 'SHORT'} {self.symbol} ({self.interval})\n"
                f"Ref price {self.close:.5g}  TP {self.tp:.5g}  SL {self.sl:.5g}  "
                f"max {self.horizon} bars\n{self.probs()}\n{checks}{health}"
                f"Research signal, not financial advice. Risk max {self.risk:.0%} per trade.")


def compute_signal(cfg: Config, refresh: bool = True, sop: "sop_mod.SOP | None" = None,
                   health_gate: bool = False, playbook_rules: list | None = None) -> Signal:
    """Model signal -> SOP checklist -> strategy health gate. Any failure turns it into NO TRADE."""
    ds = build(cfg, refresh=refresh)
    proxy = PROXY_TRAIN.get((cfg.symbol, cfg.interval))
    if proxy:
        tcfg = Config(symbol=proxy, interval=cfg.interval, horizon=cfg.horizon, tp_mult=cfg.tp_mult)
        tds = build(tcfg, refresh=refresh)
        model = fit_final(tds.X, tds.y, tds.barriers.valid, tcfg)
        p = predict_last(model, ds.X.reindex(columns=tds.X.columns))
    else:
        model = fit_final(ds.X, ds.y, ds.barriers.valid, cfg)
        p = predict_last(model, ds.X)
    raw_side, side, blocked, checks, health_line = pick_side(p, cfg), 0, "", None, ""
    gate = None

    if raw_side == 0:
        blocked = "model not confident"
    else:
        side = raw_side
        if sop is not None:
            rules = sop_mod.evaluate(ds.df, ds.atr, cfg, sop)
            gate = sop_mod.gate(rules)
            checks = sop_mod.checklist(rules, raw_side)
            failed = [k for k, v in checks.items() if not v]
            if failed:
                side, blocked = 0, "SOP failed: " + ", ".join(failed)
        if side and health_gate:
            proba = walk_forward(ds.X, ds.y, ds.barriers.valid, cfg)
            h = assess(ds, proba, cfg, gate)
            health_line = h.line()
            if not h.ok:
                side, blocked = 0, "health gate: " + "; ".join(h.reasons)

    ctx = None
    if raw_side != 0:                      # record the market context of every model signal (also blocked ones)
        from .context import context_for, context_frame

        frame = context_frame(ds.df.iloc[-3000:], cfg.interval)
        ctx = context_for(frame, len(frame) - 1, raw_side, margin=float(abs(p[2] - p[0])))
        if side and playbook_rules:
            from .learn import apply_rules
            from .why import tags_from

            hit = apply_rules(playbook_rules, tags_from(ctx))
            if hit:
                side, blocked = 0, "dipelajari: " + ", ".join(hit)

    close = float(ds.df["close"].iloc[-1])
    tp_dist = (cfg.exit_tp or cfg.tp_mult) * float(ds.atr.iloc[-1])
    sl_dist = (cfg.exit_sl or cfg.tp_mult) * float(ds.atr.iloc[-1])
    return Signal(cfg.symbol, cfg.interval, ds.df.index[-1], side, close,
                  close + side * tp_dist if side else None, close - side * sl_dist if side else None,
                  tuple(float(x) for x in p), cfg.horizon, cfg.risk, checks, health_line, blocked,
                  atr=float(ds.atr.iloc[-1]), context=ctx)


def _load_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def should_send(sig: Signal, state: dict, open_same_side: int = 0, max_stack: int = 1,
                cooldown_bars: int = 0) -> bool:
    """Send only real signals, once per bar, respecting cooldown and not while a same-side trade is still 'open'."""
    if sig.side == 0:
        return False
    last = state.get(f"{sig.symbol}_{sig.interval}")
    if not last:
        return True
    if last["bar"] == sig.bar_time.isoformat():
        return False
    bar_ms = INTERVAL_MS[sig.interval]
    bars_since = (sig.bar_time.value // 1_000_000 - last["bar_ms"]) // bar_ms
    if cooldown_bars > 0 and bars_since < cooldown_bars:
        return False                                  # cooldown: avoid rapid flipping / chasing signals
    if max_stack > 1 and last["side"] == sig.side and open_same_side < max_stack:
        return True                                   # stacking: another entry in the same direction is allowed
    return not (last["side"] == sig.side and bars_since < sig.horizon)


def record(sig: Signal, state: dict, path: Path) -> None:
    state[f"{sig.symbol}_{sig.interval}"] = {
        "bar": sig.bar_time.isoformat(), "bar_ms": sig.bar_time.value // 1_000_000, "side": sig.side}
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(state))


def daily_count(state: dict, day: str) -> int:
    c = state.get("_count") or {}
    return int(c.get("n", 0)) if c.get("date") == day else 0


def _ledger_update(cfg: Config, send, path, fee_bps: float, log, modes=("scalp", "ml", "auto")) -> None:
    """Resolve open paper trades with fresh data and tell the user about any that just finished."""
    df = data_mod.load(cfg.symbol, cfg.interval)
    newly = ledger_mod.update(path, cfg.symbol, cfg.interval, df, modes=list(modes))
    done = []
    by_id = {}
    if newly:
        from .settings import load_account

        rp = account_mod.replay(ledger_mod.load(path), load_account()).trades
        by_id = {r["id"]: r for _, r in rp.iterrows()}
        account_mod.save_csv(ledger_mod.load(path), Path(path).with_name("paper_account.csv"), load_account())
    for row in newly:
        log(f"[paper] {row['symbol']} {row['status']} {float(row['gross_r']):+.2f} R")
        try:
            send(ledger_mod.close_message(row, fee_bps, by_id.get(row["id"])))
            done.append(row["id"])
        except Exception as e:  # keep the record even if Telegram fails
            log(f"[error] close alert not sent: {e}")
    if done:
        ledger_mod.mark_notified(path, done)


def check_once(cfgs: list[Config], send, state_path: Path = STATE_FILE, log=print,
               persist: bool = True, sop=None, health_gate: bool = False,
               max_per_day: int | None = None, label: str = "", style: str = "full",
               track: bool = False, mode: str = "ml", ledger_path=None, fee_bps: float = 8.0,
               playbook_path=None, max_stack: int = 1, cooldown_bars: int = 0,
               zone_atr: float | None = None) -> None:
    lp = ledger_path or ledger_mod.LEDGER_FILE
    for cfg in cfgs:
        try:
            from .learn import PLAYBOOK_FILE, load_playbook

            entry = load_playbook(playbook_path or PLAYBOOK_FILE).get(cfg.symbol, {})
            rules, ex = entry.get("rules", []), entry.get("exit")
            if ex:                                        # a TP/SL profile that passed the learning guardrails
                from dataclasses import replace

                cfg = replace(cfg, exit_tp=ex["tp"], exit_sl=ex["sl"])
            sig = compute_signal(cfg, sop=sop, health_gate=health_gate, playbook_rules=rules)
            if ex:
                sig.exit_note = f"Profil TP/SL dipelajari: {ex['profile']}"
            sig.label, sig.style = label, style
            if zone_atr is not None:
                sig.zone_atr = zone_atr
            if track and persist:
                _ledger_update(cfg, send, lp, fee_bps, log)
            state = _load_state(state_path)
            open_same = ledger_mod.count_open(lp, sig.symbol, sig.interval, sig.side) if (track and max_stack > 1) else 0
            ok = should_send(sig, state, open_same, max_stack, cooldown_bars=cooldown_bars)
            preview_dup = (not persist) and (not ok) and sig.side != 0
            if preview_dup:  # dry-run is a preview: show the message even if this bar was already sent
                log("[preview] this bar was already sent earlier; showing the message anyway")
            if ok or preview_dup:
                day = sig.bar_time.strftime("%Y-%m-%d")
                n = daily_count(state, day)
                if max_per_day is not None and n >= max_per_day:
                    log(f"[skip] {sig.head()} | daily cap {max_per_day} reached")
                    continue
                if max_per_day is not None:
                    sig.footer = f"Signal {n + 1}/{max_per_day} today (UTC)"
                send(sig.message())
                state["_count"] = {"date": day, "n": n + 1}
                if persist:
                    record(sig, state, state_path)
                    if track:
                        zone = sig.zone_atr * sig.atr
                        ledger_mod.add_signal(lp, mode, sig.symbol, sig.interval, sig.bar_time, sig.side, sig.close,
                                              sig.tp, sig.sl, sig.horizon, sig.close - zone, sig.close + zone,
                                              context=sig.context)
                log(f"[{'sent' if persist else 'dry-run'}] {sig.symbol} "
                    f"{'LONG' if sig.side == 1 else 'SHORT'} @ {sig.close:.5g}")
            else:
                log(f"[skip] {sig.head()} | {sig.blocked or 'already sent'}")
        except Exception as e:  # keep the watcher alive on network/data errors
            log(f"[error] {cfg.symbol}: {e}")


def next_run(now: float, interval: str, delay_s: int = 60) -> float:
    sec = INTERVAL_MS[interval] / 1000
    return (now // sec + 1) * sec + delay_s


def watch(cfgs: list[Config], send, delay_s: int | None = None, log=print, persist: bool = True,
          sop=None, health_gate: bool = False, max_per_day: int | None = None, label: str = "",
          style: str = "full", track: bool = False, mode: str = "ml", fee_bps: float = 8.0) -> None:
    interval = cfgs[0].interval
    if delay_s is None:  # Binance candles are final right away; Yahoo forex lags ~1 min
        delay_s = 5 if all(is_crypto(c.symbol) for c in cfgs) else 60
    log(f"watching {', '.join(c.symbol for c in cfgs)} on {interval}; Ctrl+C to stop")
    while True:
        check_once(cfgs, send, log=log, persist=persist, sop=sop, health_gate=health_gate,
                   max_per_day=max_per_day, label=label, style=style, track=track, mode=mode, fee_bps=fee_bps)
        wake = next_run(time.time(), interval, delay_s)
        log(f"next check at {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(wake))} UTC")
        time.sleep(max(1, wake - time.time()))
