"""`learn` command: find which context factors really separate TP from SL, with guardrails (see learn.py)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import ledger as ledger_mod
from .config import Config, default_cost_bps
from .context import context_for, context_frame
from .learn import MAX_RULES, MIN_N, PLAYBOOK_FILE, load_playbook, save_playbook, update_playbook
from .why import TAG_ORDER, label, tags_from

MIN_TRADES_TO_LEARN = 4 * MIN_N


def _is_style(led: pd.DataFrame) -> pd.Series:
    from .auto import LIVE_STYLES

    return led["mode"].isin([m for m, *_ in LIVE_STYLES])


def ledger_dataset(led: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Closed paper trades of one instrument as rows: time, net R, one boolean column per tag.
    Rule-based styles are left out: rules learned here are applied to the ML signals only."""
    c = led[(led["symbol"] == symbol) & ~_is_style(led) & led["status"].isin(ledger_mod.CLOSED) & led["context"].notna()]
    cost = default_cost_bps(symbol)
    rows = []
    for _, r in c.iterrows():
        ctx = json.loads(r["context"])
        net = float(r["gross_r"]) - (cost / 1e4) / float(r["stop_frac"])
        rows.append({"time": pd.Timestamp(r["signal_time"]), "r": net, **tags_from(ctx)})
    return pd.DataFrame(rows, columns=["time", "r"] + TAG_ORDER)


def history_dataset(symbol: str, interval: str = "1h") -> pd.DataFrame:
    """Walk-forward ML backtest trades of the instrument, with the context tags at each signal bar."""
    from .backtest import run_backtest
    from .model import walk_forward
    from .pipeline import build

    cfg = Config(symbol=symbol, interval=interval)
    ds = build(cfg)
    p = walk_forward(ds.X, ds.y, ds.barriers.valid, cfg)
    tr = run_backtest(ds.df, ds.barriers, ds.atr, p, cfg).trades
    frame = context_frame(ds.df, interval)
    rows = []
    for t in tr.itertuples():
        i = ds.df.index.get_loc(t.time)
        rows.append({"time": t.time, "r": t.r, **tags_from(context_for(frame, i, int(t.side)))})
    return pd.DataFrame(rows, columns=["time", "r"] + TAG_ORDER)


def shadow_dataset(led: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Per trade: time + P&L (ATR units) of every exit profile, for trades whose shadow simulation is complete."""
    c = led[(led["symbol"] == symbol) & ~_is_style(led) & led["shadow"].notna()]
    rows = [{"time": pd.Timestamp(r["signal_time"]), **json.loads(r["shadow"])} for _, r in c.iterrows()]
    return pd.DataFrame(rows)


def exits_report(symbol: str, shadow: pd.DataFrame, apply: bool, pb_path=PLAYBOOK_FILE) -> str:
    from .learn import EXIT_MIN_EFFECT, EXIT_MIN_N, update_exit_playbook

    if len(shadow) < EXIT_MIN_N:
        return (f"PROFIL TP/SL {symbol}: baru {len(shadow)} signal dengan simulasi lengkap; perlu sekurang-kurangnya "
                f"{EXIT_MIN_N}. Profil sekarang kekal (base 1.5/1.5 ATR).")
    pb = load_playbook(pb_path)
    out = update_exit_playbook(pb, symbol, shadow, apply=apply)
    if apply:
        save_playbook(pb, pb_path)
    eff = out["effects"]
    lines = [f"PROFIL TP/SL {symbol}: {len(shadow)} signal (P&L dalam ATR, selepas yuran; beza berpasangan vs base)",
             "  profil          purata   beza vs base  p(latih)  q    beza holdout (p)"]
    for _, r in eff.iterrows():
        lines.append(f"  {r['profile']:<14s} {r['mean_pnl']:+.3f}  {r['diff']:+.3f}        {r['train_p']:.3f}   {r['train_q']:.2f}  "
                     f"{r['hold_diff']:+.3f} ({r['hold_p']:.2f})")
    prop = out["proposal"]
    lines.append(f"Lulus semua pagar (q<=0.10, beza>={EXIT_MIN_EFFECT} ATR, holdout positif p<=0.20): "
                 + (f"{prop['profile']} (TP {prop['tp']} / SL {prop['sl']} ATR)" if prop else "TIADA, kekal base"))
    if apply:
        cur = pb.get(symbol, {}).get("exit")
        lines.append("Profil aktif sekarang: " + (cur["profile"] if cur else "base (1.5/1.5)"))
    else:
        lines.append("(pratonton sahaja; guna --apply untuk memakai profil yang lulus)")
    return "\n".join(lines)


def effects_text(eff: pd.DataFrame, top: int = 6) -> str:
    if eff.empty:
        return "  (belum cukup trade untuk mana-mana faktor)"
    lines = ["  faktor               dengan   tanpa   beza    p      q"]
    for _, r in eff.head(top).iterrows():
        lines.append(f"  {r['tag']:<18s} {r['mean_with']:+.2f}R  {r['mean_without']:+.2f}R  {r['diff']:+.2f}  "
                     f"{r['p']:.3f}  {r['q']:.3f}  (n={int(r['n_with'])})")
    return "\n".join(lines)


def learn_report(symbol: str, data: pd.DataFrame, apply: bool, pb_path=PLAYBOOK_FILE, source="") -> str:
    pb = load_playbook(pb_path)
    if len(data) < MIN_TRADES_TO_LEARN:
        return (f"BELAJAR {symbol} ({source}): baru {len(data)} trade tamat dengan konteks. Perlu sekurang-kurangnya "
                f"{MIN_TRADES_TO_LEARN} sebelum sebarang kesimpulan. Belum ada peraturan diubah.")
    out = update_playbook(pb, symbol, data, apply=apply)
    if apply:
        save_playbook(pb, pb_path)
    rules = pb[symbol]["rules"]
    lines = [f"BELAJAR {symbol} ({source}): {len(data)} trade, purata {data['r'].mean():+.3f} R",
             "Faktor paling berkait dengan keputusan (seluruh data, sebelum pembetulan ujian berganda):",
             effects_text(pd.DataFrame(out["effects"])),
             f"Peraturan yang lulus SEMUA pagar (train 60% / holdout 40%, q<=0.10, beza>=0.15R): "
             f"{[c['tag'] for c in out['candidates']] or 'TIADA'}"]
    if apply:
        lines.append(f"Peraturan aktif sekarang (maks {MAX_RULES}): {[r['tag'] for r in rules] or 'TIADA'}")
    else:
        lines.append("(pratonton sahaja; guna --apply untuk simpan peraturan yang lulus ke playbook)")
    return "\n".join(lines)


def cmd_learn(a):
    from .notify import send_telegram

    led = ledger_mod.load()
    symbols = [a.history.upper()] if a.history else sorted(led["symbol"].dropna().unique())
    if not symbols:
        print("Belum ada trade direkod untuk dipelajari.")
        return
    texts = []
    for sym in symbols:
        if a.exits:
            texts.append(exits_report(sym, shadow_dataset(led, sym), a.apply))
        elif a.history:
            data = history_dataset(sym, a.interval)
            texts.append(learn_report(sym, data, a.apply, source=f"sejarah walk-forward {a.interval}"))
        else:
            texts.append(learn_report(sym, ledger_dataset(led, sym), a.apply, source="paper trade sebenar"))
    text = "\n\n".join(texts)
    print(text)
    if a.notify:
        send_telegram(text[:3500])
        print("sent to Telegram")


def add_parser(sub):
    sp = sub.add_parser("learn", help="learn which context factors separate TP from SL (with guardrails)")
    sp.add_argument("--history", metavar="SYMBOL", help="learn from the walk-forward backtest trades of SYMBOL")
    sp.add_argument("--interval", default="1h")
    sp.add_argument("--exits", action="store_true", help="compare alternative TP/SL profiles tracked in shadow on real signals")
    sp.add_argument("--apply", action="store_true", help="save rules that pass every guardrail to data/playbook.json")
    sp.add_argument("--notify", action="store_true")
    sp.set_defaults(fn=cmd_learn)
