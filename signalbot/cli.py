from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from . import data
from .backtest import random_baseline, run_backtest
from .config import Config, default_cost_bps
from .model import fit_final, predict_last, walk_forward
from .notify import find_chat_ids, send_telegram
from .features import atr
from .health import assess
from .model import walk_forward as _wf  # noqa: F401
from .signals import Signal, check_once, compute_signal, watch
from .sop import SOP, evaluate as sop_evaluate, gate as sop_gate, sop_document_preset
from .pipeline import build


def _cfg(a, symbol: str | None = None) -> Config:
    return Config(symbol=(symbol or a.symbol).upper(), interval=a.interval, thr=a.thr, margin=a.margin, tp_mult=a.tp_mult,
                  horizon=a.horizon, cost_bps=a.cost_bps, use_funding=getattr(a, "funding", False))


def cmd_fetch(a):
    df = data.fetch(a.symbol, a.interval)
    print(f"{a.symbol.upper()}: {len(df)} bars  {df.index[0]} -> {df.index[-1]}")


def cmd_backtest(a):
    cfg = _cfg(a)
    ds = build(cfg, refresh=a.refresh)
    proba = walk_forward(ds.X, ds.y, ds.barriers.valid, cfg)
    oos = ~np.isnan(proba[:, 0])
    g = None if a.no_sop else sop_gate(sop_evaluate(ds.df, ds.atr, cfg, SOP()))
    res = run_backtest(ds.df, ds.barriers, ds.atr, proba, cfg, gate=g)
    s = res.stats
    print(f"\n=== {cfg.symbol} {cfg.interval} | walk-forward OOS from {ds.df.index[oos][0]:%Y-%m-%d} "
          f"({oos.sum()} bars) | cost {cfg.cost_bps:g} bps/trade | thr {cfg.thr} margin {cfg.margin} | SOP {'off' if a.no_sop else 'on'} ===")
    if not s["trades"]:
        print("No trades. Try lowering --margin.")
        return
    print(f"trades        {s['trades']}   (long share {s['long_share']:.0%})")
    print(f"win rate      {s['win_rate']:.1%}")
    print(f"expectancy    {s['expectancy_r']:+.3f} R / trade")
    print(f"profit factor {s['profit_factor']:.2f}")
    print(f"return        {s['total_return']:+.1%}  (risk {cfg.risk:.0%}/trade, compounded)")
    print(f"max drawdown  {s['max_drawdown']:.1%}")
    base = random_baseline(ds.df, ds.barriers, ds.atr, proba, cfg, gate=g)
    print(f"random-side baseline expectancy {base:+.3f} R  "
          f"(model edge over random: {s['expectancy_r'] - base:+.3f} R)")
    h = assess(ds, proba, cfg, g)
    print("HEALTH GATE:", "PASS - signals would be sent" if h.ok
          else "FAIL - signals would be blocked: " + "; ".join(h.reasons))


def cmd_signal(a):
    sig = compute_signal(_cfg(a), sop=None if a.no_sop else SOP(), health_gate=not a.no_health_gate)
    print(sig.message())
    if a.notify and sig.side:
        send_telegram(sig.message())
        print("sent to Telegram")


def cmd_watch(a):
    cfgs = [_cfg(a, sym) for sym in a.symbols]
    sop, hg = (None if a.no_sop else SOP()), not a.no_health_gate
    send = (lambda m: print("[dry-run]\n" + m)) if a.dry_run else send_telegram
    if a.once:
        check_once(cfgs, send, persist=not a.dry_run, sop=sop, health_gate=hg)
    else:
        watch(cfgs, send, persist=not a.dry_run, sop=sop, health_gate=hg)


def cmd_health(a):
    cfg = _cfg(a)
    ds = build(cfg, refresh=a.refresh)
    proba = _wf(ds.X, ds.y, ds.barriers.valid, cfg)
    g = None if a.no_sop else sop_gate(sop_evaluate(ds.df, ds.atr, cfg, SOP()))
    h = assess(ds, proba, cfg, g)
    print(f"{cfg.symbol} {cfg.interval}: {h.line()} | random-side {h.baseline:+.3f} R")
    if h.recent:
        print(f"last 180d: {h.recent.get('trades', 0)} trades, "
              f"{h.recent.get('expectancy_r', float('nan')):+.3f} R/trade")
    print("PASS - signals would be sent" if h.ok else "FAIL - signals blocked: " + "; ".join(h.reasons))


def demo_text(cfg: Config, df, atr_s, side: int) -> str:
    close = float(df["close"].iloc[-1])
    dist = cfg.tp_mult * float(atr_s.iloc[-1])
    sig = Signal(cfg.symbol, cfg.interval, df.index[-1], side, close, close + side * dist,
                 close - side * dist, None, cfg.horizon, cfg.risk, None,
                 "TEST ONLY: levels from live price + ATR. No model, no SOP, no edge checked.")
    return "TEST ONLY - NOT A REAL SIGNAL - DO NOT TRADE\n" + sig.message()


def demo_signal_text(cfg: Config, df, side: int) -> str:
    """A TEST signal in exactly the format of a real autopilot signal (incl. the market-context line)."""
    from .context import context_for, context_frame

    a = atr(df)
    close, dist = float(df["close"].iloc[-1]), cfg.tp_mult * float(a.iloc[-1])
    frame = context_frame(df.iloc[-3000:], cfg.interval)
    sig = Signal(cfg.symbol, cfg.interval, df.index[-1], side, close, close + side * dist, close - side * dist,
                 None, cfg.horizon, cfg.risk, None, "", "", atr=float(a.iloc[-1]),
                 context=context_for(frame, len(frame) - 1, side), style="simple",
                 label="UJIAN: BUKAN signal sebenar, jangan trade.")
    return sig.message()


def demo_close_text(cfg: Config, df, side: int, outcome: str = "tp") -> str:
    """A TEST 'trade finished' message: the why-explanation and the simulated USD result, in the real format."""
    import pandas as pd

    from . import ledger as ledger_mod
    from .account import Account, replay
    from .context import context_for, context_frame
    from .why import explain

    a = atr(df)
    close, dist = float(df["close"].iloc[-1]), cfg.tp_mult * float(a.iloc[-1])
    ctx = context_for(context_frame(df.iloc[-3000:], cfg.interval), len(df.iloc[-3000:]) - 1, side)
    stop_frac, g = dist / close, (1.0 if outcome == "tp" else -1.0)
    path = dict(mfe_r=1.0 if outcome == "tp" else 0.15, mae_r=0.2 if outcome == "tp" else 1.0, bars=4, exit_range_atr=1.2)
    t0 = pd.Timestamp("2026-01-05 10:00", tz="UTC")
    row = {c: float("nan") for c in ledger_mod.COLUMNS}
    row.update(id="demo", mode="auto", symbol=cfg.symbol, interval=cfg.interval, side=side, signal_time=t0.isoformat(),
               entry_ref=close, sl=close - side * dist, status=outcome, gross_r=g, stop_frac=stop_frac, fill=close,
               exit_price=close + side * g * dist, exit_time=(t0 + pd.Timedelta(hours=4)).isoformat(), bars=4,
               why=explain(outcome, ctx, path), mfe_r=path["mfe_r"], mae_r=path["mae_r"])
    led = pd.DataFrame([row], columns=ledger_mod.COLUMNS)
    from .settings import load_account

    acct = replay(led, load_account()).trades.iloc[0]
    return "UJIAN (contoh format, BUKAN trade sebenar)\n" + ledger_mod.close_message(led.iloc[0], default_cost_bps(cfg.symbol), acct)


def cmd_demo(a):
    cfg = _cfg(a)
    df = data.load(cfg.symbol, cfg.interval, refresh=True)  # incremental: only new bars
    side = 1 if a.side == "long" else -1
    texts = [demo_text(cfg, df, atr(df), side) if a.full else demo_signal_text(cfg, df, side)]
    if a.close:                                         # also a sample TP and SL message with the why + USD result
        texts += [demo_close_text(cfg, df, side, "tp"), demo_close_text(cfg, df, side, "sl")]
    for text in texts:
        print(text + "\n")
        if not a.dry_run:
            send_telegram(text)
    if not a.dry_run:
        print("Test message(s) sent. Check your Telegram.")


SCALP_LABEL = "UNVALIDATED: backtest negatif selepas yuran. Paper / saiz kecil sahaja."


def cmd_scalp(a):
    cfgs = [_cfg(a, sym) for sym in a.symbols]
    sop = sop_document_preset() if a.sop_doc else (None if a.no_sop else SOP())
    send = (lambda m: print("[dry-run]\n" + m)) if a.dry_run else send_telegram
    cd = 4 if a.cooldown is None else a.cooldown
    kw = dict(sop=sop, health_gate=False, max_per_day=a.max_per_day, label=SCALP_LABEL,
              style="full" if a.full_message else "simple", track=True, mode="scalp", fee_bps=a.fee_bps,
              cooldown_bars=cd, zone_atr=0.40)
    if a.once:
        check_once(cfgs, send, persist=not a.dry_run, **kw)
    else:
        watch(cfgs, send, persist=not a.dry_run, **kw)


def cmd_report(a):
    from .ledger import report_text

    from .account import Account

    from .settings import load_account

    saved = load_account()
    acct = Account(start=a.start if a.start != 100.0 else saved.start, margin_pct=a.margin_pct, risk_pct=a.risk_pct,
                   max_lev=a.max_lev, fee_bps=a.fee_bps, leverage=a.leverage, lot=saved.lot,
                   broker_leverage=saved.broker_leverage, cent=saved.cent)
    if a.daily:
        from .account import daily_text
        from .ledger import load

        led = load()
        text = daily_text(led if a.mode == "all" else led[led["mode"] == a.mode], acct)
    else:
        text = report_text(mode=a.mode, last=a.last, acct=acct)
    print(text)
    if a.notify:
        send_telegram(text)
        print("sent to Telegram")


def cmd_auto(a):
    import time as _time

    from .auto import run_auto

    send = (lambda m: print("[dry-run]\n" + m)) if a.dry_run else send_telegram
    while True:
        run_auto(pd.Timestamp.now(tz="UTC"), send, persist=not a.dry_run, k=a.pairs, max_per_day=a.max_per_day,
                 gold_interval=a.gold_interval, stack=a.stack, use_sop=not a.no_sop, cooldown_bars=a.cooldown, styles=not a.no_styles)
        if a.once or a.dry_run:
            return
        step = 900 if a.gold_interval == "15m" else 3600
        _time.sleep(max(60, step - _time.time() % step + 20))


def cmd_gold_offset(a):
    from .settings import SETTINGS_FILE, gold_offset, set_gold_offset

    if a.value is not None:
        set_gold_offset(a.value)
        print(f"Selesai. Paras emas dalam mesej akan ditambah {a.value:+.2f} (disimpan dalam {SETTINGS_FILE}).")
    else:
        print(f"Offset emas semasa: {gold_offset():+.2f}  (harga broker = harga futures + offset)")
    print("Cara kira: offset = harga broker anda - harga 'Entry' dalam mesej, pada masa yang sama.")


def cmd_lot(a):
    from .settings import load_account, set_value

    if a.lot is not None:
        set_value("lot", a.lot)
    if a.broker_leverage is not None:
        set_value("broker_leverage", a.broker_leverage)
    if a.cent is not None:
        set_value("cent", a.cent)
    if a.start is not None:
        set_value("start", a.start)
    ac = load_account()
    oz = ac.lot * ac.lot_oz * (0.01 if ac.cent else 1.0)
    print(f"Saiz emas: {ac.lot:g} lot{' (cent)' if ac.cent else ''} = {oz:g} auns | leverage broker {ac.broker_leverage:g}x | modal simulasi ${ac.start:g}")
    print(f"Setiap $1 pergerakan harga emas = ${oz:g}. Contoh rugi jika SL kena:")
    for stop in (5, 10, 20, 32):
        print(f"  SL ${stop:>2}: rugi ${oz * stop:.2f}  ({oz * stop / ac.start:.0%} daripada ${ac.start:g})")
    print(f"Margin diperlukan pada harga $3600: ${oz * 3600 / ac.broker_leverage:.2f} setiap entry")


def cmd_where(a):
    from . import paths

    if a.home:                                        # used by the .cmd scripts to find the log folder
        print(paths.HOME)
        return
    print(f"Folder data AI trade (rekod, akaun, pembelajaran, tetapan, log): {paths.HOME}")
    print(f"Folder server (data pasaran dimuat turun dari Binance/Yahoo):   {paths.SERVER}")
    print(f"Fail penunjuk: {paths.POINTER} ({'ada' if paths.POINTER.exists() else 'tiada: guna lalai folder data'})")


def cmd_data_folder(a):
    import os
    from pathlib import Path

    from . import paths

    new_home = Path(a.path).expanduser()
    new_server = Path(a.server).expanduser() if a.server else new_home / "server"
    if new_home.resolve() == paths.ROOT.resolve():
        raise SystemExit("Pilih folder lain, bukan folder kod bot.")
    if new_home.exists() and not new_home.is_dir():
        raise SystemExit(f"{new_home} ialah fail, bukan folder.")
    new_home.mkdir(parents=True, exist_ok=True)
    new_server.mkdir(parents=True, exist_ok=True)
    rep = {"moved": [], "skipped": []} if a.no_move else paths.migrate(paths.HOME, paths.SERVER, new_home, new_server)
    paths.write_pointer(new_home, Path(a.server).expanduser() if a.server else None)
    print(f"Folder data AI trade : {new_home}")
    print(f"Folder server        : {new_server}")
    print(f"Dipindahkan {len(rep['moved'])} fail/folder" + (f", dilangkau {len(rep['skipped'])} (sudah wujud di destinasi): "
                                                           f"{', '.join(rep['skipped'])}" if rep["skipped"] else "") + ".")
    if os.environ.get("SIGNALBOT_HOME"):
        print("AMARAN: pembolehubah SIGNALBOT_HOME sedang mengatasi tetapan ini. Buang ia jika mahu guna folder baharu.")
    print("Tetapan berkuat kuasa pada larian seterusnya (tugas Task Scheduler turut mengikutnya).")


def cmd_weekly_report(a):
    from . import paths
    from .notify import send_telegram_photo
    from .report import generate

    out = a.out or (paths.HOME / "Laporan Mingguan")
    res = generate(out, demo=a.demo)
    print(res["text"])
    print(f"\nGambar : {res['png']}\nExcel  : {res['xlsx']}")
    if a.notify:
        send_telegram_photo(res["png"], res["text"])
        print("Gambar dihantar ke Telegram.")


def cmd_server(a):
    from . import paths
    from .notify import send_telegram, send_telegram_photo
    from .server import Logger, Schedule, Server, announce_text, build_jobs

    fast = a.gold_interval == "15m"
    sched = Schedule(auto_step_s=900 if fast else 3600, auto_delay_s=20 if fast else 120, daily_at=a.daily_time,
                     weekly_day=["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"].index(a.weekly_day),
                     weekly_at=a.weekly_time)
    log = Logger(paths.HOME / "server.log")
    send = (lambda m: log("[dry-run] " + m.replace("\n", " | "))) if a.dry_run else send_telegram
    send_photo = ((lambda p, c: log(f"[dry-run] gambar {p}")) if a.dry_run else send_telegram_photo)
    srv = Server(sched, build_jobs(a, send, send_photo, paths.HOME, log=log), paths.HOME, log=log, dry=a.dry_run)
    announce = None if (a.no_announce or a.dry_run) else (lambda: send(announce_text(a, sched)))
    try:
        srv.serve(force=a.force, announce=announce, max_steps=a.steps)
    except KeyboardInterrupt:
        log("server dihentikan")
    except RuntimeError as e:
        raise SystemExit(str(e))


def cmd_data_export(a):
    from datetime import date
    from pathlib import Path

    from . import paths
    from .transfer import export_zip

    out = Path(a.file) if a.file else paths.HOME / f"signalbot-data-{date.today():%Y%m%d}.zip"
    names = export_zip(paths.HOME, out)
    print(f"Dieksport {len(names)} fail ke {out}: {', '.join(names) or '(tiada)'}")


def cmd_data_import(a):
    import os
    import tempfile
    import zipfile
    from pathlib import Path

    import requests

    from . import notify, paths
    from .transfer import import_zip

    if bool(a.file) == bool(a.from_telegram):
        raise SystemExit("Beri SATU sahaja: fail zip, atau --from-telegram.")
    try:
        if a.from_telegram:
            chat = os.environ.get("TELEGRAM_CHAT_ID")
            if not chat:
                raise SystemExit("Set TELEGRAM_CHAT_ID dahulu (lihat docs/termux.md, langkah token).")
            doc = notify.latest_document(chat)
            if not doc:
                raise SystemExit("Tiada fail signalbot-data-*.zip daripada chat anda dalam 24 jam lepas. Hantar zip itu ke chat BOT "
                                 "(bukan Saved Messages), kemudian cuba lagi.")
            print(f"Memuat turun {doc['name']} ({doc['size']} bait) dari Telegram ...")
            with tempfile.TemporaryDirectory() as td:
                src = Path(td) / "in.zip"
                notify.download_file(doc["file_id"], src)
                rep = import_zip(src, paths.HOME, overwrite=a.overwrite)
        else:
            rep = import_zip(a.file, paths.HOME, overwrite=a.overwrite)
    except requests.RequestException as e:
        raise SystemExit("Ralat Telegram: " + notify.redact(str(e)))
    except FileNotFoundError:
        raise SystemExit(f"Fail tidak dijumpai: {a.file}")
    except zipfile.BadZipFile:
        raise SystemExit(f"Bukan fail zip yang sah: {a.file or 'dari Telegram'}")
    print(f"Diimport: {', '.join(rep['imported']) or '(tiada)'}")
    if rep["skipped"]:
        print(f"Dilangkau (sudah wujud, guna --overwrite untuk timpa): {', '.join(rep['skipped'])}")
    if rep["rejected"]:
        print(f"DITOLAK (nama tak dikenali): {', '.join(rep['rejected'])}")


def cmd_telegram_test(a):
    send_telegram("signalbot connected. You will receive trade signals here.")
    print("Test message sent. Check your Telegram.")


def cmd_chatid(a):
    chats = find_chat_ids()
    if not chats:
        print("No chats found. Open your bot in Telegram, press Start / send any message, then run again.")
    for cid, name in chats:
        print(f"TELEGRAM_CHAT_ID={cid}   ({name})")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="signalbot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    def common(sp):
        sp.add_argument("--interval", default="1h")
        sp.add_argument("--thr", type=float, default=0.45, help="min P(direction)")
        sp.add_argument("--margin", type=float, default=0.10,
                        help="min P(direction)-P(opposite); main trade filter")
        sp.add_argument("--tp-mult", type=float, default=1.5)
        sp.add_argument("--horizon", type=int, default=None,
                        help="max bars per trade (default per interval)")
        sp.add_argument("--cost-bps", type=float, default=None, help="round-trip cost in bps")
        sp.add_argument("--funding", action="store_true", help="crypto: add funding-rate features")

    def gates(sp):
        sp.add_argument("--no-sop", action="store_true", help="disable the SOP rule checklist")
        sp.add_argument("--no-health-gate", action="store_true",
                        help="send signals even if the backtest shows no edge (NOT recommended)")

    for name, fn in (("fetch", cmd_fetch), ("backtest", cmd_backtest), ("signal", cmd_signal)):
        sp = sub.add_parser(name)
        sp.add_argument("symbol", help="e.g. BTCUSDT, ETHUSDT, EURUSD, GBPUSD, USDJPY")
        common(sp)
        if name == "backtest":
            sp.add_argument("--refresh", action="store_true", help="update data (new bars only)")
            sp.add_argument("--no-sop", action="store_true", help="disable the SOP rule checklist")
        if name == "signal":
            sp.add_argument("--notify", action="store_true", help="send via Telegram")
            gates(sp)
        sp.set_defaults(fn=fn)

    sp = sub.add_parser("watch", help="check at every bar close and push new signals to Telegram")
    sp.add_argument("symbols", nargs="+", help="e.g. BTCUSDT ETHUSDT EURUSD")
    common(sp)
    gates(sp)
    sp.add_argument("--once", action="store_true", help="check once and exit (for cron)")
    sp.add_argument("--dry-run", action="store_true", help="print instead of sending to Telegram")
    sp.set_defaults(fn=cmd_watch)
    sp = sub.add_parser("health", help="show whether the strategy currently passes the health gate")
    sp.add_argument("symbol")
    common(sp)
    sp.add_argument("--refresh", action="store_true")
    sp.add_argument("--no-sop", action="store_true")
    sp.set_defaults(fn=cmd_health)
    sp = sub.add_parser("demo", help="send a clearly-labelled TEST signal to Telegram (not a real signal)")
    sp.add_argument("symbol", nargs="?", default="BTCUSDT")
    common(sp)
    sp.add_argument("--side", choices=["long", "short"], default="long")
    sp.add_argument("--dry-run", action="store_true", help="print only, do not send")
    sp.add_argument("--close", action="store_true", help="also send sample TP and SL messages (why + USD result)")
    sp.add_argument("--full", action="store_true", help="old detailed test message")
    sp.set_defaults(fn=cmd_demo)
    from .trend_cli import add_parser as _add_trend
    _add_trend(sub)
    sp = sub.add_parser("scalp", help="15m scalping signals to Telegram (UNVALIDATED: negative after fees)")
    sp.add_argument("symbols", nargs="*", default=["BTCUSDT"], help="crypto only; only BTCUSDT was tested")
    common(sp)
    sp.set_defaults(interval="15m", horizon=16, fn=cmd_scalp)   # settings used in the backtest
    sp.add_argument("--once", action="store_true", help="check once and exit (for Task Scheduler)")
    sp.add_argument("--dry-run", action="store_true", help="print instead of sending")
    sp.add_argument("--sop", action="store_true", help="require the SOP checklist (now ON by default)")
    sp.add_argument("--no-sop", action="store_true", help="disable the default SOP filter")
    sp.add_argument("--sop-doc", action="store_true",
                    help="require the SOP-document rules instead (higher-TF direction, no squeeze, trade hours)")
    sp.add_argument("--max-per-day", type=int, default=3, help="max messages per UTC day (default 3)")
    sp.add_argument("--cooldown", type=int, default=None, help="min bars between any two signals (default 4 on 15m)")
    sp.add_argument("--full-message", action="store_true", help="old detailed message instead of the short one")
    sp.add_argument("--fee-bps", type=float, default=8.0, help="round-trip fee used in the 'trade finished' message")
    sp = sub.add_parser("report", help="summary of the automatic paper-trade ledger")
    sp.add_argument("--mode", choices=["all", "auto", "momentum", "scalp", "trend", "ml"], default="all")
    sp.add_argument("--last", type=int, default=8, help="how many recent trades to list")
    sp.add_argument("--notify", action="store_true", help="also send the summary to Telegram")
    sp.add_argument("--daily", action="store_true", help="short daily summary (for Telegram)")
    sp.add_argument("--start", type=float, default=100.0, help="starting balance in USD")
    sp.add_argument("--margin-pct", type=float, default=0.10, help="share of the balance used as margin per trade")
    sp.add_argument("--risk-pct", type=float, default=0.02, help="balance lost if the stop is hit (sets the leverage)")
    sp.add_argument("--max-lev", type=float, default=100.0)
    sp.add_argument("--leverage", type=float, default=100.0,
                    help="leverage cap (auto-lowered so liquidation stays beyond the stop); 0 = size by --risk-pct")
    sp.add_argument("--fee-bps", type=float, default=10.0, help="round-trip fee on the notional")
    sp.set_defaults(fn=cmd_report)
    sp = sub.add_parser("auto", help="autopilot: gold Mon-Fri (market hours), chosen crypto pair on weekends")
    sp.add_argument("--once", action="store_true", help="check once and exit (for Task Scheduler)")
    sp.add_argument("--dry-run", action="store_true", help="print instead of sending; nothing is recorded")
    sp.add_argument("--pairs", type=int, default=2, help="how many weekend crypto pairs")
    sp.add_argument("--max-per-day", type=int, default=3)
    sp.add_argument("--gold-interval", choices=["1h", "15m"], default="1h", help="15m = gold scalping (needs a 15-minute task)")
    sp.add_argument("--stack", type=int, default=1, help="max same-direction entries open at once per instrument")
    sp.add_argument("--no-sop", action="store_true", help="disable the default SOP quality filter")
    sp.add_argument("--no-styles", action="store_true", help="do not run the rule-based styles (gold 4h momentum)")
    sp.add_argument("--cooldown", type=int, default=None, help="min bars between signals on the same pair (default 4 on 15m)")
    sp.set_defaults(fn=cmd_auto)
    from .learn_cli import add_parser as _add_learn
    _add_learn(sub)
    sp = sub.add_parser("gold-offset", help="make gold levels match your broker (broker price - futures price)")
    sp.add_argument("value", type=float, nargs="?", help="e.g. 7.7 ; omit to show the current value")
    sp.set_defaults(fn=cmd_gold_offset)
    sp = sub.add_parser("lot", help="gold position size in lots (e.g. 0.01) for messages and the simulated account")
    sp.add_argument("lot", type=float, nargs="?", help="lots per entry, e.g. 0.01 ; omit to show the current settings")
    sp.add_argument("--broker-leverage", type=float, help="your broker account leverage, e.g. 100 or 500")
    sp.add_argument("--cent", action=argparse.BooleanOptionalAction, default=None, help="cent account (a lot is worth 1/100)")
    sp.add_argument("--start", type=float, help="starting balance of the simulated account")
    sp.set_defaults(fn=cmd_lot)
    sp = sub.add_parser("where", help="show where the bot keeps its files")
    sp.add_argument("--home", action="store_true", help="print only the AI-trade folder")
    sp.set_defaults(fn=cmd_where)
    sp = sub.add_parser("data-folder", help="keep all AI-trade data in a folder you choose (market data in its 'server' subfolder)")
    sp.add_argument("path", help='e.g. "C:\\Users\\Lenovo\\OneDrive\\Desktop\\AI TEST RUN"')
    sp.add_argument("--server", help="put the market-data cache somewhere else (default: <path>\\server)")
    sp.add_argument("--no-move", action="store_true", help="do not move existing files")
    sp.set_defaults(fn=cmd_data_folder)
    sp = sub.add_parser("weekly-report", help="chart (PNG) + Excel of profit and loss, saved in the 'Laporan Mingguan' folder")
    sp.add_argument("--notify", action="store_true", help="also send the chart to Telegram")
    sp.add_argument("--demo", action="store_true", help="use invented sample trades (to preview the report)")
    sp.add_argument("--out", help="folder for the files (default: <AI-trade folder>\\Laporan Mingguan)")
    sp.set_defaults(fn=cmd_weekly_report)
    sp = sub.add_parser("server", help="run ALL jobs in one process (phone / VPS / laptop): autopilot, daily summary, weekly report")
    sp.add_argument("--gold-interval", choices=["1h", "15m"], default="1h", help="15m = gold scalping, checked every 15 minutes")
    sp.add_argument("--stack", type=int, default=1)
    sp.add_argument("--max-per-day", type=int, default=3)
    sp.add_argument("--no-sop", action="store_true", help="disable the default SOP quality filter")
    sp.add_argument("--no-styles", action="store_true", help="do not run the rule-based styles (gold 4h momentum)")
    sp.add_argument("--cooldown", type=int, default=None, help="min bars between signals on the same pair (default 4 on 15m)")
    sp.add_argument("--pairs", type=int, default=2, help="weekend crypto pairs")
    sp.add_argument("--daily-time", default="08:20", help="Malaysia time HH:MM")
    sp.add_argument("--weekly-day", default="sunday", choices=["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"])
    sp.add_argument("--weekly-time", default="21:00")
    sp.add_argument("--dry-run", action="store_true", help="log instead of sending; nothing is recorded")
    sp.add_argument("--no-announce", action="store_true", help="do not send the 'server started' Telegram message")
    sp.add_argument("--force", action="store_true", help="start even if the lock says another server is running")
    sp.add_argument("--steps", type=int, help=argparse.SUPPRESS)
    sp.set_defaults(fn=cmd_server)
    sp = sub.add_parser("data-export", help="zip the AI-trade data to move it to another machine")
    sp.add_argument("file", nargs="?")
    sp.set_defaults(fn=cmd_data_export)
    sp = sub.add_parser("data-import", help="import a zip made by data-export")
    sp.add_argument("file", nargs="?")
    sp.add_argument("--from-telegram", action="store_true",
                    help="fetch the newest signalbot-data-*.zip that YOUR chat sent to the bot in the last 24 hours")
    sp.add_argument("--overwrite", action="store_true")
    sp.set_defaults(fn=cmd_data_import)
    sub.add_parser("telegram-test", help="send a test message").set_defaults(fn=cmd_telegram_test)
    sub.add_parser("chatid", help="find your TELEGRAM_CHAT_ID").set_defaults(fn=cmd_chatid)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
