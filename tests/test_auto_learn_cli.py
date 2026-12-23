import json

import numpy as np
import pandas as pd

from signalbot import auto, ledger, signals
from signalbot.learn import load_playbook
from signalbot.learn_cli import MIN_TRADES_TO_LEARN, ledger_dataset, learn_report
from signalbot.signals import Signal
from signalbot.why import TAG_ORDER
from tests.test_why_learn import synthetic_trades

H = pd.date_range("2026-12-07", periods=60, freq="h", tz="UTC")
FLAT = (100.0, 100.2, 99.8, 100.0)
CTX = dict(side=1, atr=1.0, rsi=55.0, trend_4h=1, trend_1d=1, room_atr=3.0, stretch_atr=0.2, mom3=0.8, mom12=0.5, candle=0,
           squeeze=False, low_vol=False, high_vol=True, hour=9, dow=0, session="london", margin=0.3)


def bars(rows):
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=H[: len(rows)])
    df["volume"] = 1.0
    return df


def gold_signal():
    return Signal("XAUUSD", "1h", H[10], 1, 3650.0, 3670.0, 3630.0, (0.2, 0.05, 0.75), 24, 0.01, atr=13.0,
                  context=dict(CTX, atr=13.0), style="simple", label="EKSPLORASI: x")


def test_gold_message_shows_actual_levels_with_distances_and_context(monkeypatch, tmp_path):
    from signalbot import settings

    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.delenv("SIGNALBOT_GOLD_OFFSET", raising=False)
    m = gold_signal().message()
    assert m.startswith("LONG XAUUSD 1h\nEntry: 3650.0 (zon masuk 3646.8 - 3653.2)")
    assert "TP: 3670.0 (+20.0)" in m and "SL: 3630.0 (-20.0)" in m and "Nota: harga futures (GC=F)" in m
    assert "Konteks: sealiran trend 4 jam; sealiran trend harian; ruang luas (3.0 ATR)" in m
    m.encode("ascii")
    short = gold_signal()
    short.side, short.tp, short.sl = -1, 3630.0, 3670.0
    assert "TP: 3630.0 (-20.0)" in short.message() and "SL: 3670.0 (+20.0)" in short.message()
    settings.set_gold_offset(7.7)                          # broker price is 7.7 above futures: levels shift, distances do not
    shifted = gold_signal().message()
    assert "Entry: 3657.7" in shifted and "TP: 3677.7 (+20.0)" in shifted and "SL: 3637.7 (-20.0)" in shifted
    assert "Nota: paras sudah dilaraskan +7.7 ke harga broker anda." in shifted
    monkeypatch.setenv("SIGNALBOT_GOLD_OFFSET", "-3")      # the environment variable overrides the file
    assert "Entry: 3647.0" in gold_signal().message()


def test_run_auto_routes_by_plan_and_closes_trades_on_other_instruments(tmp_path, monkeypatch):
    lp, sp = tmp_path / "paper.csv", tmp_path / "state.json"
    called = []
    monkeypatch.setattr(signals, "compute_signal", lambda cfg, **kw: (called.append(cfg.symbol), gold_signal())[1])
    monkeypatch.setattr(signals.data_mod, "load", lambda *a, **k: bars([FLAT, FLAT, (100.0, 101.6, 99.9, 101.0)]))
    # an open weekend crypto trade that the gold plan does not cover; it must still be resolved
    ledger.add_signal(lp, "auto", "BTCUSDT", "1h", H[0], 1, 100.0, 101.5, 98.5, 24, 99.75, 100.25, context=CTX)
    sent = []
    plan = auto.run_auto(H[11], sent.append, lambda *_: None, ledger_path=lp, state_path=sp, styles=False,
                         plan_fn=lambda now, k: {"market": "gold", "symbols": ["XAUUSD"]})
    assert plan["market"] == "gold" and called == ["XAUUSD"]
    led = ledger.load(lp)
    assert set(led["symbol"]) == {"BTCUSDT", "XAUUSD"}
    btc = led[led["symbol"] == "BTCUSDT"].iloc[0]
    assert btc["status"] == "tp" and "TP kena." in btc["why"] and "sealiran trend 4 jam" in btc["why"]
    closes = [m for m in sent if m.startswith("TP KENA")]
    assert len(closes) == 1 and "Sebab: TP kena." in closes[0]
    assert any(m.startswith("LONG XAUUSD 1h") for m in sent)                  # and the new gold signal went out
    gold = led[led["symbol"] == "XAUUSD"].iloc[0]
    assert json.loads(gold["context"])["trend_4h"] == 1                        # context stored for later learning


def test_dry_run_auto_writes_nothing(tmp_path, monkeypatch):
    lp = tmp_path / "paper.csv"
    monkeypatch.setattr(signals, "compute_signal", lambda cfg, **kw: gold_signal())
    auto.run_auto(H[11], lambda m: None, lambda *_: None, persist=False, ledger_path=lp, state_path=tmp_path / "s.json", styles=False,
                  plan_fn=lambda now, k: {"market": "gold", "symbols": ["XAUUSD"]})
    assert not lp.exists()


def test_sl_trade_gets_a_why_with_risk_factors(tmp_path):
    lp = tmp_path / "paper.csv"
    bad = dict(CTX, trend_4h=-1, room_atr=0.5)
    ledger.add_signal(lp, "auto", "XAUUSD", "1h", H[0], 1, 100.0, 101.5, 98.5, 24, 99.75, 100.25, context=bad)
    df = bars([FLAT, FLAT, (100.0, 100.1, 98.0, 98.2)])
    done = ledger.update(lp, "XAUUSD", "1h", df, modes=["auto"])
    why = done[0]["why"]
    assert why.startswith("SL kena.") and "melawan trend 4 jam" in why and "dekat rintangan" in why
    assert float(done[0]["mae_r"]) >= 1.0 and float(done[0]["mfe_r"]) < 0.3


def test_ledger_dataset_and_learn_report(tmp_path):
    rows = []
    for k in range(10):
        r = {c: np.nan for c in ledger.COLUMNS}
        r.update(id=f"x{k}", mode="auto", symbol="XAUUSD", interval="1h", side=1, signal_time=H[k].isoformat(),
                 status="tp" if k % 2 else "sl", gross_r=1.0 if k % 2 else -1.0, stop_frac=0.005, context=json.dumps(CTX))
        rows.append(r)
    led = pd.DataFrame(rows, columns=ledger.COLUMNS)
    ds = ledger_dataset(led, "XAUUSD")
    assert len(ds) == 10 and set(TAG_ORDER) <= set(ds.columns) and ds["with_4h"].all()
    assert np.isclose(ds["r"].iloc[1], 1.0 - 0.0003 / 0.005)                  # fee 3 bps on a 0.5% stop
    txt = learn_report("XAUUSD", ds, apply=True, pb_path=tmp_path / "pb.json", source="paper")
    assert f"Perlu sekurang-kurangnya {MIN_TRADES_TO_LEARN}" in txt and not (tmp_path / "pb.json").exists()

    big = synthetic_trades(900, seed=4, real_effect=True)
    txt = learn_report("XAUUSD", big, apply=False, pb_path=tmp_path / "pb2.json", source="uji")
    assert "against_4h" in txt and "pratonton sahaja" in txt and not (tmp_path / "pb2.json").exists()
    txt = learn_report("XAUUSD", big, apply=True, pb_path=tmp_path / "pb2.json", source="uji")
    pb = load_playbook(tmp_path / "pb2.json")
    assert [r["tag"] for r in pb["XAUUSD"]["rules"]] == ["against_4h"] and "Peraturan aktif" in txt
    txt.encode("ascii")


def test_learned_rule_blocks_a_signal(monkeypatch):
    from signalbot.config import Config
    from signalbot.learn import apply_rules
    from signalbot.why import tags_from

    rules = [dict(tag="against_4h", action="block")]
    assert apply_rules(rules, tags_from(dict(CTX, trend_4h=-1))) == ["against_4h"]
    assert apply_rules(rules, tags_from(CTX)) == []


def test_close_message_shows_gold_prices_with_the_broker_offset(monkeypatch, tmp_path):
    from signalbot import ledger, settings

    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.delenv("SIGNALBOT_GOLD_OFFSET", raising=False)
    row = pd.Series(dict(side=-1, symbol="XAUUSD", interval="1h", mode="auto", status="sl", fill=3659.0, exit_price=3689.6,
                         bars=6, gross_r=-1.0, stop_frac=0.0083, why=""))
    assert "Entry 3659 -> Keluar 3689.6" in ledger.close_message(row, 3.0)
    settings.set_gold_offset(10.0)
    assert "Entry 3669 -> Keluar 3699.6" in ledger.close_message(row, 3.0)
    crypto = row.copy()
    crypto["symbol"] = "DOGEUSDT"
    assert "Entry 3659 -> Keluar 3689.6" in ledger.close_message(crypto, 20.0)          # only gold is shifted
