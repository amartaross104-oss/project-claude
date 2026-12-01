import json

import numpy as np
import pandas as pd

from signalbot import ledger, signals
from signalbot.config import Config
from signalbot.exits import PROFILES, shadow_pnls, simulate
from signalbot.learn import exit_effects, propose_exit, update_exit_playbook
from signalbot.learn_cli import exits_report, shadow_dataset
from signalbot.signals import Signal, check_once

H = pd.date_range("2026-12-07", periods=80, freq="h", tz="UTC")


def arr(rows):
    a = np.array(rows, float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


FLAT = (100.0, 100.2, 99.8, 100.0)


def sim(rows, side=1, tp=1.5, sl=1.5, be=None, horizon=6, atr=1.0, cost=0.0):
    o, h, l, c = arr(rows)
    return simulate(o, h, l, c, 0, side, atr, tp, sl, horizon, be, cost)


def test_simulate_tp_sl_gap_timeout_breakeven_and_fee_units():
    assert np.isclose(sim([FLAT, FLAT, (100, 101.7, 99.9, 101)]), 1.5)                # TP: +1.5 ATR
    assert np.isclose(sim([FLAT, FLAT, (100, 100.1, 98.4, 98.6)]), -1.5)              # SL: -1.5 ATR
    assert np.isclose(sim([FLAT, FLAT, (100, 102.0, 98.0, 100)]), -1.5)               # both in one bar -> SL first
    assert sim([FLAT, FLAT, FLAT, (97.0, 97.5, 96.0, 97.0)]) < -1.5                    # gap through the stop fills at the open
    assert np.isclose(sim([FLAT] * 8, horizon=6), 0.0)                                 # timeout at the close of bar t+horizon
    # fee is charged in ATR units: 10 bps of 100 = 0.1 price = 0.1 ATR when ATR = 1
    assert np.isclose(sim([FLAT, FLAT, (100, 101.7, 99.9, 101)], cost=0.001), 1.5 - 0.1)
    # break-even: rises 0.8 ATR, then falls back through the entry -> exit at 0 instead of -1.5
    rows = [FLAT, (100.0, 100.9, 99.9, 100.5), (100.5, 100.6, 99.0, 99.2)]
    assert np.isclose(sim(rows, be=0.75), 0.0) and np.isclose(sim(rows + [(99.2, 99.3, 97.9, 98.0)]), -1.5)
    assert np.isclose(sim([FLAT, FLAT, (100, 100.1, 98.4, 98.6)], side=1, tp=3.0, sl=1.0), -1.0)   # different profile, same path
    short = sim([FLAT, FLAT, (100, 100.1, 98.4, 98.6)], side=-1)                       # same candle is a winner for a short
    assert np.isclose(short, 1.5)


def test_shadow_pnls_waits_for_the_full_horizon_and_returns_all_profiles():
    rows = [FLAT] * 40
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=H[:40])
    df["volume"] = 1.0
    assert shadow_pnls(df, H[0], 1, 1.0, 24, 0.0) is not None
    assert shadow_pnls(df, H[20], 1, 1.0, 24, 0.0) is None                              # horizon not yet complete
    out = shadow_pnls(df, H[0], 1, 1.0, 24, 0.0)
    assert set(out) == set(PROFILES) and all(np.isclose(v, 0.0) for v in out.values())


def synth_shadow(n=600, seed=0, gain=0.05):
    rng = np.random.default_rng(seed)
    base = rng.normal(-0.1, 1.0, n)
    d = {"time": pd.date_range("2026-01-01", periods=n, freq="h"), "base": base}
    for name in PROFILES:
        if name != "base":
            d[name] = base + rng.normal(0, 0.3, n)               # same entries, noisy alternative exit, no real gain
    d["tp3_sl1.5"] = base + gain + rng.normal(0, 0.3, n)         # one genuinely better profile
    return pd.DataFrame(d)


def test_exit_learning_adopts_a_real_improvement_and_ignores_noise():
    prop, eff = propose_exit(synth_shadow(900, seed=1, gain=0.06))
    assert prop is not None and prop["profile"] == "tp3_sl1.5" and prop["tp"] == 3.0 and prop["sl"] == 1.5
    assert prop["hold_diff"] > 0 and prop["train_q"] <= 0.10
    wins = sum(propose_exit(synth_shadow(900, seed=s, gain=0.0))[0] is not None for s in range(20))
    assert wins <= 2                                                # noise rarely passes the guardrails
    assert propose_exit(synth_shadow(60, seed=2, gain=0.3))[0] is None   # too few signals: never adopt
    assert exit_effects(synth_shadow(300))["profile"].nunique() == len(PROFILES) - 1


def test_exit_playbook_adopt_retire_and_report(tmp_path):
    pb = {}
    out = update_exit_playbook(pb, "XAUUSD", synth_shadow(900, seed=3, gain=0.06), apply=False, now="t0")
    assert out["proposal"] and "exit" not in pb["XAUUSD"]                              # preview only
    update_exit_playbook(pb, "XAUUSD", synth_shadow(900, seed=3, gain=0.06), apply=True, now="t1")
    assert pb["XAUUSD"]["exit"]["profile"] == "tp3_sl1.5" and pb["XAUUSD"]["log"][-1]["change"] == "exit adopted"
    update_exit_playbook(pb, "XAUUSD", synth_shadow(900, seed=4, gain=0.0), apply=True, now="t2")
    assert "exit" not in pb["XAUUSD"] and pb["XAUUSD"]["log"][-1]["change"] == "exit retired"
    few = exits_report("XAUUSD", synth_shadow(40), apply=True, pb_path=tmp_path / "pb.json")
    assert "perlu sekurang-kurangnya" in few and not (tmp_path / "pb.json").exists()
    full = exits_report("XAUUSD", synth_shadow(900, seed=5, gain=0.06), apply=True, pb_path=tmp_path / "pb.json")
    assert "tp3_sl1.5" in full and "Profil aktif sekarang: tp3_sl1.5" in full
    full.encode("ascii")


def test_ledger_fills_shadow_profiles_once_the_horizon_passes(tmp_path):
    lp = tmp_path / "paper.csv"
    ctx = dict(side=1, atr=1.0, trend_4h=1, trend_1d=1, room_atr=3.0, rsi=50.0, stretch_atr=0.0, mom3=0.0, candle=0,
               squeeze=False, low_vol=False, high_vol=False, session="ny")
    ledger.add_signal(lp, "auto", "XAUUSD", "1h", H[0], 1, 100.0, 101.5, 98.5, 24, 99.75, 100.25, context=ctx)
    rows = [FLAT, FLAT, (100.0, 101.6, 99.9, 101.0)] + [FLAT] * 30
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=H[: len(rows)])
    df["volume"] = 1.0
    ledger.update(lp, "XAUUSD", "1h", df.iloc[:10], modes=["auto"])                    # trade closed, horizon not complete
    led = ledger.load(lp)
    assert led.loc[0, "status"] == "tp" and pd.isna(led.loc[0, "shadow"])
    ledger.update(lp, "XAUUSD", "1h", df, modes=["auto"])                              # now the horizon has passed
    led = ledger.load(lp)
    sh = json.loads(led.loc[0, "shadow"])
    assert set(sh) == set(PROFILES) and sh["base"] > 1.4 and sh["tp3_sl1.5"] < sh["base"]   # a 1.6 high: base TP hit, 3 ATR TP not
    assert len(shadow_dataset(led, "XAUUSD")) == 1


def test_learned_exit_changes_signal_distances_and_message(tmp_path, monkeypatch):
    seen = {}

    def fake_compute(cfg, **kw):
        seen["tp"], seen["sl"] = cfg.exit_tp, cfg.exit_sl
        return Signal("XAUUSD", "1h", H[10], 1, 3650.0, 3650.0 + 3.0 * 13, 3650.0 - 1.5 * 13, (0.2, 0.05, 0.75), 24, 0.01,
                      atr=13.0, style="simple")

    monkeypatch.setattr(signals, "compute_signal", fake_compute)
    pbf = tmp_path / "pb.json"
    pbf.write_text(json.dumps({"XAUUSD": {"rules": [], "log": [], "exit": {"profile": "tp3_sl1.5", "tp": 3.0, "sl": 1.5}}}))
    sent = []
    check_once([Config(symbol="XAUUSD", interval="1h")], sent.append, tmp_path / "s.json", log=lambda *_: None,
               playbook_path=pbf, style="simple")
    assert seen == {"tp": 3.0, "sl": 1.5}
    assert "TP: harga masuk + 39.0" in sent[0] and "SL: harga masuk - 19.5" in sent[0]      # separate TP / SL distances
    assert "Profil TP/SL dipelajari: tp3_sl1.5" in sent[0]
    sent.clear()
    check_once([Config(symbol="XAUUSD", interval="1h")], sent.append, tmp_path / "s2.json", log=lambda *_: None,
               playbook_path=tmp_path / "missing.json", style="simple")
    assert seen == {"tp": None, "sl": None} and "Profil TP/SL dipelajari" not in sent[0]   # no playbook -> defaults
