import numpy as np
import pandas as pd

from signalbot.context import context_frame, context_for
from signalbot.learn import apply_rules, bh_adjust, propose, tag_effects, update_playbook
from signalbot.why import TAG_ORDER, explain, path_stats, tags_from
from tests.test_signalbot import synth


def test_context_is_causal():
    df = synth(900, seed=7)
    full = context_frame(df, "1h")
    for k in (500, 800):
        part = context_frame(df.iloc[: k + 1], "1h")
        a, b = full.iloc[k], part.iloc[k]
        for col in full.columns:
            assert (a[col] == b[col]) or (pd.isna(a[col]) and pd.isna(b[col])), (col, k)


def test_context_direction_and_tags():
    f = pd.DataFrame({"atr": [2.0], "rsi": [75.0], "room_up": [0.6], "room_dn": [4.0], "stretch": [2.0], "mom3": [1.0],
                      "mom12": [1.0], "candle": [1], "squeeze": [False], "low_vol": [False], "high_vol": [True],
                      "hour": [9], "dow": [1], "trend_4h": [-1], "trend_1d": [1]})
    long_ = tags_from(context_for(f, 0, 1))
    assert long_["against_4h"] and long_["with_1d"] and long_["room_small"] and long_["extended"] and long_["rsi_stretched"]
    assert long_["mom_with"] and long_["candle_with"] and long_["sess_london"] and not long_["with_4h"]
    short = tags_from(context_for(f, 0, -1))                     # same bar, opposite direction flips alignment
    assert short["with_4h"] and short["against_1d"] and short["room_big"] and short["mom_against"]
    assert set(long_) == set(TAG_ORDER)


def test_path_stats_and_explanations():
    idx = pd.date_range("2026-01-01", periods=6, freq="h", tz="UTC")
    df = pd.DataFrame({"open": [100] * 6, "high": [100.2, 100.3, 99.9, 100.1, 99.8, 99.6],
                       "low": [99.8, 99.7, 98.0, 99.0, 98.4, 98.0], "close": [100] * 6, "volume": 1.0}, index=idx)
    p = path_stats(df, 1, 4, 1, 100.0, 1.5, 1.0)                 # long, risk 1.5
    assert np.isclose(p["mfe_r"], 0.3 / 1.5) and np.isclose(p["mae_r"], 2.0 / 1.5) and p["bars"] == 4
    ctx = dict(side=1, trend_4h=-1, trend_1d=-1, room_atr=0.5, stretch_atr=0.0, mom3=0.0, candle=0, rsi=50.0,
               squeeze=False, low_vol=False, high_vol=False, session="ny")
    txt = explain("sl", ctx, dict(mfe_r=0.1, mae_r=1.0, bars=2, exit_range_atr=1.0))
    assert txt.startswith("SL kena.") and "melawan trend 4 jam" in txt and "arah salah dari awal" in txt
    good = explain("tp", dict(ctx, trend_4h=1, trend_1d=1, room_atr=3.0), dict(mfe_r=1.0, mae_r=0.1, bars=2))
    assert good.startswith("TP kena.") and "sealiran trend 4 jam" in good and "ruang luas" in good
    near = explain("sl", ctx, dict(mfe_r=0.9, mae_r=1.0, bars=5, exit_range_atr=1.0))
    assert "TP mungkin terlalu jauh" in near
    nothing = explain("sl", dict(ctx, trend_4h=0, trend_1d=0, room_atr=2.0), dict(mfe_r=0.3, mae_r=1.0, bars=6))
    assert "tiada faktor konteks menonjol" in nothing
    for t in (txt, good, near, nothing):
        t.encode("ascii")


def synthetic_trades(n=600, seed=0, real_effect=True):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({t: rng.random(n) < 0.3 for t in TAG_ORDER})
    r = rng.normal(0.0, 1.0, n)
    if real_effect:
        r = r - 0.6 * d["against_4h"].to_numpy()                  # a genuinely bad condition
    d["r"], d["time"] = r, pd.date_range("2025-01-01", periods=n, freq="h")
    return d


def test_bh_adjust_monotone_and_bounded():
    q = bh_adjust(np.array([0.001, 0.01, 0.2, np.nan, 0.5]))
    assert np.isnan(q[3]) and (q[~np.isnan(q)] <= 1).all() and q[0] <= q[1] <= q[2] <= q[4]


def test_learning_finds_real_effect_and_ignores_noise():
    d = synthetic_trades(900, seed=1, real_effect=True)
    rules, eff = propose(d)
    assert [r["tag"] for r in rules] == ["against_4h"]
    assert rules[0]["train_diff"] < -0.15 and rules[0]["holdout_p"] <= 0.2
    noise_rules = [propose(synthetic_trades(900, seed=s, real_effect=False))[0] for s in range(15)]
    assert sum(len(r) for r in noise_rules) <= 1                 # pure noise almost never creates a rule (guardrails)
    assert tag_effects(d.iloc[:20]).empty                         # too few trades -> no conclusions


def test_playbook_apply_log_and_retire():
    d = synthetic_trades(900, seed=2, real_effect=True)
    pb = {}
    out = update_playbook(pb, "XAUUSD", d, apply=False, now="t0")
    assert pb["XAUUSD"]["rules"] == [] and out["candidates"]                # report only until applied
    update_playbook(pb, "XAUUSD", d, apply=True, now="t1")
    assert [r["tag"] for r in pb["XAUUSD"]["rules"]] == ["against_4h"]
    assert pb["XAUUSD"]["log"][0]["change"] == "added"
    assert apply_rules(pb["XAUUSD"]["rules"], {"against_4h": True}) == ["against_4h"]
    assert apply_rules(pb["XAUUSD"]["rules"], {"against_4h": False}) == []
    update_playbook(pb, "XAUUSD", synthetic_trades(900, seed=3, real_effect=False), apply=True, now="t2")
    assert pb["XAUUSD"]["rules"] == [] and pb["XAUUSD"]["log"][-1]["change"] == "retired"
