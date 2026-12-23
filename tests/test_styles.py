import numpy as np
import pandas as pd
import pytest

from signalbot.styles import STYLES, asia_breakout, mean_reversion, momentum


def walk(n=2500, freq="15min", seed=3):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.standard_t(4, n) * 0.002))
    o = np.r_[c[0], c[:-1]]
    w = np.abs(rng.normal(0, 0.001, n)) * c
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + w, "low": np.minimum(o, c) - w, "close": c, "volume": 1.0},
                        index=pd.date_range("2026-01-05", periods=n, freq=freq, tz="UTC"))


@pytest.mark.parametrize("name", STYLES)
def test_styles_are_causal(name):
    """Cutting the future off (at any time of day) must not change a past signal."""
    df = walk()
    full = STYLES[name](df)
    assert (full == 1).any() and (full == -1).any()
    for cut in range(1200, 2500, 37):
        assert np.array_equal(STYLES[name](df.iloc[:cut]), full[:cut]), cut


def day(closes_after_asia, n_days=1):
    idx = pd.date_range("2026-01-05", periods=24, freq="1h", tz="UTC")
    c = np.full(24, 100.0)
    for h, v in closes_after_asia.items():
        c[h] = v
    return pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1.0}, index=idx)


def test_asia_breakout_direction_window_and_once_a_day():
    s = asia_breakout(day({8: 102, 9: 100, 10: 103, 11: 97}))
    assert s[8] == 1 and np.count_nonzero(s) == 1          # only the first break of the day
    assert asia_breakout(day({7: 98}))[7] == -1
    assert not asia_breakout(day({12: 105, 15: 90})).any()  # outside 07:00-12:00
    assert not asia_breakout(day({3: 110, 8: 105})).any()   # inside the (wide) Asian range


def test_mean_reversion_fades_and_momentum_follows():
    c = np.r_[100 + np.sin(np.arange(260)) * 0.2 + np.arange(260) * 0.01, 110, 112]
    df = pd.DataFrame({"open": c, "high": c + .1, "low": c - .1, "close": c, "volume": 1.0},
                      index=pd.date_range("2026-01-05", periods=len(c), freq="1h", tz="UTC"))
    assert mean_reversion(df)[260] == -1 and momentum(df)[260] == 1
    assert mean_reversion(df)[261] == 0 and momentum(df)[261] == 0   # still true = same event, not a new signal


# ------------------------------------------------------------------------------------------ live use in the autopilot
GOLD_PLAN = lambda now, k: {"market": "gold", "symbols": ["XAUUSD"]}


def breakout_4h(extra=()):
    """Slow uptrend, then a new 20-bar high on the last bar (a momentum LONG); `extra` closes come after it."""
    c = np.r_[3000 + np.arange(255) * 1.0 + np.sin(np.arange(255)) * 12, [3235] * 5, 3300, list(extra)]
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 4, "low": np.minimum(o, c) - 4, "close": c, "volume": 1.0},
                        index=pd.date_range("2026-10-05", periods=len(c), freq="4h", tz="UTC"))


@pytest.fixture
def live(monkeypatch, tmp_path):
    from signalbot import auto, settings

    monkeypatch.setattr(settings, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(auto, "check_once", lambda *a, **k: None)         # the ML signal is not under test here
    sent, logs, lp = [], [], tmp_path / "paper.csv"

    def run(df, minutes_after_close=1, **kw):
        monkeypatch.setattr(auto.data_mod, "load", lambda *a, **k: df)
        now = df.index[-1] + pd.Timedelta(hours=4, minutes=minutes_after_close)
        kw.setdefault("plan_fn", GOLD_PLAN)
        auto.run_auto(now, sent.append, logs.append, ledger_path=lp, state_path=tmp_path / "s.json", **kw)
    return run, sent, logs, lp


def test_style_signal_is_sent_once_with_its_own_tag_and_closed_later(live):
    from signalbot import ledger
    from signalbot.learn_cli import ledger_dataset, shadow_dataset

    run, sent, logs, lp = live
    for m in (1, 16, 31, 46):                                             # the server checks every 15 minutes
        run(breakout_4h(), m)
    assert len(sent) == 1 and sent[0].startswith("LONG XAUUSD 4h") and "EKSPLORASI (gaya momentum 4h)" in sent[0]
    sent[0].encode("ascii")
    row = ledger.load(lp).iloc[0]
    assert (row["mode"], row["status"], row["horizon"]) == ("momentum", "open", 12)
    run(breakout_4h([3301, 3400]))                                        # TP reached; still a new high, but no second signal
    led = ledger.load(lp)
    assert led.iloc[0]["status"] == "tp" and any(m.startswith("TP KENA: LONG XAUUSD 4h (momentum)") for m in sent)
    assert ledger_dataset(led, "XAUUSD").empty and shadow_dataset(led, "XAUUSD").empty   # never teaches the ML signals


def test_style_stays_quiet_when_stale_off_or_market_closed(live):
    run, sent, logs, lp = live
    run(breakout_4h(), minutes_after_close=90)
    run(breakout_4h(), styles=False)
    run(breakout_4h(), plan_fn=lambda now, k: {"market": "crypto", "symbols": ["BTCUSDT"]})
    assert not sent and not lp.exists()
    run(breakout_4h(), persist=False)                                     # dry run: shown, not recorded
    assert len(sent) == 1 and not lp.exists()


def test_a_failing_style_does_not_stop_the_autopilot(live, monkeypatch):
    from signalbot import auto

    run, sent, logs, lp = live
    monkeypatch.setattr(auto, "check_style", lambda *a, **k: 1 / 0)
    run(breakout_4h())
    assert any("[error] momentum XAUUSD" in m for m in logs)
