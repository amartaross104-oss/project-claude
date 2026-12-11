import pandas as pd
import pytest

from signalbot import notify, signals
from signalbot.config import Config
from signalbot.signals import Signal, check_once, next_run, should_send


def sig(side=1, bar="2026-01-01 00:00", interval="4h", symbol="BTCUSDT"):
    return Signal(symbol, interval, pd.Timestamp(bar, tz="UTC"), side, 100.0,
                  101.0 if side else None, 99.0 if side else None, (0.2, 0.05, 0.75), 12, 0.01)


def test_message_contains_levels_and_disclaimer():
    m = sig(1).message()
    assert "LONG BTCUSDT" in m and "TP 101" in m and "SL 99" in m and "not financial advice" in m
    assert "SHORT" in sig(-1).message()


def test_dedupe_rules(tmp_path):
    path = tmp_path / "s.json"
    s1 = sig(1, "2026-01-01 00:00")
    assert should_send(s1, {})
    signals.record(s1, {}, path)
    state = signals._load_state(path)
    assert not should_send(sig(1, "2026-01-01 00:00"), state)   # same bar
    assert not should_send(sig(1, "2026-01-01 04:00"), state)   # same side, trade still open
    assert should_send(sig(-1, "2026-01-01 04:00"), state)      # opposite side
    assert should_send(sig(1, "2026-01-03 00:00"), state)       # 12 bars (2 days) later
    assert not should_send(sig(0, "2026-01-01 04:00"), state)   # no signal


def test_check_once_sends_once_and_dry_run_does_not_persist(tmp_path, monkeypatch):
    monkeypatch.setattr(signals, "compute_signal", lambda cfg, **kw: sig(1))
    sent, path = [], tmp_path / "s.json"
    check_once([Config(interval="4h")], sent.append, path, log=lambda *_: None, persist=False)
    check_once([Config(interval="4h")], sent.append, path, log=lambda *_: None, persist=False)
    assert len(sent) == 2 and not path.exists()                 # dry-run: nothing remembered
    sent.clear()
    for _ in range(2):
        check_once([Config(interval="4h")], sent.append, path, log=lambda *_: None)
    assert len(sent) == 1


def test_check_once_survives_errors(monkeypatch, tmp_path):
    def boom(cfg, **kw):
        raise RuntimeError("network down")
    monkeypatch.setattr(signals, "compute_signal", boom)
    logs = []
    check_once([Config(interval="4h")], lambda m: None, tmp_path / "s.json", log=logs.append)
    assert "network down" in logs[0]


def test_next_run_is_after_bar_close():
    t = pd.Timestamp("2026-01-01 05:10", tz="UTC").timestamp()
    assert next_run(t, "4h", 60) == pd.Timestamp("2026-01-01 08:01", tz="UTC").timestamp()


def test_telegram_requires_env(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    with pytest.raises(RuntimeError):
        notify.send_telegram("x")


def test_telegram_send_payload(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "TOKEN")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123")
    calls = []

    class R:
        def raise_for_status(self): pass

    monkeypatch.setattr(notify.requests, "post", lambda url, json, timeout: calls.append((url, json)) or R())
    notify.send_telegram("hello")
    assert calls == [("https://api.telegram.org/botTOKEN/sendMessage", {"chat_id": "123", "text": "hello"})]


def test_daily_cap_label_and_counter(tmp_path, monkeypatch):
    seq = iter([sig(1, "2026-01-01 00:00", "15m"), sig(-1, "2026-01-01 04:00", "15m"),
                sig(1, "2026-01-01 08:00", "15m"), sig(-1, "2026-01-02 00:00", "15m")])
    monkeypatch.setattr(signals, "compute_signal", lambda cfg, **kw: next(seq))
    sent, path = [], tmp_path / "s.json"
    for _ in range(4):
        check_once([Config(interval="15m")], sent.append, path, log=lambda *_: None,
                   max_per_day=2, label="WARN LINE")
    assert len(sent) == 3                                    # 3rd signal on day 1 is capped, day 2 resets
    assert sent[0].startswith("WARN LINE\n") and sent[0].endswith("Signal 1/2 today (UTC)")
    assert sent[1].endswith("Signal 2/2 today (UTC)") and sent[2].endswith("Signal 1/2 today (UTC)")


def test_message_without_label_unchanged():
    assert not sig(1).message().startswith("WARN") and "Signal " not in sig(1).message()


def test_simple_message_has_entry_zone_tp_sl_and_is_ascii():
    s = sig(1, "2026-01-01 00:00", "15m")
    s.close, s.tp, s.sl, s.atr, s.horizon = 100.0, 101.5, 98.5, 1.0, 16
    s.style, s.label, s.footer = "simple", "UNVALIDATED: x", "Signal 1/6 today (UTC)"
    m = s.message()
    assert m.splitlines() == ["LONG BTCUSDT 15m", "Entry: 100", "Julat masuk: 99.75 - 100.25", "TP: 101.5",
                              "SL: 98.5", "Tamat: 16 bar (4 jam)", "UNVALIDATED: x", "Signal 1/6 today (UTC)"]
    m.encode("ascii")                                    # must not crash cp1252/ascii log redirects
    short = sig(-1, "2026-01-01 00:00", "15m")
    short.close, short.tp, short.sl, short.atr, short.horizon, short.style = 100.0, 98.5, 101.5, 1.0, 4, "simple"
    assert short.message().startswith("SHORT BTCUSDT 15m") and "Tamat: 4 bar (60 minit)" not in short.message() \
        and "Tamat: 4 bar (1 jam)" in short.message()
    s.side = 0                                            # no-trade messages keep the detailed format
    assert "NO TRADE" in s.message()


def test_dry_run_previews_even_if_bar_already_sent(tmp_path, monkeypatch):
    monkeypatch.setattr(signals, "compute_signal", lambda cfg, **kw: sig(1))
    path, sent, logs = tmp_path / "s.json", [], []
    check_once([Config(interval="4h")], sent.append, path, log=lambda *a: None)          # real send, remembered
    assert len(sent) == 1
    check_once([Config(interval="4h")], sent.append, path, log=lambda *a: None)          # duplicate: skipped
    assert len(sent) == 1
    check_once([Config(interval="4h")], sent.append, path, log=logs.append, persist=False)  # preview: shown
    assert len(sent) == 2 and any("preview" in str(x) for x in logs)
    assert signals._load_state(path)["BTCUSDT_4h"]["bar"] == sig(1).bar_time.isoformat()   # state untouched


def test_demo_messages_match_the_real_formats():
    from signalbot.cli import demo_close_text, demo_signal_text
    from tests.test_signalbot import synth

    df = synth(1200, seed=3)
    gold = Config(symbol="XAUUSD", interval="1h")
    sig = demo_signal_text(gold, df, 1)
    sig.encode("ascii")
    assert sig.startswith("LONG XAUUSD 1h\nEntry: ") and "TP: " in sig and "UJIAN: BUKAN signal sebenar" in sig
    crypto = demo_signal_text(Config(symbol="DOGEUSDT", interval="1h"), df, -1)
    assert crypto.startswith("SHORT DOGEUSDT 1h") and "Julat masuk:" in crypto and "Tamat: 24 bar" in crypto
    tp = demo_close_text(gold, df, 1, "tp")
    sl = demo_close_text(gold, df, 1, "sl")
    for m in (tp, sl):
        m.encode("ascii")
        assert m.startswith("UJIAN (contoh format") and "Sebab: " in m and "Akaun simulasi: 0.01 lot (margin $" in m
    assert "TP KENA" in tp and "UNTUNG" in tp and "SL KENA" in sl and "RUGI" in sl


def test_stacking_allows_more_same_direction_entries_up_to_the_limit():
    from signalbot.signals import record, should_send

    first = sig(1, "2026-01-01 00:00", "15m")
    state = {}
    state[f"{first.symbol}_{first.interval}"] = {"bar": first.bar_time.isoformat(), "bar_ms": first.bar_time.value // 1_000_000, "side": 1}
    nxt = sig(1, "2026-01-01 00:15", "15m")                          # next bar, same side, well inside the horizon
    assert not should_send(nxt, state)                                  # default: no stacking
    assert not should_send(nxt, state, open_same_side=1, max_stack=1)
    assert should_send(nxt, state, open_same_side=1, max_stack=3)       # one open, up to three allowed
    assert not should_send(nxt, state, open_same_side=3, max_stack=3)   # limit reached
    assert not should_send(sig(1, "2026-01-01 00:00", "15m"), state, open_same_side=0, max_stack=3)   # same bar never twice
    opposite = sig(-1, "2026-01-01 00:15", "15m")
    assert should_send(opposite, state, open_same_side=3, max_stack=3)  # a reversal is always allowed


def test_count_open_and_auto_scalping_config(tmp_path, monkeypatch):
    from signalbot import auto, ledger

    lp = tmp_path / "paper.csv"
    t = pd.Timestamp("2026-01-05 10:00", tz="UTC")
    for k in range(3):
        ledger.add_signal(lp, "auto", "XAUUSD", "15m", t + pd.Timedelta(minutes=15 * k), 1, 100.0, 101.5, 98.5, 16, 99.75, 100.25)
    ledger.add_signal(lp, "auto", "XAUUSD", "15m", t + pd.Timedelta(minutes=60), -1, 100.0, 98.5, 101.5, 16, 99.75, 100.25)
    assert ledger.count_open(lp, "XAUUSD", "15m", 1) == 3 and ledger.count_open(lp, "XAUUSD", "15m", -1) == 1
    assert ledger.count_open(lp, "BTCUSDT", "15m", 1) == 0

    seen = []
    monkeypatch.setattr(signals, "compute_signal", lambda cfg, **kw: (seen.append((cfg.symbol, cfg.interval, cfg.horizon)), sig(0))[1])
    monkeypatch.setattr(signals.data_mod, "load", lambda *a, **k: pd.DataFrame(columns=["open", "high", "low", "close", "volume"]))
    auto.run_auto(t, lambda m: None, lambda *_: None, persist=False, ledger_path=lp, state_path=tmp_path / "s.json",
                  plan_fn=lambda now, k: {"market": "gold", "symbols": ["XAUUSD"]}, gold_interval="15m")
    assert seen == [("XAUUSD", "15m", 16)]                              # gold scalping: 15m bars, 4 hour horizon
    seen.clear()
    auto.run_auto(t, lambda m: None, lambda *_: None, persist=False, ledger_path=lp, state_path=tmp_path / "s.json",
                  plan_fn=lambda now, k: {"market": "crypto", "symbols": ["DOGEUSDT"]}, gold_interval="15m")
    assert seen == [("DOGEUSDT", "1h", 24)]                             # weekend crypto keeps the hourly setting


def test_gold_15m_data_is_allowed_but_forex_15m_is_not(monkeypatch):
    import pytest

    from signalbot import data

    with pytest.raises(ValueError):
        data.fetch_yahoo("EURUSD", "15m")
    calls = {}

    class R:
        def raise_for_status(self): pass

        def json(self):
            return {"chart": {"result": [{"timestamp": [1_800_000_000, 1_800_000_900],
                                          "indicators": {"quote": [{"open": [1, 2], "high": [2, 3], "low": [1, 1],
                                                                    "close": [2, 3], "volume": [5, 6]}]}}]}}

    monkeypatch.setattr(data.requests, "get", lambda url, params, headers, timeout: calls.update(url=url, **params) or R())
    df = data.fetch_yahoo("XAUUSD", "15m")
    assert len(df) == 2 and calls["interval"] == "15m" and calls["range"] == "60d" and "GC=F" in calls["url"]


def test_gold_scalping_trains_on_the_paxg_proxy_and_other_markets_train_on_themselves(monkeypatch):
    import numpy as np

    from signalbot.pipeline import Dataset
    from tests.test_signalbot import synth

    built, fitted = [], []

    def fake_build(cfg, refresh=False):
        built.append(cfg.symbol)
        df = synth(300, seed=1)
        from signalbot.features import atr, make_features
        from signalbot.labels import barrier_outcomes, to_class
        a = atr(df)
        b = barrier_outcomes(df, a, cfg.tp_mult, cfg.horizon)
        return Dataset(df, make_features(df), a, b, to_class(b.outcome))

    monkeypatch.setattr(signals, "build", fake_build)
    monkeypatch.setattr(signals, "fit_final", lambda X, y, valid, cfg: fitted.append(cfg.symbol) or "model")
    monkeypatch.setattr(signals, "predict_last", lambda model, X: np.array([0.3, 0.2, 0.5]))
    sg = signals.compute_signal(Config(symbol="XAUUSD", interval="15m", horizon=16), refresh=False)
    assert built == ["XAUUSD", "PAXGUSDT"] and fitted == ["PAXGUSDT"] and sg.symbol == "XAUUSD"
    built.clear(); fitted.clear()
    signals.compute_signal(Config(symbol="XAUUSD", interval="1h"), refresh=False)
    signals.compute_signal(Config(symbol="DOGEUSDT", interval="1h"), refresh=False)
    assert fitted == ["XAUUSD", "DOGEUSDT"]                    # 1h gold and crypto train on their own history


def test_cooldown_blocks_rapid_flips_and_auto_scalp_quality_defaults(tmp_path, monkeypatch):
    from signalbot import auto

    first = sig(1, "2026-01-01 00:00", "15m")
    state = {f"{first.symbol}_{first.interval}": {
        "bar": first.bar_time.isoformat(), "bar_ms": first.bar_time.value // 1_000_000, "side": 1}}
    # Opposite side 1 bar later is blocked when cooldown_bars=4, allowed after 4 bars
    assert not should_send(sig(-1, "2026-01-01 00:15", "15m"), state, cooldown_bars=4)
    assert not should_send(sig(-1, "2026-01-01 00:45", "15m"), state, cooldown_bars=4)
    assert should_send(sig(-1, "2026-01-01 01:00", "15m"), state, cooldown_bars=4)

    seen = []
    monkeypatch.setattr(signals, "compute_signal", lambda cfg, **kw: (seen.append((cfg, kw)), sig(0))[1])
    monkeypatch.setattr(signals.data_mod, "load", lambda *a, **k: pd.DataFrame(columns=["open", "high", "low", "close", "volume"]))
    auto.run_auto(pd.Timestamp("2026-01-05 10:00", tz="UTC"), lambda m: None, lambda *_: None,
                  persist=False, ledger_path=tmp_path / "p.csv", state_path=tmp_path / "s.json",
                  plan_fn=lambda now, k: {"market": "gold", "symbols": ["XAUUSD"]}, gold_interval="15m")
    cfg, kw = seen[0]
    assert cfg.thr == 0.50 and cfg.margin == 0.15
    assert kw["sop"] is not None
