import json

import pandas as pd

from signalbot.markets import gold_open, pick_weekend_crypto, plan, rank_crypto, weekend_key


def t(s):
    return pd.Timestamp(s, tz="UTC")


def test_gold_hours_match_cme_week():
    assert not gold_open(t("2026-12-05 12:00"))              # Saturday
    assert not gold_open(t("2026-12-06 21:59"))              # Sunday before the open
    assert gold_open(t("2026-12-06 22:00"))                  # Sunday open
    assert gold_open(t("2026-12-07 03:00")) and gold_open(t("2026-12-09 15:00"))
    assert gold_open(t("2026-12-11 20:59")) and not gold_open(t("2026-12-11 21:00"))   # Friday close
    assert gold_open(pd.Timestamp("2026-12-09 15:00"))       # naive timestamps are treated as UTC


def test_malaysia_view_weekend_crypto_window():
    # Malaysia = UTC+8: gold closes Sat 05:00 MYT (Fri 21:00 UTC), reopens Mon 06:00 MYT (Sun 22:00 UTC)
    assert gold_open(t("2026-12-04 20:59")) and not gold_open(t("2026-12-04 21:00"))


def test_weekend_key_is_the_same_all_weekend():
    keys = {weekend_key(t(x)) for x in ("2026-12-04 21:30", "2026-12-05 10:00", "2026-12-06 21:00")}
    assert keys == {"2026-12-05"}
    assert weekend_key(t("2026-12-12 09:00")) == "2026-12-12"


def fake_loader(spec):
    def load(sym):
        n = 24 * 60
        idx = pd.date_range("2026-10-01", periods=n, freq="h", tz="UTC")
        close = pd.Series(100.0, index=idx)
        rng = spec[sym][0]
        return pd.DataFrame({"open": close, "high": close * (1 + rng), "low": close * (1 - rng), "close": close,
                             "volume": spec[sym][1]}, index=idx)
    return load


def test_rank_prefers_more_movement_per_fee_and_requires_liquidity():
    spec = {"AAAUSDT": (0.002, 1e6), "BBBUSDT": (0.008, 1e6), "CCCUSDT": (0.02, 10.0)}     # CCC moves most but is illiquid
    out = rank_crypto(list(spec), loader=fake_loader(spec))
    assert list(out["symbol"]) == ["BBBUSDT", "AAAUSDT", "CCCUSDT"]
    assert list(out["liquid"]) == [True, True, False]
    assert out.loc[0, "cost_r"] < out.loc[1, "cost_r"]


def test_pick_is_decided_once_per_weekend_and_plan_routes(tmp_path):
    calls = []

    def ranker():
        calls.append(1)
        return rank_crypto(["AAAUSDT", "BBBUSDT"], loader=fake_loader({"AAAUSDT": (0.002, 1e6), "BBBUSDT": (0.008, 1e6)}))

    f = tmp_path / "w.json"
    assert pick_weekend_crypto(t("2026-12-05 10:00"), 2, f, ranker) == ["BBBUSDT", "AAAUSDT"]
    assert pick_weekend_crypto(t("2026-12-06 10:00"), 1, f, ranker) == ["BBBUSDT"]             # same weekend: reuse
    assert len(calls) == 1 and json.loads(f.read_text())["week"] == "2026-12-05"
    p = plan(t("2026-12-05 10:00"), 2, path=f, ranker=ranker)
    assert p == {"market": "crypto", "symbols": ["BBBUSDT", "AAAUSDT"]}
    assert plan(t("2026-12-08 10:00")) == {"market": "gold", "symbols": ["XAUUSD"]}
