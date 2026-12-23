import pandas as pd
import pytest

from signalbot import data


def frame(*times):
    idx = pd.DatetimeIndex([pd.Timestamp(f"2026-12-23 {t}", tz="UTC") for t in times], name="time")
    return pd.DataFrame({k: 1.0 for k in ("open", "high", "low", "close", "volume")}, index=idx)


@pytest.mark.parametrize("interval,times,kept", [
    ("15m", ("05:45", "06:00", "06:12:47"), 2),
    ("15m", ("03:45", "04:00", "04:05"), 2),               # the row seen as a "closed bar" in the phone log
    ("15m", ("05:30", "05:45", "06:01:10"), 2),            # quote of a bar Yahoo has not listed yet
    ("1h", ("04:00", "05:00", "05:15"), 2),                # quote exactly on a 15-minute mark
    ("1h", ("04:00", "05:00", "06:00"), 3),
    ("1h", ("14:30", "15:30", "16:30"), 3),                # shortened sessions have hourly bars at :30
    ("15m", ("05:30", "05:45", "06:00"), 3),
])
def test_only_the_quote_row_is_dropped(interval, times, kept):
    df = frame(*times)
    assert list(data.drop_quote_row(df, interval).index) == list(df.index[:kept])


def test_unfinished_hourly_bar_is_not_returned_as_closed(monkeypatch):
    """End to end: Yahoo sends 05:00 (closed), 06:00 (running) and a quote at 06:12:47; only 05:00 may be used."""
    ts = [int(t.timestamp()) for t in frame("05:00", "06:00", "06:12:47").index]
    q = {k: [1.0] * 3 for k in ("open", "high", "low", "close", "volume")}
    payload = {"chart": {"result": [{"timestamp": ts, "indicators": {"quote": [q]}}]}}

    class R:
        raise_for_status = staticmethod(lambda: None)
        json = staticmethod(lambda: payload)

    monkeypatch.setattr(data.requests, "get", lambda *a, **k: R)
    real = pd.Timestamp
    monkeypatch.setattr(data.pd.Timestamp, "now", lambda tz=None: real("2026-12-23 06:22", tz="UTC"), raising=False)
    df = data.drop_unclosed(data.fetch_yahoo("EURUSD", "1h"), "1h")
    assert [f"{t:%H:%M}" for t in df.index] == ["05:00"]
