import argparse

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from signalbot import cli, ledger, notify, report
from signalbot.account import Account, replay
from tests.test_account import IDX, gold_led, led_from

ACCT = Account(start=1000.0)                                         # roomy account: every trade is taken


def two_week_ledger():
    """Trades whose exits fall in two different Malaysia-time weeks (Monday-Sunday)."""
    led = gold_led([dict(i=0, exit_i=2, status="tp", gross_r=1.0, stop_frac=0.009),
                    dict(i=10, exit_i=12, status="sl", gross_r=-1.0, stop_frac=0.009),
                    dict(i=20, exit_i=22, status="tp", gross_r=1.0, stop_frac=0.009)])
    for c in ledger.TEXT_COLUMNS:                                             # text columns must be able to hold text
        led[c] = led[c].astype(object)
    # 13 Dec 2026 is a Sunday: 03:00 UTC = Sun 11:00 MYT and 15:00 UTC = Sun 23:00 MYT (both week A);
    # 17:00 UTC = Mon 14 Dec 01:00 MYT (week B)
    exits = ["2026-12-13 03:00", "2026-12-13 15:00", "2026-12-13 17:00"]
    for k, (i, e) in enumerate(zip(led.index, exits)):
        led.loc[i, "signal_time"] = (pd.Timestamp(e, tz="UTC") - pd.Timedelta(hours=3)).isoformat()
        led.loc[i, "exit_time"] = pd.Timestamp(e, tz="UTC").isoformat()
        led.loc[i, "why"] = f"alasan {k}"
        led.loc[i, "bars"] = 3
        led.loc[i, "exit_price"] = 3600.0
    return led


NOW = pd.Timestamp("2026-12-14 18:00", tz="UTC")


def test_trades_weeks_and_stats_are_consistent(tmp_path):
    led = two_week_ledger()
    tr = report.trades_table(led, ACCT)
    assert len(tr) == 3 and list(tr["arah"]) == ["LONG"] * 3 and list(tr["keputusan"]) == ["TP", "SL", "TP"]
    wk = report.weekly_table(tr, ACCT.start)
    assert [d.strftime("%Y-%m-%d") for d in wk["minggu"]] == ["2026-12-07", "2026-12-14"]
    assert all(d.day_of_week == 0 for d in wk["minggu"])                        # weeks start on Monday
    assert list(wk["trade"]) == [2, 1]                                         # Sunday 23:00 MYT vs Monday 01:00 MYT
    assert np.isclose(wk["untung_rugi"].sum(), tr["pnl"].sum())
    s = report.stats(tr, ACCT, pd.Timestamp(NOW).tz_convert(report.TZ).tz_localize(None))
    rp = replay(led, ACCT).summary
    assert np.isclose(s["balance"], rp["balance"]) and s["n"] == 3 and s["wins"] == 2 and s["losses"] == 1
    assert np.isclose(s["pnl"], rp["pnl"]) and s["worst"] < 0 < s["best"]
    sym = report.by_symbol(tr)
    assert list(sym["instrumen"]) == ["XAUUSD"] and np.isclose(sym["untung_rugi"].iloc[0], s["pnl"])


def test_generate_writes_a_real_png_and_a_correct_excel_workbook(tmp_path):
    res = report.generate(tmp_path / "Laporan Mingguan", led=two_week_ledger(), acct=ACCT, now=NOW)
    png, xlsx = res["png"], res["xlsx"]
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and png.stat().st_size > 20_000
    assert png.name == "Laporan_2026-12-15.png"                               # dated in Malaysia time (Monday 02:00 MYT)
    wb = load_workbook(xlsx)
    assert wb.sheetnames == ["Ringkasan", "Trade", "Mingguan", "Graf"]
    rs, tr_ws, wk_ws, gr = wb["Ringkasan"], wb["Trade"], wb["Mingguan"], wb["Graf"]
    labels = {rs.cell(r, 1).value: rs.cell(r, 2).value for r in range(3, 20)}
    assert labels["Modal permulaan (USD)"] == 1000.0 and labels["Jumlah trade tamat"] == 3 and labels["Menang"] == 2
    assert np.isclose(labels["Baki sekarang (USD)"], res["summary"]["balance"])
    assert [c.value for c in tr_ws[1]][:6] == ["Masuk (MYT)", "Keluar (MYT)", "Instrumen", "Arah", "Mod", "Keputusan"]
    assert tr_ws.max_row == 4 and tr_ws["C2"].value == "XAUUSD" and tr_ws["F3"].value == "SL"
    assert tr_ws["N2"].value == "alasan 0" and tr_ws["I3"].value < 0                              # why + negative P/L on the SL row
    assert tr_ws["K2"].value == 1.0 and tr_ws["K3"].value == -1.0                                 # gross R
    assert np.isclose(tr_ws["L2"].value, 1.0 - 0.0003 / 0.009) and tr_ws["L3"].value < -1.0        # R after the 3 bps gold fee
    assert tr_ws["I2"].fill.fgColor.rgb.endswith("DCFCE7") and tr_ws["I3"].fill.fgColor.rgb.endswith("FEE2E2")
    assert wk_ws.max_row == 3 and np.isclose(sum(wk_ws.cell(r, 5).value for r in (2, 3)), res["summary"]["pnl"])
    assert len(wk_ws._charts) == 1 and len(gr._charts) == 1 and len(rs._images) == 1                 # native charts + the picture
    bar = wk_ws._charts[0]
    assert len(bar.series) == 2                                                                      # profit and loss in two colours


def test_empty_ledger_still_produces_files_and_a_clear_message(tmp_path):
    empty = ledger.load(tmp_path / "none.csv")
    res = report.generate(tmp_path / "out", led=empty, acct=ACCT, now=NOW)
    assert res["png"].exists() and res["xlsx"].exists()
    assert "Belum ada trade yang tamat" in res["text"]
    wb = load_workbook(res["xlsx"])
    assert wb["Trade"].max_row == 1 and wb["Mingguan"].max_row == 1


def test_summary_text_is_short_ascii_and_demo_is_labelled(tmp_path):
    res = report.generate(tmp_path / "demo", demo=True, now=NOW)
    res["text"].encode("ascii")
    assert len(res["text"]) < 1000 and res["text"].startswith("CONTOH (data rekaan)")
    assert res["png"].name.endswith("_CONTOH.png") and res["xlsx"].name.endswith("_CONTOH.xlsx")
    assert res["summary"]["n"] > 20


def test_telegram_photo_upload_and_cli_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "TOKEN")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123")
    seen = {}

    class R:
        def raise_for_status(self): pass

    def fake_post(url, data=None, files=None, timeout=None, **kw):
        seen.update(url=url, data=data, name=files["photo"].name, size=len(files["photo"].read()))
        return R()

    monkeypatch.setattr(notify.requests, "post", fake_post)
    pic = tmp_path / "x.png"
    pic.write_bytes(b"\x89PNG" + b"0" * 100)
    notify.send_telegram_photo(pic, "c" * 2000)
    assert seen["url"].endswith("/botTOKEN/sendPhoto") and seen["data"]["chat_id"] == "123"
    assert len(seen["data"]["caption"]) == 1000 and seen["size"] == 104

    cli.cmd_weekly_report(argparse.Namespace(out=str(tmp_path / "L"), demo=True, notify=True))
    out = capsys.readouterr().out
    assert "Gambar :" in out and "Excel  :" in out and "dihantar ke Telegram" in out
    assert seen["name"].endswith(".png")


def test_telegram_photo_needs_chat_id(monkeypatch, tmp_path):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "TOKEN")
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    with pytest.raises(RuntimeError):
        notify.send_telegram_photo(tmp_path / "x.png", "c")


def test_net_r_is_independent_of_position_size_and_shown_per_instrument(tmp_path):
    led = two_week_ledger()
    small, large = Account(start=1000.0), Account(start=1000.0, lot=0.05)
    a, b = report.trades_table(led, small), report.trades_table(led, large)
    assert not np.isclose(a["pnl"].sum(), b["pnl"].sum())                    # USD result depends on the lot size ...
    assert np.allclose(a["r_bersih"], b["r_bersih"])                          # ... R does not
    sym = report.by_symbol(a)
    assert np.isclose(sym["r_bersih"].iloc[0], a["r_bersih"].mean())
    # a big gold loss and many small crypto wins: USD says "loss", R shows the crypto edge separately
    mixed = pd.concat([two_week_ledger(), led_from([dict(i=k, exit_i=k + 2, status="tp", gross_r=0.5, stop_frac=0.004)
                                                    for k in range(30, 50, 4)])], ignore_index=True)
    for c in ledger.TEXT_COLUMNS:
        mixed[c] = mixed[c].astype(object)
    mixed.loc[3:, "id"] = [f"c{i}" for i in range(len(mixed) - 3)]
    t = report.trades_table(mixed, Account(start=1000.0))
    by = report.by_symbol(t).set_index("instrumen")
    assert {"XAUUSD", "BTCUSDT"} <= set(by.index) and by.loc["BTCUSDT", "r_bersih"] < 0.5
