import numpy as np
import pandas as pd

from signalbot import ledger
from signalbot.account import Account, account_text, leverage, replay, safe_leverage

RISK = Account(leverage=0)          # the original risk-based sizing (stop-out loses ~2% of the balance)
IDX = pd.date_range("2026-01-01", periods=60, freq="15min", tz="UTC")


def led_from(trades):
    """trades: list of dicts with keys i (signal bar), exit_i (exit bar), status, gross_r, stop_frac, [entry_ref, sl]."""
    rows = []
    for k, t in enumerate(trades):
        row = {c: np.nan for c in ledger.COLUMNS}
        entry_ref = t.get("entry_ref", 100.0)
        row.update(id=f"t{k}", mode="scalp", symbol="BTCUSDT", interval="15m", side=1,
                   signal_time=IDX[t["i"]].isoformat(), entry_ref=entry_ref,
                   sl=t.get("sl", entry_ref * (1 - t.get("stop_frac", 0.004))), tp=entry_ref * 1.01, horizon=16,
                   status=t.get("status", "tp"), gross_r=t.get("gross_r", 1.0), stop_frac=t.get("stop_frac", 0.004),
                   exit_time=IDX[t["exit_i"]].isoformat() if "exit_i" in t else np.nan, fill=entry_ref, notified=False)
        rows.append(row)
    return pd.DataFrame(rows, columns=ledger.COLUMNS)


def test_leverage_rule():
    a = RISK
    assert np.isclose(leverage(0.004, a), 50.0)            # 2% risk / (10% margin * 0.4% stop)
    assert np.isclose(leverage(0.055, a), 0.02 / (0.1 * 0.055))
    assert leverage(0.0001, a) == 100.0                     # capped
    assert leverage(0.5, a) == 1.0                          # floored


def test_single_win_exact_pnl_with_fee_on_notional():
    rp = replay(led_from([dict(i=0, exit_i=2, status="tp", gross_r=1.0)]), RISK)
    t = rp.trades.iloc[0]
    # margin 10, 50x -> notional 500; +0.4% move = +2.00; fee 10 bps of 500 = 0.50
    assert np.isclose(t["margin"], 10.0) and np.isclose(t["leverage"], 50.0) and np.isclose(t["notional"], 500.0)
    assert np.isclose(t["pnl"], 1.5) and np.isclose(rp.summary["balance"], 101.5)


def test_profit_is_compounded_into_the_next_trade():
    rp = replay(led_from([dict(i=0, exit_i=2, status="tp", gross_r=1.0),
                          dict(i=6, exit_i=8, status="sl", gross_r=-1.0)]), RISK)
    t2 = rp.trades.iloc[1]
    assert np.isclose(t2["margin"], 10.15)                          # 10% of 101.5, not of 100
    assert np.isclose(t2["pnl"], -(10.15 * 50 * 0.004) - 10.15 * 50 * 0.001)   # -2.03 - 0.5075
    assert np.isclose(rp.summary["balance"], 101.5 - 2.5375)


def test_liquidation_caps_loss_at_margin_and_missed_trades_are_ignored():
    rp = replay(led_from([dict(i=0, exit_i=2, status="sl", gross_r=-30.0),     # huge gap far beyond the stop
                          dict(i=10, status="missed", gross_r=0.0)]), RISK)
    assert len(rp.trades) == 1 and rp.trades.iloc[0]["liquidated"]
    assert np.isclose(rp.trades.iloc[0]["pnl"], -10.0) and np.isclose(rp.summary["balance"], 90.0)
    assert rp.summary["liquidations"] == 1


def test_open_trades_lock_margin_and_signals_without_balance_are_skipped():
    open_trades = [dict(i=k, status="open", gross_r=np.nan, stop_frac=np.nan) for k in range(12)]
    for t in open_trades:
        t["exit_i"] = None
    led = led_from([{k: v for k, v in t.items() if k != "exit_i"} for t in open_trades])
    rp = replay(led, RISK)
    assert rp.summary["open"] == 10 and np.isclose(rp.summary["locked"], 100.0)    # 10 x $10 uses the whole balance
    assert rp.summary["skipped"] == 2


def test_loss_streak_never_goes_below_zero_and_text_is_ascii():
    trades = [dict(i=3 * k, exit_i=3 * k + 1, status="sl", gross_r=-1.0) for k in range(20)]
    rp = replay(led_from(trades), RISK)
    assert rp.summary["balance"] > 0 and rp.summary["pnl"] < 0 and rp.summary["wins"] == 0
    assert rp.trades["balance"].is_monotonic_decreasing
    text = account_text(led_from(trades))
    text.encode("ascii")
    assert "AKAUN SIMULASI" in text and "Baki $" in text


def test_close_message_includes_usd_result_and_report_has_account_block(tmp_path):
    led = led_from([dict(i=0, exit_i=2, status="tp", gross_r=1.0)])
    led["bars"] = 2
    led["exit_price"] = 100.4
    row = led.iloc[0]
    acct = replay(led, RISK).trades.iloc[0]
    msg = ledger.close_message(row, 10.0, acct)
    assert "UNTUNG +1.50 USD" in msg and "Baki $101.50" in msg and "x50" in msg
    p = tmp_path / "p.csv"
    ledger.save(led, p)
    assert "AKAUN SIMULASI" in ledger.report_text(p)


def test_daily_text_window_totals_and_empty_case():
    from signalbot.account import daily_text
    now = IDX[40]
    led = led_from([dict(i=0, exit_i=2, status="tp", gross_r=1.0),          # long before the 24h window? same day -> inside
                    dict(i=6, exit_i=8, status="sl", gross_r=-1.0)])
    txt = daily_text(led, RISK, now=now)
    txt.encode("ascii")
    assert txt.startswith("RINGKASAN HARIAN (paper)")
    assert "24 jam lepas: 2 trade tamat (1 menang, 1 kalah)" in txt and "Akaun $100 -> $98.96" in txt
    assert "Terbuka: 0" in txt
    old = daily_text(led, RISK, now=IDX[40] + pd.Timedelta(days=3))
    assert "24 jam lepas: 0 trade tamat" in old                              # nothing finished in the last 24 hours
    empty = daily_text(ledger.load("/nonexistent/none.csv"), RISK, now=now)
    assert "Bot hidup" in empty



def test_high_leverage_default_sizes_bigger_but_keeps_liquidation_beyond_the_stop():
    a = Account()                                              # default: up to 100x
    assert a.leverage == 100.0
    lev_gold = leverage(0.0055, a)                             # tight stop -> close to the cap
    lev_crypto = leverage(0.015, a)                            # wider stop -> lower leverage so liquidation stays beyond it
    assert lev_gold > 70 and lev_crypto < 45 and lev_gold > lev_crypto
    for stop, lev in ((0.0055, lev_gold), (0.015, lev_crypto)):
        assert 1.0 / lev - a.maint > stop                      # liquidation price is beyond the stop
    assert np.isclose(safe_leverage(0.004, a), 1.0 / (1.3 * 0.004 + 0.005))
    t = replay(led_from([dict(i=0, exit_i=2, status="tp", gross_r=1.0)]), a).trades.iloc[0]
    assert t["leverage"] > 90 and 2.5 < t["pnl"] < 4.0         # a plain take profit now earns about $3, not ~$1.5
    sl = replay(led_from([dict(i=0, exit_i=2, status="sl", gross_r=-1.0)]), a).trades.iloc[0]
    assert -5.0 < sl["pnl"] < -4.0 and not sl["liquidated"]    # an ordinary stop-out is a loss of about $4.9, not a liquidation


def test_liquidation_by_worst_excursion_and_by_gap():
    a = Account()
    led = led_from([dict(i=0, exit_i=3, status="tp", gross_r=1.0)])
    led["mae_r"] = 0.5                                         # dipped 0.5R (0.2% against us): far from liquidation
    ok = replay(led, a).trades.iloc[0]
    assert not ok["liquidated"] and ok["pnl"] > 0
    led["mae_r"] = 1.4                                         # a TP trade cannot really exceed 1R against it: capped, safe
    assert not replay(led, a).trades.iloc[0]["liquidated"]
    sl_wick = led_from([dict(i=0, exit_i=3, status="sl", gross_r=-1.0)])
    sl_wick["mae_r"] = 3.0                                     # exit-bar wick far below the stop: the stop order exited at the stop
    assert not replay(sl_wick, a).trades.iloc[0]["liquidated"]
    tight = Account(leverage=100.0, maint=0.0, max_lev=500.0)  # (maint 0, so liquidation is 1/lev away) with a wider stop
    wide = led_from([dict(i=0, exit_i=3, status="time", gross_r=0.1, stop_frac=0.0005)])
    wide["mae_r"] = 0.95                                       # 100x at a 0.05% stop: liquidation distance 1% >> stop, fine
    assert not replay(wide, tight).trades.iloc[0]["liquidated"]
    gap = replay(led_from([dict(i=0, exit_i=3, status="sl", gross_r=-6.0)]), a).trades.iloc[0]
    assert gap["liquidated"] and np.isclose(gap["pnl"], -gap["margin"])        # gap far through the stop: margin is lost


def test_leverage_zero_restores_risk_based_sizing_and_text_mentions_mode():
    assert np.isclose(leverage(0.004, Account(leverage=0)), 50.0)
    assert "leverage tinggi" in account_text(led_from([dict(i=0, exit_i=2)]), Account())
    assert "leverage auto" in account_text(led_from([dict(i=0, exit_i=2)]), Account(leverage=0))


def gold_led(trades):
    led = led_from(trades)
    led["symbol"] = "XAUUSD"
    led["entry_ref"] = 3600.0
    led["sl"] = 3600.0 * (1 - 0.009)
    return led


def test_lot_mode_gold_pnl_margin_and_fee_are_exact():
    a = Account()                                                    # gold default: 0.01 lot = 1 oz, broker leverage 100x
    tp = replay(gold_led([dict(i=0, exit_i=2, status="tp", gross_r=1.0, stop_frac=0.009)]), a).trades.iloc[0]
    assert tp["lots"] == 0.01 and np.isclose(tp["notional"], 3600.0) and np.isclose(tp["margin"], 36.0)
    assert np.isclose(tp["pnl"], 3600 * 0.009 - 3600 * 0.0003)       # +$32.40 move, -$1.08 fee (3 bps of the notional)
    sl = replay(gold_led([dict(i=0, exit_i=2, status="sl", gross_r=-1.0, stop_frac=0.009)]), a).trades.iloc[0]
    assert np.isclose(sl["pnl"], -(3600 * 0.009) - 3600 * 0.0003) and np.isclose(sl["balance"], 100 - 33.48)


def test_lot_mode_limits_simultaneous_entries_by_free_margin_and_cent_account_scales_down():
    open_trades = [dict(i=k, status="open", gross_r=np.nan, stop_frac=np.nan) for k in range(5)]
    led = gold_led([{k: v for k, v in t.items()} for t in open_trades])
    rp = replay(led, Account())
    assert rp.summary["open"] == 2 and rp.summary["skipped"] == 3        # 2 x $36 margin fits in $100, a third does not
    big = replay(led, Account(start=1000.0))
    assert big.summary["open"] == 5 and big.summary["skipped"] == 0       # a larger balance allows all five
    five_x = replay(led, Account(broker_leverage=500.0))
    assert five_x.summary["open"] == 5                                    # higher broker leverage = smaller margin per lot
    cent = replay(gold_led([dict(i=0, exit_i=2, status="sl", gross_r=-1.0, stop_frac=0.009)]), Account(cent=True)).trades.iloc[0]
    assert np.isclose(cent["notional"], 36.0) and np.isclose(cent["pnl"], -(36 * 0.009) - 36 * 0.0003)
    crypto = replay(led_from([dict(i=0, exit_i=2, status="tp", gross_r=1.0)]), Account()).trades.iloc[0]
    assert pd.isna(crypto["lots"])                                        # lots apply to gold only
    off = replay(gold_led([dict(i=0, exit_i=2, status="tp", gross_r=1.0, stop_frac=0.009)]), Account(lot=0.0)).trades.iloc[0]
    assert pd.isna(off["lots"]) and off["leverage"] > 50                  # lot=0 falls back to the USD-margin mode


def test_lot_mode_balance_cannot_go_negative_and_text_mentions_lots():
    led = gold_led([dict(i=3 * k, exit_i=3 * k + 1, status="sl", gross_r=-1.0, stop_frac=0.009) for k in range(6)])
    rp = replay(led, Account())
    assert rp.summary["balance"] >= 0 and rp.trades["balance"].is_monotonic_decreasing
    text = account_text(led, Account())
    text.encode("ascii")
    assert "emas: 0.01 lot = 1 auns" in text and "0.01 lot (margin $" in text
