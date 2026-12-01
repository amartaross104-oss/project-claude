"""'Why' engine: turns a trade's context + price path into tags and a plain-language explanation (Malay, ASCII).

Honest scope: these are DETECTED CONTEXT FACTORS and the observed price path, not proof of cause. Whether a factor really
matters is decided statistically in learn.py, never from a single trade.
"""
from __future__ import annotations

import numpy as np

TAG_ORDER = ["with_4h", "against_4h", "with_1d", "against_1d", "room_small", "room_big", "extended", "rsi_stretched",
             "squeeze", "low_vol", "high_vol", "mom_with", "mom_against", "candle_with", "candle_against",
             "sess_asia", "sess_london", "sess_ny", "sess_late"]
FAVOURABLE = ["with_4h", "with_1d", "room_big", "mom_with", "candle_with"]
UNFAVOURABLE = ["against_4h", "against_1d", "room_small", "extended", "rsi_stretched", "mom_against", "candle_against",
                "squeeze", "low_vol"]


def tags_from(ctx: dict) -> dict[str, bool]:
    def num(k, default=np.nan):
        v = ctx.get(k)
        return default if v is None else float(v)

    room, stretch, mom, rsi = num("room_atr"), num("stretch_atr"), num("mom3"), num("rsi")
    side = int(ctx.get("side", 1))
    t = {
        "with_4h": ctx.get("trend_4h") == 1, "against_4h": ctx.get("trend_4h") == -1,
        "with_1d": ctx.get("trend_1d") == 1, "against_1d": ctx.get("trend_1d") == -1,
        "room_small": bool(room < 1.0), "room_big": bool(room >= 2.5),
        "extended": bool(stretch >= 1.5),
        "rsi_stretched": bool((side == 1 and rsi > 70) or (side == -1 and rsi < 30)),
        "squeeze": bool(ctx.get("squeeze")), "low_vol": bool(ctx.get("low_vol")), "high_vol": bool(ctx.get("high_vol")),
        "mom_with": bool(mom > 0.5), "mom_against": bool(mom < -0.5),
        "candle_with": ctx.get("candle") == 1, "candle_against": ctx.get("candle") == -1,
        **{f"sess_{s}": ctx.get("session") == s for s in ("asia", "london", "ny", "late")},
    }
    return {k: bool(t[k]) for k in TAG_ORDER}


def label(tag: str, ctx: dict) -> str:
    room, stretch, rsi = ctx.get("room_atr"), ctx.get("stretch_atr"), ctx.get("rsi")
    text = {
        "with_4h": "sealiran trend 4 jam", "against_4h": "melawan trend 4 jam",
        "with_1d": "sealiran trend harian", "against_1d": "melawan trend harian",
        "room_small": f"dekat rintangan/sokongan (ruang {room:.1f} ATR sahaja)" if room is not None else "dekat rintangan",
        "room_big": f"ruang luas ({room:.1f} ATR)" if room is not None else "ruang luas",
        "extended": f"harga sudah jauh dari purata ({stretch:.1f} ATR)" if stretch is not None else "harga terlalu jauh",
        "rsi_stretched": f"RSI melampau ({rsi:.0f})" if rsi is not None else "RSI melampau",
        "squeeze": "pasaran mendatar (Bollinger sempit)", "low_vol": "volatiliti rendah",
        "high_vol": "volatiliti tinggi", "mom_with": "momentum sealiran", "mom_against": "momentum menentang",
        "candle_with": "candle sealiran", "candle_against": "candle menentang",
    }
    return text.get(tag, tag)


def path_stats(df, entry_i: int, exit_i: int, side: int, entry: float, risk: float, atr_entry: float) -> dict:
    """Best / worst excursion (in R) and size of the exit bar (in ATR) between entry and exit, inclusive."""
    seg = df.iloc[entry_i: exit_i + 1]
    hi, lo = float(seg["high"].max()), float(seg["low"].min())
    mfe = ((hi - entry) if side == 1 else (entry - lo)) / risk
    mae = ((entry - lo) if side == 1 else (hi - entry)) / risk
    last = seg.iloc[-1]
    return dict(mfe_r=float(max(mfe, 0.0)), mae_r=float(max(mae, 0.0)), bars=int(exit_i - entry_i + 1),
                exit_range_atr=float((last["high"] - last["low"]) / atr_entry) if atr_entry else float("nan"))


def explain(status: str, ctx: dict, path: dict) -> str:
    tags = tags_from(ctx)
    mfe, mae, bars = path.get("mfe_r", 0.0), path.get("mae_r", 0.0), path.get("bars", 0)
    if status == "tp":
        head = "TP kena"
        factors = [label(t, ctx) for t in FAVOURABLE if tags[t]][:3]
        if mae < 0.3:
            walk = f"harga terus ke arah kita (menentang maks {mae:.1f}R)" + (", pantas" if bars <= 3 else "")
        elif mae >= 0.7:
            walk = f"TP kena selepas harga sempat menentang {mae:.1f}R (hampir SL, sedikit nasib)"
        else:
            walk = f"harga naik turun dahulu (menentang maks {mae:.1f}R) sebelum TP"
        lead = "Faktor membantu"
    elif status == "sl":
        head = "SL kena"
        factors = [label(t, ctx) for t in UNFAVOURABLE if tags[t]][:3]
        if mfe < 0.2 and bars <= 3:
            walk = "harga terus berbalik sejurus masuk (arah salah dari awal)"
        elif mfe >= 0.7:
            walk = f"hampir TP (sempat {mfe:.1f}R) sebelum berbalik: TP mungkin terlalu jauh"
        elif path.get("exit_range_atr", 0) and path["exit_range_atr"] >= 3:
            walk = f"lonjakan harga mendadak (bar keluar {path['exit_range_atr']:.1f} ATR), mungkin berita"
        else:
            walk = f"harga perlahan-lahan menentang selama {bars} bar (sempat {mfe:.1f}R ke arah kita)"
        lead = "Faktor berisiko"
    else:
        head = "Tamat masa"
        factors = [label(t, ctx) for t in ("squeeze", "low_vol") if tags[t]]
        walk = f"harga bergerak sempit, tidak sampai TP atau SL (terbaik {mfe:.1f}R, terburuk {mae:.1f}R)"
        lead = "Konteks"
    why = "; ".join(factors) if factors else "tiada faktor konteks menonjol (mungkin pergerakan rawak)"
    return f"{head}. {lead}: {why}. Laluan: {walk}."
