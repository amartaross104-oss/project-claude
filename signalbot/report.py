"""Weekly profit/loss report: a PNG chart (quick look, sent to Telegram) and an Excel workbook (details, editable charts).

Built from the paper-trade ledger through the simulated account, so it always matches `report` and the Telegram messages.
Times are shown in Malaysia time; a week runs Monday-Sunday.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import ledger as ledger_mod
from .account import Account, replay

TZ = "Asia/Kuala_Lumpur"
GREEN, RED, BLUE, GREY = "#2e7d32", "#c62828", "#1565c0", "#6b7280"
STATUS_LABEL = {"tp": "TP", "sl": "SL", "time": "Tamat masa", "exit": "Keluar"}


def _local(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True).dt.tz_convert(TZ).dt.tz_localize(None)


def trades_table(led: pd.DataFrame, acct: Account) -> pd.DataFrame:
    """One row per finished trade: simulated size, USD result, balance, and the recorded 'why'."""
    tr = replay(led, acct).trades.copy()
    if tr.empty:
        return tr
    info = led.drop_duplicates("id").set_index("id")[["why", "gross_r", "stop_frac", "entry_ref", "fill", "exit_price", "bars"]]
    tr = tr.merge(info, left_on="id", right_index=True, how="left")
    from .config import default_cost_bps

    fee = tr["symbol"].map(lambda s: default_cost_bps(s) / 1e4)
    tr["r_bersih"] = tr["gross_r"].astype(float) - fee / tr["stop_frac"].astype(float)      # R after fees: independent of position size
    tr["masuk"], tr["keluar"] = _local(tr["entry_time"]), _local(tr["exit_time"])
    tr["arah"] = np.where(tr["side"] == 1, "LONG", "SHORT")
    tr["keputusan"] = tr["status"].map(STATUS_LABEL).fillna(tr["status"])
    tr["saiz"] = np.where(tr["lots"].notna(), tr["lots"].map(lambda v: f"{v:g} lot" if v == v else ""),
                          tr["leverage"].map(lambda v: f"x{v:.0f}"))
    return tr.sort_values("keluar").reset_index(drop=True)


def weekly_table(tr: pd.DataFrame, start_balance: float) -> pd.DataFrame:
    cols = ["minggu", "trade", "menang", "kalah", "untung_rugi", "baki"]
    if tr.empty:
        return pd.DataFrame(columns=cols)
    week = tr["keluar"].dt.to_period("W-SUN").dt.start_time
    g = tr.groupby(week)
    out = pd.DataFrame({"trade": g.size(), "menang": g["pnl"].apply(lambda s: int((s > 0).sum())),
                        "kalah": g["pnl"].apply(lambda s: int((s <= 0).sum())), "untung_rugi": g["pnl"].sum(),
                        "baki": g["balance"].last()})
    out.index.name = "minggu"
    return out.reset_index()[cols]


def stats(tr: pd.DataFrame, acct: Account, now: pd.Timestamp) -> dict:
    s = dict(start=acct.start, balance=acct.start, pnl=0.0, ret=0.0, n=0, wins=0, losses=0, win_rate=0.0, avg_win=0.0,
             avg_loss=0.0, pf=float("nan"), best=0.0, worst=0.0, drawdown=0.0, week_n=0, week_pnl=0.0, week_wins=0)
    if tr.empty:
        return s
    pnl = tr["pnl"]
    gains, losses = pnl[pnl > 0].sum(), -pnl[pnl <= 0].sum()
    bal = np.r_[acct.start, tr["balance"].to_numpy(float)]
    week = tr[tr["keluar"] > now - pd.Timedelta(days=7)]
    s.update(balance=float(tr["balance"].iloc[-1]), pnl=float(pnl.sum()), ret=float(tr["balance"].iloc[-1] / acct.start - 1),
             n=len(tr), wins=int((pnl > 0).sum()), losses=int((pnl <= 0).sum()), win_rate=float((pnl > 0).mean()),
             avg_win=float(pnl[pnl > 0].mean()) if (pnl > 0).any() else 0.0,
             avg_loss=float(pnl[pnl <= 0].mean()) if (pnl <= 0).any() else 0.0,
             pf=float(gains / losses) if losses > 0 else float("inf"), best=float(pnl.max()), worst=float(pnl.min()),
             drawdown=float((bal / np.maximum.accumulate(bal) - 1).min()), week_n=len(week), week_pnl=float(week["pnl"].sum()),
             week_wins=int((week["pnl"] > 0).sum()))
    return s


def by_symbol(tr: pd.DataFrame) -> pd.DataFrame:
    if tr.empty:
        return pd.DataFrame(columns=["instrumen", "trade", "menang", "kalah", "kadar_menang", "untung_rugi", "r_bersih"])
    g = tr.groupby("symbol")
    n = g.size().to_numpy()
    w = g["pnl"].apply(lambda s: int((s > 0).sum())).to_numpy()
    return pd.DataFrame({"instrumen": g.size().index, "trade": n, "menang": w, "kalah": n - w,
                         "kadar_menang": w / np.maximum(n, 1), "untung_rugi": g["pnl"].sum().to_numpy(),
                         "r_bersih": g["r_bersih"].mean().to_numpy()}).sort_values("untung_rugi", ascending=False).reset_index(drop=True)


def summary_text(s: dict, title: str = "LAPORAN MINGGUAN (paper)", sym: pd.DataFrame | None = None) -> str:
    """Short ASCII caption for Telegram."""
    if s["n"] == 0:
        return f"{title}\nBelum ada trade yang tamat."
    lines = [
        title,
        f"Akaun ${s['start']:.0f} -> ${s['balance']:.2f} ({s['ret']:+.1%}) | drawdown {s['drawdown']:.0%}",
        f"7 hari lepas: {s['week_n']} trade ({s['week_wins']} menang) -> {s['week_pnl']:+.2f} USD",
        f"Jumlah: {s['n']} trade, menang {s['win_rate']:.0%} | purata menang {s['avg_win']:+.2f} / kalah {s['avg_loss']:+.2f} USD | PF {s['pf']:.2f}",
        f"Terbaik {s['best']:+.2f}, terburuk {s['worst']:+.2f} USD",
    ]
    if sym is not None and not sym.empty:
        lines.append("Mengikut pair:")
        for r in sym.itertuples(index=False):
            tag = "+" if r.untung_rugi >= 0 else "-"
            lines.append(f"  {tag} {r.instrumen}: {r.untung_rugi:+.2f} USD ({int(r.menang)}/{int(r.trade)} menang, {r.r_bersih:+.2f} R)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------- PNG
def make_png(tr: pd.DataFrame, wk: pd.DataFrame, sym: pd.DataFrame, s: dict, path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    def esc(text: str) -> str:                       # matplotlib treats $...$ as math: escape every dollar sign
        return text.replace("$", r"\$")
    fig = plt.figure(figsize=(13, 9.5), dpi=110, facecolor="white")
    fig.suptitle(esc(title), fontsize=17, fontweight="bold", x=0.06, ha="left", y=0.985)
    if s["n"] == 0:
        fig.text(0.5, 0.5, "Belum ada trade yang tamat.", ha="center", fontsize=18, color=GREY)
        fig.savefig(path)
        plt.close(fig)
        return
    colour = GREEN if s["pnl"] >= 0 else RED
    fig.text(0.06, 0.945, esc(f"Akaun ${s['start']:.0f} -> ${s['balance']:.2f}  ({s['ret']:+.1%})   |   {s['n']} trade, menang {s['win_rate']:.0%}"
                              f"   |   drawdown {s['drawdown']:.0%}   |   7 hari lepas {s['week_pnl']:+.2f} USD"), fontsize=11, color=colour)
    gs = GridSpec(3, 2, figure=fig, left=0.07, right=0.97, top=0.9, bottom=0.06, hspace=0.45, wspace=0.22)

    # 1. balance curve
    ax = fig.add_subplot(gs[0, :])
    t = pd.concat([pd.Series([tr["masuk"].iloc[0]]), tr["keluar"]]).reset_index(drop=True)
    bal = np.r_[s["start"], tr["balance"].to_numpy(float)]
    ax.axhline(s["start"], color=GREY, lw=1, ls="--")
    ax.fill_between(t, bal, s["start"], where=bal >= s["start"], color=GREEN, alpha=0.18, step="post")
    ax.fill_between(t, bal, s["start"], where=bal < s["start"], color=RED, alpha=0.18, step="post")
    ax.step(t, bal, where="post", color=BLUE, lw=1.8)
    ax.scatter(t.iloc[1:], bal[1:], c=np.where(tr["pnl"] > 0, GREEN, RED), s=14, zorder=3)
    ax.set_title("Baki akaun simulasi (USD)", loc="left", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.annotate(esc(f"${bal[-1]:.2f}"), (t.iloc[-1], bal[-1]), textcoords="offset points", xytext=(6, 6), fontweight="bold", color=colour)

    # 2. drawdown
    ax = fig.add_subplot(gs[1, 0])
    dd = (bal / np.maximum.accumulate(bal) - 1) * 100
    ax.fill_between(t, dd, 0, color=RED, alpha=0.35, step="post")
    ax.set_title("Drawdown (%)", loc="left", fontweight="bold")
    ax.grid(alpha=0.25)

    # 3. weekly P/L
    ax = fig.add_subplot(gs[1, 1])
    if len(wk):
        ax.bar(range(len(wk)), wk["untung_rugi"], color=np.where(wk["untung_rugi"] >= 0, GREEN, RED))
        ax.set_xticks(range(len(wk)))
        ax.set_xticklabels([d.strftime("%d %b") for d in wk["minggu"]], rotation=45, ha="right", fontsize=8)
        for i, v in enumerate(wk["untung_rugi"]):
            ax.annotate(f"{v:+.2f}", (i, v), ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    ax.axhline(0, color="black", lw=0.8)
    ax.margins(y=0.18)                                                    # room for the value labels
    ax.set_title("Untung/rugi mengikut minggu (USD)", loc="left", fontweight="bold")
    ax.grid(alpha=0.25, axis="y")

    # 4. every trade
    ax = fig.add_subplot(gs[2, 0])
    ax.bar(range(1, len(tr) + 1), tr["pnl"], color=np.where(tr["pnl"] > 0, GREEN, RED), width=0.8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("Setiap trade (USD)", loc="left", fontweight="bold")
    ax.set_xlabel("trade ke-")
    ax.grid(alpha=0.25, axis="y")

    # 5. by instrument (best at top, worst at bottom)
    ax = fig.add_subplot(gs[2, 1])
    sym_p = sym.iloc[::-1].reset_index(drop=True)
    ax.barh(range(len(sym_p)), sym_p["untung_rugi"], height=0.5, color=np.where(sym_p["untung_rugi"] >= 0, GREEN, RED))
    ax.set_yticks(range(len(sym_p)))
    ax.set_yticklabels(sym_p["instrumen"], fontweight="bold")
    ax.set_ylim(-0.6, len(sym_p) - 0.1)
    for i, (v, n, w, rr) in enumerate(zip(sym_p["untung_rugi"], sym_p["trade"], sym_p["menang"], sym_p["r_bersih"])):
        ax.annotate(f"{v:+.2f} USD  |  {int(w)}/{int(n)} menang  |  purata {rr:+.2f} R", (0.01, i + 0.3),
                    xycoords=("axes fraction", "data"), va="bottom", ha="left", fontsize=8.5,
                    color=GREEN if v >= 0 else RED)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Mengikut pair (hijau = untung, merah = rugi)", loc="left", fontweight="bold", fontsize=9.5)
    ax.grid(alpha=0.25, axis="x")
    for a in fig.axes[:3]:
        if a.get_xlim()[1] > 1e4:
            a.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------- Excel
def make_xlsx(tr: pd.DataFrame, wk: pd.DataFrame, sym: pd.DataFrame, s: dict, path, title: str, png_path=None) -> None:
    from openpyxl import Workbook
    from openpyxl.chart import BarChart, LineChart, Reference
    from openpyxl.drawing.image import Image as XlImage
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    head_fill, bold = PatternFill("solid", fgColor="1F2937"), Font(bold=True)
    green_fill, red_fill = PatternFill("solid", fgColor="DCFCE7"), PatternFill("solid", fgColor="FEE2E2")

    def style_header(ws, row=1):
        for c in ws[row]:
            c.fill, c.font, c.alignment = head_fill, Font(bold=True, color="FFFFFF"), Alignment(horizontal="center")

    def widths(ws, spec):
        for i, w in enumerate(spec, 1):
            ws.column_dimensions[get_column_letter(i)].width = w

    wb = Workbook()
    ws = wb.active
    ws.title = "Ringkasan"
    ws["A1"], ws["A1"].font = title, Font(bold=True, size=16)
    rows = [("Modal permulaan (USD)", s["start"], "#,##0.00"), ("Baki sekarang (USD)", s["balance"], "#,##0.00"),
            ("Untung/rugi (USD)", s["pnl"], "+#,##0.00;-#,##0.00"), ("Pulangan", s["ret"], "+0.0%;-0.0%"),
            ("Jumlah trade tamat", s["n"], "0"), ("Menang", s["wins"], "0"), ("Kalah", s["losses"], "0"),
            ("Kadar menang", s["win_rate"], "0%"), ("Purata menang (USD)", s["avg_win"], "+0.00"),
            ("Purata kalah (USD)", s["avg_loss"], "+0.00;-0.00"), ("Profit factor", s["pf"] if np.isfinite(s["pf"]) else None, "0.00"),
            ("Trade terbaik (USD)", s["best"], "+0.00"), ("Trade terburuk (USD)", s["worst"], "+0.00;-0.00"),
            ("Drawdown terbesar", s["drawdown"], "0%"), ("7 hari lepas: trade", s["week_n"], "0"),
            ("7 hari lepas: untung/rugi (USD)", s["week_pnl"], "+0.00;-0.00")]
    for i, (label, value, fmt) in enumerate(rows, start=3):
        ws.cell(i, 1, label).font = bold
        c = ws.cell(i, 2, value)
        c.number_format = fmt
        if label.startswith("Untung/rugi") or label.startswith("7 hari lepas: untung"):
            c.fill = green_fill if (value or 0) >= 0 else red_fill
    r0 = len(rows) + 5
    ws.cell(r0, 1, "Mengikut pair (susunan paling untung ke rugi)").font = Font(bold=True, size=12)
    for j, h in enumerate(["Pair", "Trade", "Menang", "Kalah", "Kadar menang", "Untung/rugi (USD)", "Purata R bersih"], 1):
        ws.cell(r0 + 1, j, h)
    style_header(ws, r0 + 1)
    for i, r in enumerate(sym.itertuples(index=False), start=r0 + 2):
        ws.cell(i, 1, r.instrumen)
        ws.cell(i, 2, int(r.trade))
        ws.cell(i, 3, int(r.menang))
        ws.cell(i, 4, int(r.kalah))
        ws.cell(i, 5, float(r.kadar_menang)).number_format = "0%"
        c = ws.cell(i, 6, float(r.untung_rugi))
        c.number_format, c.fill = "+0.00;-0.00", green_fill if r.untung_rugi >= 0 else red_fill
        ws.cell(i, 7, float(r.r_bersih)).number_format = "+0.00;-0.00"
    ws.cell(r0 + len(sym) + 3, 1, "R = keputusan dalam unit risiko (jarak ke SL), selepas yuran. Tak bergantung pada saiz posisi, "
                                  "jadi sesuai untuk membandingkan pair.")
    widths(ws, [34, 16, 12, 12, 14, 20, 18])
    if png_path:
        img = XlImage(str(png_path))
        img.width, img.height = 780, 570
        ws.add_image(img, "F2")

    wt = wb.create_sheet("Trade")
    cols = [("Masuk (MYT)", "masuk", "dd/mm/yyyy hh:mm"), ("Keluar (MYT)", "keluar", "dd/mm/yyyy hh:mm"), ("Instrumen", "symbol", None),
            ("Arah", "arah", None), ("Mod", "mode", None), ("Keputusan", "keputusan", None), ("Saiz", "saiz", None),
            ("Margin (USD)", "margin", "0.00"), ("Untung/rugi (USD)", "pnl", "+0.00;-0.00"), ("Baki (USD)", "balance", "0.00"),
            ("R kasar", "gross_r", "+0.00;-0.00"), ("R bersih (selepas yuran)", "r_bersih", "+0.00;-0.00"), ("Bar", "bars", "0"), ("Sebab (dikesan, bukan bukti sebab-akibat)", "why", None)]
    for j, (h, _, _) in enumerate(cols, 1):
        wt.cell(1, j, h)
    style_header(wt)
    for i, row in enumerate(tr.itertuples(index=False), start=2):
        d = row._asdict()
        for j, (_, key, fmt) in enumerate(cols, 1):
            v = d.get(key)
            v = v.to_pydatetime() if isinstance(v, pd.Timestamp) else (None if (isinstance(v, float) and v != v) else v)
            c = wt.cell(i, j, v)
            if fmt:
                c.number_format = fmt
            if key == "pnl":
                c.fill = green_fill if v > 0 else red_fill
    wt.freeze_panes = "A2"
    widths(wt, [17, 17, 12, 8, 8, 12, 9, 12, 17, 12, 10, 22, 6, 110])
    wt.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{max(len(tr) + 1, 2)}"

    ww = wb.create_sheet("Mingguan")
    for j, h in enumerate(["Minggu bermula (Isnin)", "Trade", "Menang", "Kalah", "Untung/rugi (USD)", "Baki akhir (USD)", "Untung", "Rugi"], 1):
        ww.cell(1, j, h)
    style_header(ww)
    for i, r in enumerate(wk.itertuples(index=False), start=2):
        ww.cell(i, 1, r.minggu.to_pydatetime()).number_format = "dd/mm/yyyy"
        for j, v in enumerate([int(r.trade), int(r.menang), int(r.kalah), float(r.untung_rugi), float(r.baki)], 2):
            ww.cell(i, j, v)
        ww.cell(i, 5).number_format, ww.cell(i, 6).number_format = "+0.00;-0.00", "0.00"
        ww.cell(i, 7, max(float(r.untung_rugi), 0.0)).number_format = "0.00"
        ww.cell(i, 8, min(float(r.untung_rugi), 0.0)).number_format = "0.00"
    widths(ww, [24, 8, 8, 8, 18, 18, 10, 10])
    if len(wk):
        bc = BarChart()
        bc.type, bc.grouping, bc.overlap = "col", "clustered", 100
        bc.title, bc.y_axis.title = "Untung/rugi mingguan (USD)", "USD"
        bc.add_data(Reference(ww, min_col=7, max_col=8, min_row=1, max_row=len(wk) + 1), titles_from_data=True)
        bc.set_categories(Reference(ww, min_col=1, min_row=2, max_row=len(wk) + 1))
        bc.series[0].graphicalProperties.solidFill, bc.series[1].graphicalProperties.solidFill = "2E7D32", "C62828"
        bc.height, bc.width = 9, 20
        ww.add_chart(bc, "J2")

    wg = wb.create_sheet("Graf")
    wg["A1"], wg["A1"].font = "Graf baki akaun (boleh diubah suai dalam Excel)", Font(bold=True, size=14)
    if len(tr):
        lc = LineChart()
        lc.title, lc.y_axis.title, lc.x_axis.number_format = "Baki akaun simulasi (USD)", "USD", "dd/mm"
        lc.add_data(Reference(wt, min_col=10, min_row=1, max_row=len(tr) + 1), titles_from_data=True)
        lc.set_categories(Reference(wt, min_col=2, min_row=2, max_row=len(tr) + 1))
        lc.series[0].graphicalProperties.line.solidFill = "1565C0"
        lc.height, lc.width = 12, 26
        wg.add_chart(lc, "A3")
    wb.save(path)


# ---------------------------------------------------------------------------------------------------- driver
def demo_ledger(seed: int = 3, weeks: int = 6) -> pd.DataFrame:
    """Invented trades for previewing the report (clearly labelled as a sample)."""
    rng = np.random.default_rng(seed)
    end = pd.Timestamp.now(tz="UTC").floor("h")
    rows = []
    for k in range(70):
        t = end - pd.Timedelta(hours=int(weeks * 7 * 24 * (1 - k / 70))) - pd.Timedelta(hours=int(rng.integers(0, 6)))
        gold = rng.random() < 0.65
        win = rng.random() < 0.46
        stop = 0.0085 if gold else 0.015
        r = {c: np.nan for c in ledger_mod.COLUMNS}
        side = int(rng.choice([-1, 1]))
        r.update(id=f"demo{k}", mode="auto", symbol="XAUUSD" if gold else "DOGEUSDT", interval="1h", side=side,
                 signal_time=t.isoformat(), entry_ref=3600.0 if gold else 0.2, sl=1.0, status="tp" if win else "sl",
                 gross_r=1.0 if win else -1.0, stop_frac=stop, exit_time=(t + pd.Timedelta(hours=int(rng.integers(2, 20)))).isoformat(),
                 bars=int(rng.integers(2, 20)), fill=3600.0 if gold else 0.2, exit_price=3600.0 if gold else 0.2,
                 why=("TP kena. Faktor membantu: sealiran trend 4 jam. Laluan: harga terus ke arah kita." if win else
                      "SL kena. Faktor berisiko: melawan trend 4 jam. Laluan: harga perlahan-lahan menentang."))
        rows.append(r)
    return pd.DataFrame(rows, columns=ledger_mod.COLUMNS)


def generate(out_dir, led: pd.DataFrame | None = None, acct: Account | None = None, now: pd.Timestamp | None = None,
             demo: bool = False) -> dict:
    """Write Laporan_<date>.png and .xlsx into out_dir; returns the paths and the summary."""
    from pathlib import Path

    from .settings import load_account

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    acct = Account(start=500.0) if demo else (acct or load_account())          # the sample uses a roomy account
    led = demo_ledger() if demo else (ledger_mod.load() if led is None else led)
    now_local = (pd.Timestamp.now(tz=TZ) if now is None else pd.Timestamp(now).tz_convert(TZ)).tz_localize(None)
    tr = trades_table(led, acct)
    wk, sym, s = weekly_table(tr, acct.start), by_symbol(tr), stats(tr, acct, now_local)
    stem = f"Laporan_{now_local:%Y-%m-%d}" + ("_CONTOH" if demo else "")
    title = ("CONTOH (data rekaan): " if demo else "") + f"Laporan AI TEST RUN - {now_local:%d %b %Y}"
    png, xlsx = out_dir / f"{stem}.png", out_dir / f"{stem}.xlsx"
    make_png(tr, wk, sym, s, png, title)
    make_xlsx(tr, wk, sym, s, xlsx, title, png)
    return dict(png=png, xlsx=xlsx, summary=s, text=summary_text(s, "CONTOH (data rekaan)" if demo else "LAPORAN MINGGUAN (paper)", sym=sym))
