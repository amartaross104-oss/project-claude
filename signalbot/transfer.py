"""Move the AI-trade data between machines (laptop <-> phone <-> VPS): export to / import from a zip file.

Only the small AI-trade files travel (ledger, account, playbook, settings, server state). Market data is downloaded again on the
new machine. Import never overwrites unless asked, and only accepts the known flat file names (no paths, so no zip-slip).
"""
from __future__ import annotations

import zipfile
from pathlib import Path

from .paths import TRADE_FILES

EXPORT_FILES = TRADE_FILES + ("server_state.json",)
MAX_BYTES = 50_000_000                       # a real ledger is a few hundred KB; refuse anything absurd (untrusted zip)


def export_zip(home: Path, out: Path) -> list[str]:
    home, out = Path(home), Path(out)
    names = [n for n in EXPORT_FILES if (home / n).is_file()]
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.write(home / n, n)
    return names


def import_zip(src: Path, home: Path, overwrite: bool = False) -> dict:
    home = Path(home)
    report = {"imported": [], "skipped": [], "rejected": []}
    with zipfile.ZipFile(src) as z:
        for info in z.infolist():
            name = info.filename
            if name not in EXPORT_FILES or info.file_size > MAX_BYTES:     # flat, known names only
                report["rejected"].append(name)
                continue
            dst = home / name
            if dst.exists() and not overwrite:
                report["skipped"].append(name)
                continue
            home.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(z.read(info))
            report["imported"].append(name)
    return report
