"""Where the bot keeps its files.

HOME   : the AI-trade files (paper_trades.csv, paper_account.csv, playbook.json, settings.json, state, logs).
SERVER : market data downloaded from Binance / Yahoo (candle caches, funding rates).
Choose with `python -m signalbot data-folder "C:\\path\\AI TEST RUN"`: HOME = that folder, SERVER = its `server` subfolder
(or --server elsewhere). The choice is stored in `.signalbot_home` next to the code, so every task and every update keeps using it.
Environment variables SIGNALBOT_HOME / SIGNALBOT_SERVER override. Default (nothing chosen): everything in `data/`, as before.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POINTER = ROOT / ".signalbot_home"
TRADE_FILES = ("paper_trades.csv", "paper_account.csv", "playbook.json", "settings.json", "last_signals.json",
               "weekend_pairs.json")
MARKET_SUFFIXES = ("_1m.csv", "_5m.csv", "_15m.csv", "_1h.csv", "_4h.csv", "_1d.csv")


def read_pointer(path: Path | None = None) -> dict:
    try:
        return json.loads(Path(POINTER if path is None else path).read_text())
    except (OSError, ValueError):
        return {}


def resolve(env=None, pointer: dict | None = None, root: Path | None = None) -> tuple[Path, Path]:
    env = os.environ if env is None else env
    ptr = read_pointer() if pointer is None else pointer
    home, server = env.get("SIGNALBOT_HOME") or ptr.get("home"), env.get("SIGNALBOT_SERVER") or ptr.get("server")
    if home:
        home = Path(home)
        return home, (Path(server) if server else home / "server")
    home = (ROOT if root is None else root) / "data"
    return home, (Path(server) if server else home)          # nothing chosen: flat layout, exactly as before


HOME, SERVER = resolve()


def write_pointer(home: Path, server: Path | None = None, path: Path | None = None) -> None:
    Path(POINTER if path is None else path).write_text(
        json.dumps({"home": str(home), "server": str(server) if server else None}, indent=1))


def _move(src: Path, dst_dir: Path, report: dict) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    if dst.exists():                                         # never overwrite anything
        report["skipped"].append(src.name)
        return
    shutil.move(str(src), str(dst))
    report["moved"].append(src.name)


def migrate(old_home: Path, old_server: Path, new_home: Path, new_server: Path) -> dict:
    """Move existing files to the new folders: AI-trade files + logs -> HOME, market caches -> SERVER. Skips on conflict."""
    report: dict = {"moved": [], "skipped": []}
    if old_home.exists() and old_home.resolve() != Path(new_home).resolve():
        for p in sorted(old_home.iterdir()):
            if p.is_file() and (p.name in TRADE_FILES or p.suffix == ".log"):
                _move(p, new_home, report)
    if old_server.exists() and old_server.resolve() != Path(new_server).resolve():
        for p in sorted(old_server.iterdir()):
            if p.is_file() and p.name.endswith(MARKET_SUFFIXES):
                _move(p, new_server, report)
            elif p.is_dir() and p.name == "funding":
                _move(p, new_server, report)
    return report
