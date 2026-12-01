import argparse
import json
from pathlib import Path

import pytest

from signalbot import cli, paths


def test_resolve_priority_default_pointer_and_environment(tmp_path):
    root = tmp_path / "code"
    assert paths.resolve({}, {}, root) == (root / "data", root / "data")                      # nothing chosen: flat, as before
    home = tmp_path / "AI TEST RUN"
    assert paths.resolve({}, {"home": str(home)}, root) == (home, home / "server")           # chosen folder + its server subfolder
    other = tmp_path / "elsewhere"
    assert paths.resolve({}, {"home": str(home), "server": str(other)}, root) == (home, other)
    env = {"SIGNALBOT_HOME": str(tmp_path / "envhome")}
    assert paths.resolve(env, {"home": str(home)}, root)[0] == tmp_path / "envhome"           # environment overrides the pointer
    assert paths.resolve({"SIGNALBOT_SERVER": str(other)}, {}, root) == (root / "data", other)


def make_old(old: Path):
    (old / "funding" / "BTCUSDT").mkdir(parents=True)
    for name in ("paper_trades.csv", "paper_account.csv", "playbook.json", "settings.json", "last_signals.json",
                 "auto.log", "task.log", "BTCUSDT_1h.csv", "XAUUSD_15m.csv", "ETHUSDT_1d.csv", "notes.txt"):
        (old / name).write_text(name)
    (old / "funding" / "BTCUSDT" / "2024-01.csv").write_text("f")


def test_migrate_splits_trade_files_and_market_data_and_never_overwrites(tmp_path):
    old, home, server = tmp_path / "data", tmp_path / "AI TEST RUN", tmp_path / "AI TEST RUN" / "server"
    make_old(old)
    (home).mkdir()
    (home / "playbook.json").write_text("EXISTING")                                           # a conflicting file at the destination
    rep = paths.migrate(old, old, home, server)
    assert {"paper_trades.csv", "paper_account.csv", "settings.json", "last_signals.json", "auto.log", "task.log"} <= set(rep["moved"])
    assert {"BTCUSDT_1h.csv", "XAUUSD_15m.csv", "ETHUSDT_1d.csv", "funding"} <= set(rep["moved"])
    assert rep["skipped"] == ["playbook.json"] and (home / "playbook.json").read_text() == "EXISTING"
    assert (old / "playbook.json").read_text() == "playbook.json"                              # the source of a skipped file stays
    assert (server / "BTCUSDT_1h.csv").exists() and (server / "funding" / "BTCUSDT" / "2024-01.csv").exists()
    assert not (home / "BTCUSDT_1h.csv").exists() and not (server / "paper_trades.csv").exists()   # correct side of the split
    assert (old / "notes.txt").exists()                                                         # unknown files are never touched
    again = paths.migrate(home, server, home, server)                                           # same place: a no-op
    assert again == {"moved": [], "skipped": []}


def test_data_folder_command_end_to_end(tmp_path, monkeypatch, capsys):
    old = tmp_path / "data"
    make_old(old)
    pointer = tmp_path / ".signalbot_home"
    monkeypatch.setattr(paths, "HOME", old)
    monkeypatch.setattr(paths, "SERVER", old)
    monkeypatch.setattr(paths, "POINTER", pointer)
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.delenv("SIGNALBOT_HOME", raising=False)
    new = tmp_path / "Desktop" / "AI TEST RUN"
    cli.cmd_data_folder(argparse.Namespace(path=str(new), server=None, no_move=False))
    out = capsys.readouterr().out
    assert "Folder data AI trade" in out and "Dipindahkan" in out
    assert (new / "paper_trades.csv").exists() and (new / "server" / "BTCUSDT_1h.csv").exists()
    assert json.loads(pointer.read_text()) == {"home": str(new), "server": None}
    assert paths.resolve({}, paths.read_pointer(pointer), tmp_path) == (new, new / "server")  # next runs use the new place
    # --server somewhere else, --no-move leaves files where they are
    old2 = tmp_path / "data2"
    make_old(old2)
    monkeypatch.setattr(paths, "HOME", old2)
    monkeypatch.setattr(paths, "SERVER", old2)
    cli.cmd_data_folder(argparse.Namespace(path=str(tmp_path / "H2"), server=str(tmp_path / "S2"), no_move=True))
    assert (old2 / "paper_trades.csv").exists() and (tmp_path / "S2").is_dir()
    assert json.loads(pointer.read_text())["server"] == str(tmp_path / "S2")


def test_data_folder_refuses_the_code_folder_and_files(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr(paths, "POINTER", tmp_path / ".p")
    with pytest.raises(SystemExit):
        cli.cmd_data_folder(argparse.Namespace(path=str(tmp_path), server=None, no_move=False))
    f = tmp_path / "afile"
    f.write_text("x")
    with pytest.raises(SystemExit):
        cli.cmd_data_folder(argparse.Namespace(path=str(f), server=None, no_move=False))


def test_market_cache_and_trade_files_use_their_own_folders(tmp_path, monkeypatch):
    from signalbot import data, derivs

    monkeypatch.setattr(data, "MARKET_DIR", tmp_path / "server")
    monkeypatch.setattr(derivs, "MARKET_DIR", tmp_path / "server")
    assert data.cache_path("btcusdt", "1h") == tmp_path / "server" / "BTCUSDT_1h.csv"
    assert derivs._month_file("BTCUSDT", "2024-01") == tmp_path / "server" / "funding" / "BTCUSDT" / "2024-01.csv"
    from signalbot import ledger, learn, markets, settings, signals

    for p in (ledger.LEDGER_FILE, learn.PLAYBOOK_FILE, markets.WEEKEND_FILE, settings.SETTINGS_FILE, signals.STATE_FILE):
        assert p.parent == paths.HOME                              # AI-trade files all live in HOME, not in the server folder
