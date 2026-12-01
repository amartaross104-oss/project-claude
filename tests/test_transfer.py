"""Moving the AI-trade data between machines: zip export / import (never touches the real data folder)."""
import zipfile

import pytest

from signalbot import cli, paths, transfer


def make_home(root, files):
    root.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (root / name).write_text(text)
    return root


FILES = {"paper_trades.csv": "id,x\n1,2\n", "settings.json": '{"lot": 0.01}', "server_state.json": '{"daily": "2026-12-01"}'}


def test_export_import_round_trip(tmp_path):
    src = make_home(tmp_path / "laptop", FILES)
    names = transfer.export_zip(src, tmp_path / "out" / "data.zip")
    assert sorted(names) == sorted(FILES)
    dst = tmp_path / "phone"
    rep = transfer.import_zip(tmp_path / "out" / "data.zip", dst)
    assert sorted(rep["imported"]) == sorted(FILES) and not rep["skipped"] and not rep["rejected"]
    for name, text in FILES.items():
        assert (dst / name).read_text() == text


def test_export_skips_missing_files_and_market_data(tmp_path):
    src = make_home(tmp_path / "home", {"paper_trades.csv": "a", "BTCUSDT_1h.csv": "market", "task.log": "log"})
    names = transfer.export_zip(src, tmp_path / "d.zip")
    assert names == ["paper_trades.csv"]                         # market caches and logs do not travel
    with zipfile.ZipFile(tmp_path / "d.zip") as z:
        assert z.namelist() == ["paper_trades.csv"]


def test_import_never_overwrites_unless_asked(tmp_path):
    src = make_home(tmp_path / "a", {"paper_trades.csv": "NEW"})
    transfer.export_zip(src, tmp_path / "d.zip")
    dst = make_home(tmp_path / "b", {"paper_trades.csv": "OLD"})
    rep = transfer.import_zip(tmp_path / "d.zip", dst)
    assert rep["skipped"] == ["paper_trades.csv"] and (dst / "paper_trades.csv").read_text() == "OLD"
    rep = transfer.import_zip(tmp_path / "d.zip", dst, overwrite=True)
    assert rep["imported"] == ["paper_trades.csv"] and (dst / "paper_trades.csv").read_text() == "NEW"


def test_import_rejects_traversal_unknown_names_and_huge_entries(tmp_path, monkeypatch):
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("../escaped.txt", "x")
        z.writestr("/abs.txt", "x")
        z.writestr("sub/paper_trades.csv", "x")
        z.writestr("run_me.py", "print(1)")
        z.writestr("playbook.json", "{}")                       # the one legitimate member
    home = tmp_path / "work" / "home"
    rep = transfer.import_zip(evil, home)
    assert rep["imported"] == ["playbook.json"]
    assert sorted(rep["rejected"]) == sorted(["../escaped.txt", "/abs.txt", "sub/paper_trades.csv", "run_me.py"])
    assert sorted(p.name for p in home.iterdir()) == ["playbook.json"]
    assert not (tmp_path / "work" / "escaped.txt").exists() and not (tmp_path / "escaped.txt").exists()
    monkeypatch.setattr(transfer, "MAX_BYTES", 5)
    big = tmp_path / "big.zip"
    with zipfile.ZipFile(big, "w") as z:
        z.writestr("paper_trades.csv", "0123456789")
    rep = transfer.import_zip(big, tmp_path / "home2")
    assert rep["rejected"] == ["paper_trades.csv"] and not (tmp_path / "home2" / "paper_trades.csv").exists()


def test_cli_export_import_use_the_current_home_and_report_bad_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "HOME", make_home(tmp_path / "laptop", FILES))
    cli.main(["data-export", str(tmp_path / "d.zip")])
    assert "3 fail" in capsys.readouterr().out
    monkeypatch.setattr(paths, "HOME", tmp_path / "phone")
    cli.main(["data-import", str(tmp_path / "d.zip")])
    assert (tmp_path / "phone" / "paper_trades.csv").exists()
    cli.main(["data-import", str(tmp_path / "d.zip")])
    assert "Dilangkau" in capsys.readouterr().out                # second time: nothing overwritten
    with pytest.raises(SystemExit, match="tidak dijumpai"):
        cli.main(["data-import", str(tmp_path / "missing.zip")])
    notzip = tmp_path / "x.zip"
    notzip.write_text("not a zip")
    with pytest.raises(SystemExit, match="zip yang sah"):
        cli.main(["data-import", str(notzip)])
