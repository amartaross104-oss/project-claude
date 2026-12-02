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


# ------------------------------------------------------------------------------ import via the Telegram bot
import io
import json as _json

import requests

from signalbot import notify

TOKEN = "123456:SECRET-TOKEN"


class FakeResp:
    def __init__(self, payload=None, content=b"", status=200, url=""):
        self.payload, self.content, self.status, self.url = payload, content, status, url

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(f"{self.status} Client Error: Unauthorized for url: {self.url}")

    def iter_content(self, n):
        yield self.content

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def telegram(monkeypatch, updates, content=b"", status=200):
    """Route requests.get like the Bot API (getUpdates / getFile / file download) and record the calls."""
    calls = []

    def fake_get(url, params=None, **kw):
        calls.append((url, params))
        if "/getUpdates" in url:
            return FakeResp({"ok": True, "result": updates}, status=status, url=url)
        if "/getFile" in url:
            return FakeResp({"ok": True, "result": {"file_path": "documents/file_7.zip"}}, url=url)
        assert "/file/bot" in url and url.endswith("documents/file_7.zip")
        return FakeResp(content=content, url=url)
    monkeypatch.setattr(notify.requests, "get", fake_get)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    return calls


def upd(uid, chat, name=None, size=1000, fid=None):
    msg = {"chat": {"id": chat}}
    if name:
        msg["document"] = {"file_id": fid or f"F{uid}", "file_name": name, "file_size": size}
    else:
        msg["text"] = "hai"
    return {"update_id": uid, "message": msg}


def zip_bytes(members):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n, t in members.items():
            z.writestr(n, t)
    return buf.getvalue()


def test_latest_document_ignores_strangers_wrong_names_and_big_files(monkeypatch):
    updates = [upd(10, 42, "signalbot-data-old.zip"),
               upd(12, 42, "signalbot-data-new.zip", fid="NEW"),
               upd(13, 99, "signalbot-data-evil.zip"),               # a stranger messaged the bot: newest, but not the owner
               upd(14, 42, "photo.jpg"), upd(15, 42, "signalbot-data-big.zip", size=50_000_000), upd(16, 42)]
    calls = telegram(monkeypatch, updates)
    doc = notify.latest_document(42)
    assert doc["file_id"] == "NEW" and doc["name"] == "signalbot-data-new.zip"
    assert calls[0][1]["offset"] == -100                             # newest 100 pending updates, not the oldest 100
    telegram(monkeypatch, [upd(1, 99, "signalbot-data-x.zip"), upd(2, 42, "notes.txt")])
    assert notify.latest_document(42) is None


def test_cli_import_from_telegram_end_to_end(tmp_path, monkeypatch, capsys):
    data = zip_bytes({"paper_trades.csv": "id,x\n1,2\n", "playbook.json": "{}"})
    calls = telegram(monkeypatch, [upd(5, 42, "signalbot-data-20261202.zip", size=len(data))], content=data)
    monkeypatch.setattr(paths, "HOME", tmp_path / "phone")
    cli.main(["data-import", "--from-telegram"])
    out = capsys.readouterr().out
    assert (tmp_path / "phone" / "paper_trades.csv").read_text() == "id,x\n1,2\n" and (tmp_path / "phone" / "playbook.json").exists()
    assert "Memuat turun signalbot-data-20261202.zip" in out and "paper_trades.csv" in out and TOKEN not in out
    assert [c[0].rsplit("/", 1)[-1] for c in calls] == ["getUpdates", "getFile", "file_7.zip"]
    cli.main(["data-import", "--from-telegram"])                    # second time: nothing is overwritten
    assert "Dilangkau" in capsys.readouterr().out


def test_cli_import_from_telegram_reports_when_nothing_was_sent(tmp_path, monkeypatch):
    telegram(monkeypatch, [])
    monkeypatch.setattr(paths, "HOME", tmp_path)
    with pytest.raises(SystemExit, match="Tiada fail signalbot-data"):
        cli.main(["data-import", "--from-telegram"])
    monkeypatch.delenv("TELEGRAM_CHAT_ID")
    with pytest.raises(SystemExit, match="TELEGRAM_CHAT_ID"):
        cli.main(["data-import", "--from-telegram"])


def test_telegram_errors_never_print_the_bot_token(tmp_path, monkeypatch):
    telegram(monkeypatch, [], status=401)
    monkeypatch.setattr(paths, "HOME", tmp_path)
    with pytest.raises(SystemExit) as e:
        cli.main(["data-import", "--from-telegram"])
    msg = str(e.value)
    assert msg.startswith("Ralat Telegram") and TOKEN not in msg and "<token>" in msg and "SECRET" not in msg


def test_a_malicious_zip_from_telegram_is_still_filtered(tmp_path, monkeypatch, capsys):
    data = zip_bytes({"../escaped.txt": "x", "run_me.py": "print(1)", "settings.json": "{}"})
    telegram(monkeypatch, [upd(5, 42, "signalbot-data-x.zip", size=len(data))], content=data)
    home = tmp_path / "work" / "home"
    monkeypatch.setattr(paths, "HOME", home)
    cli.main(["data-import", "--from-telegram"])
    assert sorted(p.name for p in home.iterdir()) == ["settings.json"] and not (tmp_path / "work" / "escaped.txt").exists()
    assert "DITOLAK" in capsys.readouterr().out


def test_data_import_needs_exactly_one_source(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "HOME", tmp_path)
    for argv in (["data-import"], ["data-import", "x.zip", "--from-telegram"]):
        with pytest.raises(SystemExit, match="SATU sahaja"):
            cli.main(argv)
