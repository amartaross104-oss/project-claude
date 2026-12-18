"""Portable server: schedule logic, catch-up, retries, lock, heartbeat and job wiring. No network, no real data folder."""
import inspect
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from signalbot import cli, ledger, paths
from signalbot import server as S
from signalbot.server import MYT, Schedule, Server


def T(y, m, d, h=0, mi=0, s=0):
    return datetime(y, m, d, h, mi, s, tzinfo=MYT).timestamp()


def D(y, m, d, h=0, mi=0):
    return datetime(y, m, d, h, mi, tzinfo=MYT)


def pin_time(monkeypatch, y, m, d, h=10, mi=0):
    """Fix 'now' inside signalbot.server (Malaysia time) so a test never depends on the day it is run."""
    class Fixed(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(y, m, d, h, mi, tzinfo=tz or MYT)
    monkeypatch.setattr(S, "datetime", Fixed)


SCHED = Schedule()                                   # hourly auto, daily 08:20, Sunday 21:00 (Malaysia time)
# 2026-12-01 is a Tuesday; 2026-11-29 the Sunday before it
TUE = T(2026, 12, 1, 10, 0)


def make_server(tmp_path, jobs=None, sched=SCHED, clock=lambda: TUE):
    calls = []
    jobs = jobs or {n: (lambda n=n: calls.append(n)) for n in ("auto", "daily", "weekly")}
    logs = []
    return Server(sched, jobs, tmp_path, log=logs.append, clock=clock), calls, logs


# ------------------------------------------------------------------------------------------ pure schedule logic
def test_auto_slot_changes_two_minutes_after_the_hour():
    a = S.auto_slot(T(2026, 12, 1, 10, 1, 59), SCHED)
    assert S.auto_slot(T(2026, 12, 1, 10, 2, 0), SCHED) == a + 1
    assert S.auto_slot(T(2026, 12, 1, 11, 1, 59), SCHED) == a + 1
    assert S.auto_slot(T(2026, 12, 1, 11, 2, 0), SCHED) == a + 2
    fast = Schedule(auto_step_s=900, auto_delay_s=20)
    b = S.auto_slot(T(2026, 12, 1, 10, 0, 19), fast)
    assert S.auto_slot(T(2026, 12, 1, 10, 0, 20), fast) == b + 1
    assert S.auto_slot(T(2026, 12, 1, 10, 15, 19), fast) == b + 1
    assert S.auto_slot(T(2026, 12, 1, 10, 15, 20), fast) == b + 2


def test_daily_key_only_after_the_daily_time():
    assert S.daily_key(D(2026, 12, 1, 8, 19), SCHED) is None
    assert S.daily_key(D(2026, 12, 1, 8, 20), SCHED) == "2026-12-01"
    assert S.daily_key(D(2026, 12, 1, 23, 59), SCHED) == "2026-12-01"


def test_weekly_key_flips_exactly_at_sunday_2100():
    assert S.weekly_key(D(2026, 11, 29, 20, 59), SCHED) == "2026-11-22"
    assert S.weekly_key(D(2026, 11, 29, 21, 0), SCHED) == "2026-11-29"
    assert S.weekly_key(D(2026, 11, 30, 9, 0), SCHED) == "2026-11-29"      # Monday morning: still last Sunday's slot
    assert S.weekly_key(D(2026, 12, 1, 10, 0), SCHED) == "2026-11-29"
    assert S.weekly_key(D(2026, 11, 28, 23, 0), SCHED) == "2026-11-22"     # Saturday
    sat = Schedule(weekly_day=5, weekly_at="20:30")
    assert S.weekly_key(D(2026, 11, 28, 20, 29), sat) == "2026-11-21"
    assert S.weekly_key(D(2026, 11, 28, 20, 30), sat) == "2026-11-28"


def test_first_start_does_not_fire_jobs_for_the_past():
    st = S.init_state({}, D(2026, 12, 1, 10, 0), SCHED)
    assert S.due_jobs(TUE, st, SCHED) == ["auto"]                          # only the hourly check
    early = S.init_state({}, D(2026, 12, 1, 7, 0), SCHED)                  # started before 08:20: today's summary still due
    assert S.due_jobs(T(2026, 12, 1, 7, 0), early, SCHED) == ["auto"]
    assert "daily" in S.due_jobs(T(2026, 12, 1, 8, 20), early, SCHED)
    # init_state never overwrites an existing state
    kept = S.init_state({"daily": "2020-01-01", "weekly": "2020-01-05"}, D(2026, 12, 1, 10, 0), SCHED)
    assert kept == {"daily": "2020-01-01", "weekly": "2020-01-05"}


def test_missed_daily_and_weekly_are_made_up_once():
    st = {"daily": "2026-11-30", "weekly": "2026-11-22", "auto_slot": S.auto_slot(TUE, SCHED)}
    assert S.due_jobs(TUE, st, SCHED) == ["weekly", "daily"]
    st.update(daily="2026-12-01", weekly="2026-11-29")
    assert S.due_jobs(TUE, st, SCHED) == []


# ------------------------------------------------------------------------------------------------ Server.step
def test_step_runs_due_jobs_saves_state_and_is_idempotent(tmp_path):
    srv, calls, _ = make_server(tmp_path)
    assert srv.step(TUE) == ["auto"]                                      # first start: just the hourly check
    assert json.loads((tmp_path / "server_state.json").read_text())["auto_slot"] == S.auto_slot(TUE, SCHED)
    assert srv.step(TUE) == [] and srv.step(TUE + 60) == []              # 10:00-10:01 is still the slot that already ran
    assert srv.step(TUE + 130) == ["auto"]                                # 10:02:10 -> the 10:00 bar has had its 2-minute delay
    assert srv.step(TUE + 130 + 1800) == []                               # same slot all hour
    assert srv.step(TUE + 130 + 3600) == ["auto"]
    nxt_morning = T(2026, 12, 2, 8, 20, 30)
    assert srv.step(nxt_morning) == ["daily", "auto"]
    assert calls == ["auto", "auto", "auto", "daily", "auto"]
    assert (tmp_path / "server.lock").exists()                            # heartbeat written by every step


def test_server_restart_makes_up_a_missed_weekly_report(tmp_path):
    srv, calls, _ = make_server(tmp_path)
    srv.step(T(2026, 11, 28, 12, 0))                                      # Saturday, first start
    srv2, calls2, _ = make_server(tmp_path)                               # "phone was off over Sunday 21:00"
    ran = srv2.step(T(2026, 11, 30, 9, 0))
    assert "weekly" in ran and calls2.count("weekly") == 1
    assert "weekly" not in srv2.step(T(2026, 11, 30, 10, 5))


def test_failing_job_does_not_stop_the_others_and_auto_is_not_retried(tmp_path):
    def boom():
        raise RuntimeError("no network")
    srv, calls, logs = make_server(tmp_path, jobs={"auto": boom, "daily": lambda: calls.append("daily"), "weekly": lambda: None})
    (tmp_path / "server_state.json").write_text(json.dumps({"daily": "2026-11-30", "weekly": "2026-11-29"}))
    assert srv.step(TUE) == ["daily"]
    assert any("[error] auto: RuntimeError: no network" in m for m in logs)
    n = len(logs)
    assert srv.step(TUE + 60) == [] and len(logs) == n                    # a stale auto check is skipped, not retried
    assert "fail" not in json.loads((tmp_path / "server_state.json").read_text())


def test_report_job_retries_after_10_minutes_then_gives_up(tmp_path):
    tries = []

    def weekly():
        tries.append(1)
        raise OSError("wifi down")
    srv, _, logs = make_server(tmp_path, jobs={"auto": lambda: None, "daily": lambda: None, "weekly": weekly})
    (tmp_path / "server_state.json").write_text(json.dumps({"daily": "2026-12-01", "weekly": "2026-11-22"}))
    srv.step(TUE)
    assert len(tries) == 1 and any("[retry] weekly" in m for m in logs)
    srv.step(TUE + 30), srv.step(TUE + 599)
    assert len(tries) == 1                                                # backing off
    srv.step(TUE + 601)
    assert len(tries) == 2
    srv.step(TUE + 1300)
    assert len(tries) == 3                                                # MAX_TRIES reached: gives up for this week
    srv.step(TUE + 3000), srv.step(TUE + 3600)
    assert len(tries) == 3
    st = json.loads((tmp_path / "server_state.json").read_text())
    assert st["weekly"] == "2026-11-29" and "fail" not in st
    # next Sunday's slot is a fresh start
    srv.step(T(2026, 12, 6, 21, 1))
    assert len(tries) == 4


def test_retry_that_succeeds_marks_the_job_done(tmp_path):
    outcome = iter([OSError("blip"), None])

    def weekly():
        r = next(outcome)
        if r:
            raise r
    srv, _, _ = make_server(tmp_path, jobs={"auto": lambda: None, "daily": lambda: None, "weekly": weekly})
    (tmp_path / "server_state.json").write_text(json.dumps({"daily": "2026-12-01", "weekly": "2026-11-22"}))
    assert "weekly" not in srv.step(TUE)
    assert "weekly" in srv.step(TUE + 700)
    st = json.loads((tmp_path / "server_state.json").read_text())
    assert st["weekly"] == "2026-11-29" and "fail" not in st
    assert "weekly" not in srv.step(TUE + 5000)


def test_dry_run_ignores_and_never_writes_the_state_file(tmp_path):
    """Found on the phone: a first run had marked this hour as done, so a later --dry-run in the same hour did nothing."""
    live, _, _ = make_server(tmp_path)
    live.step(TUE)                                                         # a real run marks the slot done on disk
    saved = (tmp_path / "server_state.json").read_text()
    calls = []
    dry = Server(SCHED, {n: (lambda n=n: calls.append(n)) for n in ("auto", "daily", "weekly")}, tmp_path, log=lambda m: None,
                 clock=lambda: TUE, dry=True)
    assert dry.step(TUE) == ["auto"]                                       # runs although the disk says this slot is done
    assert dry.step(TUE) == [] and dry.step(TUE + 60) == []                # but not again within the same dry-run session
    assert (tmp_path / "server_state.json").read_text() == saved           # disk untouched
    fresh = tmp_path / "fresh"
    d2 = Server(SCHED, {"auto": lambda: None, "daily": lambda: None, "weekly": lambda: None}, fresh, log=lambda m: None, dry=True)
    d2.step(TUE)
    assert not (fresh / "server_state.json").exists()


# ----------------------------------------------------------------------------------------------------- lock
def write_foreign_lock(path, ts, host="other-host", pid=424242):
    path.write_text(json.dumps({"pid": pid, "host": host, "beat": ts, "started": ts}))


def test_second_server_is_refused_unless_forced_or_the_lock_is_stale(tmp_path):
    lock = tmp_path / "server.lock"
    write_foreign_lock(lock, TUE)
    with pytest.raises(RuntimeError, match="Server lain"):
        S.acquire_lock(lock, TUE + 60)
    S.acquire_lock(lock, TUE + 60, force=True)
    assert json.loads(lock.read_text())["pid"] == os.getpid()
    write_foreign_lock(lock, TUE)
    S.acquire_lock(lock, TUE + S.LOCK_STALE_S + 1)                         # heartbeat stopped long ago
    S.acquire_lock(lock, TUE + S.LOCK_STALE_S + 2)                         # our own lock is always fine


@pytest.mark.skipif(os.name != "posix", reason="pid check is POSIX only (os.kill(pid, 0) would terminate on Windows)")
def test_lock_left_by_a_dead_process_on_this_host_is_taken_over_at_once(tmp_path):
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    lock = tmp_path / "server.lock"
    write_foreign_lock(lock, TUE, host=socket.gethostname(), pid=p.pid)
    S.acquire_lock(lock, TUE + 5)                                          # fresh heartbeat but the process is gone
    other = tmp_path / "other.lock"
    write_foreign_lock(other, TUE, host="some-other-host", pid=p.pid)      # a dead pid on ANOTHER host proves nothing
    with pytest.raises(RuntimeError):
        S.acquire_lock(other, TUE + 5)
    alive = tmp_path / "alive.lock"
    write_foreign_lock(alive, TUE, host=socket.gethostname(), pid=os.getppid() or 1)
    with pytest.raises(RuntimeError):                                      # a live process on this host still blocks
        S.acquire_lock(alive, TUE + 5)


def test_pid_check_is_skipped_off_posix(monkeypatch):
    called = []
    monkeypatch.setattr(S.os, "name", "nt")
    monkeypatch.setattr(S.os, "kill", lambda *a: called.append(a))
    assert S._pid_dead_here({"host": socket.gethostname(), "pid": 1}) is False
    assert not called                                                      # os.kill(pid, 0) would kill the process on Windows


# ------------------------------------------------------------------------------------------------ serve loop
def test_serve_announces_sleeps_30s_and_removes_its_lock(tmp_path):
    srv, calls, _ = make_server(tmp_path)
    slept, announced = [], []
    srv.serve(announce=lambda: announced.append(1), max_steps=3, sleep=slept.append, heartbeat=False)
    assert announced == [1] and slept == [30, 30] and calls == ["auto"]
    assert not (tmp_path / "server.lock").exists()


def test_serve_refuses_to_start_and_leaves_the_other_servers_lock_alone(tmp_path):
    srv, calls, _ = make_server(tmp_path)
    write_foreign_lock(tmp_path / "server.lock", TUE)
    with pytest.raises(RuntimeError):
        srv.serve(max_steps=1, heartbeat=False)
    assert calls == [] and json.loads((tmp_path / "server.lock").read_text())["pid"] == 424242


def test_announce_failure_does_not_stop_the_server(tmp_path):
    srv, calls, logs = make_server(tmp_path)

    def bad():
        raise OSError("telegram down")
    srv.serve(announce=bad, max_steps=1, heartbeat=False)
    assert calls == ["auto"] and any("[error] announce" in m for m in logs)


def test_heartbeat_keeps_the_lock_fresh_during_a_long_job(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "BEAT_S", 0.02)
    seen = []

    def slow_auto():
        lock = tmp_path / "server.lock"
        seen.append(json.loads(lock.read_text())["beat"])
        time.sleep(0.3)
        seen.append(json.loads(lock.read_text())["beat"])
    srv = Server(SCHED, {"auto": slow_auto, "daily": lambda: None, "weekly": lambda: None}, tmp_path, log=lambda m: None)
    srv.serve(max_steps=1)
    assert seen[1] > seen[0]


def test_logger_writes_a_file_and_rotates(tmp_path, monkeypatch):
    echo = []
    log = S.Logger(tmp_path / "logs" / "server.log", echo=echo.append)
    log("halo")
    assert "halo" in (tmp_path / "logs" / "server.log").read_text() and echo and echo[0].endswith("halo")
    monkeypatch.setattr(S, "LOG_LIMIT", 10)
    log("a long second line")
    log("third")
    assert (tmp_path / "logs" / "server.log.1").exists()


def test_announce_text_is_ascii_and_mentions_the_schedule():
    t = S.announce_text(SimpleNamespace(gold_interval="15m"), Schedule(auto_step_s=900))
    assert t.isascii() and "15 minit" in t and "08:20" in t and "21:00" in t


# ----------------------------------------------------------------------------------- job wiring (real signatures)
def strict(real, record):
    """A stand-in that fails if it is called in a way the REAL function would not accept (catches signature drift)."""
    sig = inspect.signature(real)

    def fake(*a, **kw):
        sig.bind(*a, **kw)
        record.append((a, kw))
    return fake


@pytest.mark.parametrize("dry", [False, True])
def test_build_jobs_calls_the_real_functions_correctly(tmp_path, monkeypatch, dry):
    from signalbot import auto, report, settings, trend_cli
    from signalbot.account import Account

    pin_time(monkeypatch, 2026, 12, 15)                                    # a Tuesday: not the weekly-report evening
    rec = {"auto": [], "trend": [], "gen": []}
    monkeypatch.setattr(auto, "run_auto", strict(auto.run_auto, rec["auto"]))
    monkeypatch.setattr(trend_cli, "check_trend", strict(trend_cli.check_trend, rec["trend"]))

    def gen(*a, **kw):
        inspect.signature(report.generate).bind(*a, **kw)
        rec["gen"].append((a, kw))
        return {"png": "w.png", "text": "ringkasan"}
    monkeypatch.setattr(report, "generate", gen)
    monkeypatch.setattr(ledger, "load", lambda *a, **k: pd.DataFrame(columns=ledger.COLUMNS))   # never the real ledger
    monkeypatch.setattr(settings, "load_account", lambda: Account())
    sent, photos = [], []
    args = SimpleNamespace(dry_run=dry, pairs=2, max_per_day=6, gold_interval="15m", stack=3)
    logged = []
    jobs = S.build_jobs(args, sent.append, lambda p, c: photos.append((p, c)), tmp_path, log=logged.append)
    assert set(jobs) == {"auto", "daily", "weekly"}

    jobs["auto"]()
    (a, kw), = rec["auto"]
    assert a[1] == sent.append or a[1].__self__ is sent                    # the same send function goes through
    assert kw["gold_interval"] == "15m" and kw["stack"] == 3 and kw["k"] == 2 and kw["persist"] is (not dry)
    assert kw["log"].__self__ is logged                                    # autopilot lines/errors reach server.log

    jobs["daily"]()
    (a, kw), = rec["trend"]
    ns = a[0]
    assert ns.symbols == ["BTCUSDT", "ETHUSDT"] and ns.system == "2" and ns.paper is True
    assert ns.notify is (not dry) and ns.dry_run is dry                    # same flags as run_trend.cmd (minus --notify in dry-run)
    assert kw["send"].__self__ is sent
    assert len(sent) == 1 and sent[0].isascii() and "RINGKASAN HARIAN" in sent[0]

    jobs["weekly"]()
    (a, kw), = rec["gen"]
    assert a[0] == tmp_path / "Laporan Mingguan" and photos == [("w.png", "ringkasan")]


# ------------------------------------------------------------------------------------------ CLI -> Schedule
class FakeServer:
    seen = {}
    fail = False

    def __init__(self, sched, jobs, home, log=print, **kw):
        FakeServer.seen = {"sched": sched, "jobs": jobs, "home": home}

    def serve(self, force=False, announce=None, max_steps=None, **kw):
        FakeServer.seen.update(force=force, announce=announce, steps=max_steps)
        if FakeServer.fail:
            raise RuntimeError("Server lain sudah berjalan")


def test_cli_server_maps_flags_to_the_schedule(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "HOME", tmp_path)
    monkeypatch.setattr(S, "Server", FakeServer)
    monkeypatch.setattr(S, "build_jobs", lambda *a, **k: {"auto": None})
    cli.main(["server", "--gold-interval", "15m", "--weekly-day", "saturday", "--weekly-time", "20:30",
              "--daily-time", "07:45", "--force", "--no-announce", "--steps", "1"])
    s = FakeServer.seen
    assert s["sched"] == Schedule(auto_step_s=900, auto_delay_s=20, daily_at="07:45", weekly_day=5, weekly_at="20:30")
    assert s["force"] is True and s["announce"] is None and s["steps"] == 1 and s["home"] == tmp_path
    cli.main(["server", "--dry-run", "--steps", "1"])
    s = FakeServer.seen
    assert s["sched"] == Schedule() and s["force"] is False and s["announce"] is None      # dry-run never announces


def test_cli_server_default_announces_and_lock_error_is_a_clean_exit(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "HOME", tmp_path)
    monkeypatch.setattr(S, "Server", FakeServer)
    monkeypatch.setattr(S, "build_jobs", lambda *a, **k: {})
    cli.main(["server", "--steps", "1"])
    assert callable(FakeServer.seen["announce"])
    monkeypatch.setattr(FakeServer, "fail", True)
    with pytest.raises(SystemExit, match="Server lain"):
        cli.main(["server", "--steps", "1"])


def test_cli_server_dry_run_end_to_end_with_stub_jobs(tmp_path, monkeypatch, capsys):
    """The real Server, lock, state and log files in a temp folder; jobs stubbed (no network)."""
    monkeypatch.setattr(paths, "HOME", tmp_path)
    ran = []
    monkeypatch.setattr(S, "build_jobs", lambda *a, **k: {n: (lambda n=n: ran.append(n)) for n in ("auto", "daily", "weekly")})
    cli.main(["server", "--dry-run", "--steps", "1"])
    assert ran == ["auto"]
    log = (tmp_path / "server.log").read_text()
    assert "server dimulakan" in log and "selesai: auto" in log
    assert not (tmp_path / "server_state.json").exists() and not (tmp_path / "server.lock").exists()   # dry run records nothing


# ------------------------------------------------------------------------------- scripts/termux/run_server.sh
@pytest.mark.skipif(not __import__("shutil").which("bash"), reason="needs bash")
def test_termux_runner_requires_credentials_but_never_prints_them(tmp_path):
    import shutil
    from pathlib import Path

    repo = Path(__file__).resolve().parent.parent
    (tmp_path / "scripts" / "termux").mkdir(parents=True)
    script = tmp_path / "scripts" / "termux" / "run_server.sh"
    shutil.copy(repo / "scripts" / "termux" / "run_server.sh", script)      # copied so a real .venv in the repo is not activated
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "python").write_text('#!/bin/sh\necho "ARGS: $*"\necho "TOKEN: ${TELEGRAM_BOT_TOKEN:+set}"\n')
    (fake / "python").chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    env = {"HOME": str(home), "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}"}

    def run(*args):
        return subprocess.run(["bash", str(script), *args], env=env, capture_output=True, text=True)

    r = run("--steps", "1")                                                  # nothing configured
    assert r.returncode != 0 and "TELEGRAM_BOT_TOKEN" in r.stderr and "ARGS" not in r.stdout
    (home / ".signalbot.env").write_text("export TELEGRAM_BOT_TOKEN=SECRET123\n")
    r = run("--steps", "1")                                                  # token but no chat id
    assert r.returncode != 0 and "TELEGRAM_CHAT_ID" in r.stderr
    assert "SECRET123" not in r.stdout + r.stderr
    (home / ".signalbot.env").write_text("export TELEGRAM_BOT_TOKEN=SECRET123\nexport TELEGRAM_CHAT_ID=42\n")
    r = run("--gold-interval", "15m", "--stack", "3")
    assert r.returncode == 0 and "ARGS: -m signalbot server --gold-interval 15m --stack 3" in r.stdout
    assert "TOKEN: set" in r.stdout and "SECRET123" not in r.stdout + r.stderr
    (home / ".signalbot.env").unlink()
    r = run("--dry-run", "--steps", "1")                                     # a dry run needs no credentials
    assert r.returncode == 0 and "ARGS: -m signalbot server --dry-run --steps 1" in r.stdout and "TOKEN: set" not in r.stdout


@pytest.mark.skipif(not __import__("shutil").which("bash"), reason="needs bash")
def test_termux_cli_runner_loads_credentials_and_passes_arguments(tmp_path):
    import shutil
    from pathlib import Path

    repo = Path(__file__).resolve().parent.parent
    (tmp_path / "scripts" / "termux").mkdir(parents=True)
    script = tmp_path / "scripts" / "termux" / "run_cli.sh"
    shutil.copy(repo / "scripts" / "termux" / "run_cli.sh", script)
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "python").write_text('#!/bin/sh\necho "ARGS: $*"\necho "TOKEN: ${TELEGRAM_BOT_TOKEN:+set} CHAT: ${TELEGRAM_CHAT_ID:+set}"\n')
    (fake / "python").chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    (home / ".signalbot.env").write_text("export TELEGRAM_BOT_TOKEN=SECRET123\nexport TELEGRAM_CHAT_ID=42\n")
    env = {"HOME": str(home), "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}"}
    r = subprocess.run(["bash", str(script), "data-import", "--from-telegram"], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "ARGS: -m signalbot data-import --from-telegram" in r.stdout
    assert "TOKEN: set CHAT: set" in r.stdout and "SECRET123" not in r.stdout + r.stderr


def test_lock_file_is_never_seen_half_written(tmp_path):
    """The heartbeat thread rewrites the lock every 30 s while another process may read it (acquire_lock): a plain truncate-then-write
    lets the reader see an empty file and conclude that nobody holds the lock. The rewrite must be atomic."""
    import threading
    lock = tmp_path / "server.lock"
    S.write_lock(lock, 1.0)
    stop = threading.Event()

    def hammer():
        i = 0
        while not stop.is_set():
            i += 1
            S.write_lock(lock, float(i))
    t = threading.Thread(target=hammer)
    t.start()
    try:
        for _ in range(4000):
            assert "beat" in json.loads(lock.read_text())              # raises if it ever sees an empty or partial file
    finally:
        stop.set()
        t.join()


def test_autopilot_is_deferred_only_after_the_weekly_report_time_on_report_day(tmp_path, monkeypatch):
    """After the weekly report has been sent (Sunday 21:00 MYT by default) no new autopilot run happens until 00:00 the next day."""
    from signalbot import auto

    calls, logged = [], []
    monkeypatch.setattr(auto, "run_auto", lambda *a, **k: calls.append(k))

    def jobs_for(day, at):
        args = SimpleNamespace(dry_run=True, pairs=2, max_per_day=3, gold_interval="15m", stack=1, weekly_day=day, weekly_time=at)
        return S.build_jobs(args, lambda m: None, lambda p, c: None, tmp_path, log=logged.append)

    def runs(jobs, y, m, d, h, mi):
        pin_time(monkeypatch, y, m, d, h, mi)
        calls.clear()
        jobs["auto"]()
        return bool(calls)

    sunday = jobs_for("sunday", "21:00")
    assert runs(sunday, 2026, 12, 20, 20, 59) is True                      # Sunday, before the report
    assert runs(sunday, 2026, 12, 20, 21, 0) is False                      # report time reached
    assert any("tangguh" in m for m in logged)                             # and it says why in server.log
    assert runs(sunday, 2026, 12, 20, 23, 59) is False
    assert runs(sunday, 2026, 12, 21, 0, 0) is True                        # Monday 00:00: back to normal
    assert runs(sunday, 2026, 12, 18, 22, 0) is True                       # Friday evening is never deferred
    saturday = jobs_for("saturday", "20:30")                                # follows --weekly-day / --weekly-time
    assert runs(saturday, 2026, 12, 19, 20, 29) is True and runs(saturday, 2026, 12, 19, 20, 30) is False
    assert runs(saturday, 2026, 12, 20, 22, 0) is True                     # Sunday is a normal day for this schedule


def test_a_job_is_never_repeated_even_if_the_state_file_does_not_remember_it(tmp_path):
    """Phone incident 13 Dec: the weekly report ran on every 30 s step for 2 h (276 times). Whatever stops the state file from
    remembering, this process must not send the same report twice."""
    from datetime import datetime
    from signalbot import server as S

    calls, logs = [], []
    jobs = {n: (lambda n=n: calls.append(n)) for n in ("auto", "daily", "weekly")}
    t = [datetime(2026, 12, 13, 21, 0, 5, tzinfo=S.MYT).timestamp()]
    srv = S.Server(S.Schedule(), jobs, tmp_path, log=logs.append, clock=lambda: t[0])
    srv.save_state = lambda state: None                  # the state is never persisted
    srv.load_state = lambda: {"daily": "2026-12-13", "weekly": "2026-12-06", "auto_slot": 0}
    for _ in range(20):
        srv.step()
        t[0] += 32
    assert calls.count("weekly") == 1
    assert sum("tidak diulang" in m and "weekly" in m for m in logs) == 1   # warned once, not on every step


def test_unreadable_state_after_saving_is_reported(tmp_path):
    from datetime import datetime
    from signalbot import server as S

    logs = []
    t = datetime(2026, 12, 15, 10, 0, tzinfo=S.MYT).timestamp()
    srv = S.Server(S.Schedule(), {"auto": lambda: None, "daily": lambda: None, "weekly": lambda: None}, tmp_path,
                   log=logs.append, clock=lambda: t)
    srv.save_state = lambda state: None
    srv.step()
    assert any("tidak boleh dibaca semula" in m for m in logs)
