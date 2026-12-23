"""Portable server: runs every job in ONE process, so the same code works on a phone (Termux), a VPS or a laptop.

Jobs (Malaysia time, UTC+8):
  auto    every hour (gold 1h / weekend crypto) or every 15 minutes with --gold-interval 15m, just after the bar closes
  daily   08:20: Donchian trend check + the account summary
  weekly  Sunday 21:00: profit/loss chart + Excel (sent to Telegram, saved in 'Laporan Mingguan')
Missed daily/weekly jobs are made up once when the server starts again (never on the very first start); missed auto checks
are not (a stale signal is worthless). A lock file keeps two servers from running on the same data folder.
"""
from __future__ import annotations

import json
import os
import socket
import threading
import time as _time
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

MYT = timezone(timedelta(hours=8))                       # Malaysia has no daylight saving time
LOCK_STALE_S = 180
BEAT_S = 30                                              # lock heartbeat while a long job runs
MAX_TRIES = 3                                            # daily/weekly jobs: tries before giving up for that day/week
RETRY_S = 600
LOG_LIMIT = 5_000_000


@dataclass
class Schedule:
    auto_step_s: int = 3600
    auto_delay_s: int = 120
    daily_at: str = "08:20"
    weekly_day: int = 6                                   # 0 = Monday ... 6 = Sunday
    weekly_at: str = "21:00"


def _hm(s: str) -> tuple[int, int]:
    h, m = s.split(":")
    return int(h), int(m)


def auto_slot(ts: float, sched: Schedule) -> int:
    """Identifier of the current auto-check slot; changes once per step, `auto_delay_s` after the bar closes."""
    return int((ts - sched.auto_delay_s) // sched.auto_step_s)


def daily_key(now: datetime, sched: Schedule) -> str | None:
    h, m = _hm(sched.daily_at)
    return now.strftime("%Y-%m-%d") if (now.hour, now.minute) >= (h, m) else None


def weekly_key(now: datetime, sched: Schedule) -> str:
    """Date of the most recent weekly slot (e.g. the last Sunday 21:00) at or before `now`."""
    h, m = _hm(sched.weekly_at)
    back = (now.weekday() - sched.weekly_day) % 7
    cand = datetime.combine(now.date() - timedelta(days=back), time(h, m), tzinfo=MYT)
    if cand > now:
        cand -= timedelta(days=7)
    return cand.strftime("%Y-%m-%d")


def init_state(state: dict, now: datetime, sched: Schedule) -> dict:
    """First start: do not fire daily/weekly jobs for moments that passed before the server existed."""
    if "daily" not in state:
        state["daily"] = daily_key(now, sched) or (now - timedelta(days=1)).strftime("%Y-%m-%d")
    state.setdefault("weekly", weekly_key(now, sched))
    return state


def _backing_off(state: dict, name: str, key: str, ts: float) -> bool:
    """A failed daily/weekly job waits RETRY_S before the next try (so a network blip does not skip a whole report)."""
    f = (state.get("fail") or {}).get(name)
    return bool(f and f.get("key") == key and f.get("next", 0) > ts)


def due_jobs(ts: float, state: dict, sched: Schedule) -> list[str]:
    now = datetime.fromtimestamp(ts, MYT)
    jobs = []
    wk = weekly_key(now, sched)
    if state.get("weekly") != wk and not _backing_off(state, "weekly", wk, ts):
        jobs.append("weekly")
    dk = daily_key(now, sched)
    if dk and state.get("daily") != dk and not _backing_off(state, "daily", dk, ts):
        jobs.append("daily")
    if state.get("auto_slot") != auto_slot(ts, sched):
        jobs.append("auto")
    return jobs


# ------------------------------------------------------------------------------------------------- lock + log
def _pid_dead_here(cur: dict) -> bool:
    """True when the lock was written by a process on THIS host that no longer exists (crash / reboot).
    POSIX only: on Windows os.kill(pid, 0) would TERMINATE the process."""
    if os.name != "posix" or cur.get("host") != socket.gethostname():
        return False
    try:
        os.kill(int(cur.get("pid")), 0)
    except ProcessLookupError:
        return True
    except (PermissionError, OSError, TypeError, ValueError):
        return False
    return False


def acquire_lock(path: Path, ts: float, force: bool = False) -> None:
    try:
        cur = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        cur = {}
    if cur and not force and ts - cur.get("beat", 0) < LOCK_STALE_S and cur.get("pid") != os.getpid() \
            and not _pid_dead_here(cur):
        raise RuntimeError(f"Server lain sudah berjalan pada folder data ini (hos {cur.get('host')}, pid {cur.get('pid')}). "
                           "Hentikannya dahulu, atau guna --force jika pasti ia sudah berhenti.")
    write_lock(path, ts)


def write_lock(path: Path, ts: float, started: float | None = None) -> None:
    """Atomic rewrite (temp file + replace): a reader must never see an empty or half-written lock, or it would think nobody holds it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "beat": ts, "started": started or ts})
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(payload)
    try:
        os.replace(tmp, path)
    except OSError:                                      # e.g. Windows refuses to replace a file that is open right now
        tmp.unlink(missing_ok=True)
        path.write_text(payload)


class Logger:
    def __init__(self, path: Path | None = None, echo=print):
        self.path, self.echo = path, echo

    def __call__(self, msg: str) -> None:
        line = f"{datetime.now(MYT):%Y-%m-%d %H:%M:%S} {msg}"
        self.echo(line)
        if self.path:
            try:
                p = Path(self.path)
                p.parent.mkdir(parents=True, exist_ok=True)
                if p.exists() and p.stat().st_size > LOG_LIMIT:
                    p.replace(p.with_suffix(".log.1"))
                with p.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except OSError:
                pass


class Server:
    def __init__(self, sched: Schedule, jobs: dict, home: Path, log=print, clock=_time.time, dry: bool = False):
        self.sched, self.jobs, self.home, self.log, self.clock = sched, jobs, Path(home), log, clock
        self.dry, self._mem = dry, {}                    # a dry run keeps its state in memory only: it must record nothing on disk
        self._done: dict[str, object] = {}               # job -> slot/day/week already handled by THIS process (independent of the state file)
        self.state_file = self.home / "server_state.json"
        self.lock_file = self.home / "server.lock"

    def load_state(self) -> dict:
        if self.dry:
            return self._mem
        try:
            return json.loads(self.state_file.read_text())
        except (OSError, ValueError):
            return {}

    def save_state(self, state: dict) -> None:
        if self.dry:
            self._mem = state
            return
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps(state, indent=1))

    def step(self, ts: float | None = None) -> list[str]:
        """Run every job that is due now (one failing job never stops the others). Returns the jobs that ran."""
        ts = self.clock() if ts is None else ts
        now = datetime.fromtimestamp(ts, MYT)
        state = init_state(self.load_state(), now, self.sched)
        ran = []
        keys = {"auto": auto_slot(ts, self.sched), "daily": daily_key(now, self.sched), "weekly": weekly_key(now, self.sched)}
        for name in due_jobs(ts, state, self.sched):
            if self._done.get(name) == keys[name]:       # the state file says "due" but this process already did it: never repeat
                if self._done.get("_warned_" + name) != keys[name]:
                    self._done["_warned_" + name] = keys[name]
                    self.log(f"[amaran] {name} sudah dijalankan untuk {keys[name]} tetapi fail state tidak mencatatnya; tidak diulang")
                continue
            slot = {"auto": "auto_slot"}.get(name, name)
            fail = state.setdefault("fail", {})
            try:
                self.jobs[name]()
            except Exception as e:                       # keep serving through network/data errors
                self.log(f"[error] {name}: {type(e).__name__}: {e}")
                prev = fail.get(name) or {}
                n = prev.get("n", 0) + 1 if prev.get("key") == keys[name] else 1
                if name != "auto" and n < MAX_TRIES:     # report jobs: try again in RETRY_S (a stale auto check is worthless)
                    fail[name] = {"key": keys[name], "n": n, "next": ts + RETRY_S}
                    self.log(f"[retry] {name}: percubaan {n}/{MAX_TRIES} gagal, cuba lagi dalam {RETRY_S // 60} minit")
                    continue
                fail.pop(name, None)
                state[slot] = keys[name]                 # give up for this slot / day / week
                self._done[name] = keys[name]
            else:
                ran.append(name)
                fail.pop(name, None)
                state[slot] = keys[name]
                self._done[name] = keys[name]
        if not state.get("fail"):
            state.pop("fail", None)
        self.save_state(state)
        if not self.dry and self.load_state().get("weekly") != state.get("weekly"):
            self.log("[error] server_state.json tidak boleh dibaca semula dengan nilai yang baru ditulis (cakera penuh / folder dikongsi?)")
        write_lock(self.lock_file, ts)
        return ran

    def serve(self, force: bool = False, announce=None, max_steps: int | None = None, sleep=_time.sleep,
              heartbeat: bool = True) -> None:
        acquire_lock(self.lock_file, self.clock(), force)
        self.log(f"server dimulakan (pid {os.getpid()}, hos {socket.gethostname()})")
        if announce:
            try:
                announce()
            except Exception as e:
                self.log(f"[error] announce: {e}")
        stop = threading.Event()

        def beat():                                      # a long job (training on a phone) must not make the lock look stale
            while not stop.wait(BEAT_S):
                try:
                    write_lock(self.lock_file, self.clock())
                except OSError:
                    pass

        hb = threading.Thread(target=beat, daemon=True)
        if heartbeat:
            hb.start()
        n = 0
        try:
            while max_steps is None or n < max_steps:
                ran = self.step()
                if ran:
                    self.log("selesai: " + ", ".join(ran))
                n += 1
                if max_steps is None or n < max_steps:
                    sleep(30)
        finally:
            stop.set()
            try:
                self.lock_file.unlink()
            except OSError:
                pass


def build_jobs(args, send, send_photo, home: Path, log=print) -> dict:
    """The real jobs (each reuses the same code as the scheduled tasks on Windows)."""
    from types import SimpleNamespace

    import pandas as pd

    from . import ledger
    from .account import daily_text
    from .auto import run_auto
    from .report import generate
    from .settings import load_account
    from .trend_cli import check_trend

    dry = args.dry_run

    DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
    wday = DAYS.index(getattr(args, "weekly_day", "sunday"))
    wh, wm = _hm(getattr(args, "weekly_time", "21:00"))

    def auto():
        now_myt = datetime.now(MYT)
        if now_myt.weekday() == wday and (now_myt.hour, now_myt.minute) >= (wh, wm):
            log("[auto] laporan mingguan sudah dihantar hari ini; tangguh signal baru sehingga esok 00:00 MYT")
            return
        run_auto(pd.Timestamp.now(tz="UTC"), send, persist=not dry, k=args.pairs, max_per_day=args.max_per_day,
                 gold_interval=args.gold_interval, stack=args.stack, log=log,
                 use_sop=not getattr(args, "no_sop", False),
                 cooldown_bars=getattr(args, "cooldown", None), styles=not getattr(args, "no_styles", False))                    # log -> server.log (stdout is lost in the background)

    def daily():
        ns = SimpleNamespace(symbols=["BTCUSDT", "ETHUSDT"], system="2", paper=True, notify=not dry, dry_run=dry, loop=False)
        check_trend(ns, send=send)
        send(daily_text(ledger.load(), load_account()))

    def weekly():
        res = generate(home / "Laporan Mingguan")
        send_photo(res["png"], res["text"])

    return {"auto": auto, "daily": daily, "weekly": weekly}


def announce_text(args, sched: Schedule) -> str:
    return (f"SERVER dimulakan pada {socket.gethostname()}. Autopilot setiap {sched.auto_step_s // 60} minit "
            f"(emas {args.gold_interval}), ringkasan harian {sched.daily_at}, laporan Ahad {sched.weekly_at} (waktu Malaysia).")
