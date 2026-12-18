"""Project-owned subprocesses in the SSH contestant containers without systemd."""
import fcntl
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import time

from link import P, save

OPS = Path(__file__).resolve().parent
CHILDREN = {}


def marker(unit):
    if unit not in ("gateway", "phase1-engine"):
        raise ValueError("unknown arena unit")
    return P / "run" / (unit + ".json")


def tagged(pid, tag):
    if not tag or not str(pid).isdigit():
        return False
    try:
        data = Path("/proc", str(pid), "environ").read_bytes().split(b"\0")
        return ("OMX_JOB_ID=" + tag).encode() in data
    except (OSError, ValueError):
        return False


def state(unit):
    proc = CHILDREN.get(unit)
    if proc is not None:
        proc.poll()
    path = marker(unit)
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def owns(unit, pid):
    return tagged(pid, state(unit).get("tag"))


def mainpid(unit):
    info = state(unit)
    pid = info.get("pid", 0)
    return pid if tagged(pid, info.get("tag")) else 0


def members(unit):
    tag = state(unit).get("tag")
    if tag:
        return [int(p.name) for p in Path("/proc").iterdir()
                if p.name.isdigit() and tagged(p.name, tag)]
    return []


def spawn(unit, argv, logfile):
    with (P/"run"/(unit + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if members(unit):
            raise RuntimeError("existing arena unit " + unit)
        tag = secrets.token_hex(24)
        # Keep the tag across an interrupted launch so a subsequent stop can find children.
        save(marker(unit), dict(tag=tag, pid=0))
        with logfile.open("ab") as log:
            child = subprocess.Popen(argv, cwd=P.parent, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                     env=dict(os.environ, OMX_JOB_ID=tag))
        CHILDREN[unit] = child
        save(marker(unit), dict(tag=tag, pid=child.pid, created=time.time()))
        return child.pid


def stop(unit):
    info = state(unit)
    tag = info.get("tag")
    for sig, seconds in [(signal.SIGTERM, 30), (signal.SIGKILL, 5)]:
        for pid in members(unit):
            try:
                fd = os.pidfd_open(pid)
                try:
                    if tagged(pid, tag):
                        signal.pidfd_send_signal(fd, sig)
                finally:
                    os.close(fd)
            except ProcessLookupError:
                pass
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            if not members(unit):
                return
            time.sleep(.4)
    raise RuntimeError("arena processes have not exited: " + unit)


def launch(key, engine, args):
    if not re.fullmatch(r"p1-[a-z0-9-]+", key) or engine not in ("opt","base"):
        raise ValueError("invalid arena job")
    return spawn("phase1-engine", ["timeout","-k","45s","6h","bash",str(OPS/"engine.sh"),engine,*args],
                 P/"logs"/(key + ".log"))


def switch(action, unit):
    if action == "stop":
        return stop(unit)
    if action == "restart" and unit == "gateway":
        stop(unit)
        return spawn(unit, ["bash",str(OPS/"gateway.sh")], P/"logs/gateway.log")
    raise ValueError("unsupported arena action")

