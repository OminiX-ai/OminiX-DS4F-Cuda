#!/usr/bin/env bash
# Non-interactive, hard-timeout foreground runner for single DS4F-1214 trials.
# Replaces the 90s TTY `continue` heartbeat while guaranteeing full process-group
# teardown and GPU release on normal exit, timeout, or signal.
set -euo pipefail
umask 077

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
WORK_ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)

exec python3 -B - "$WORK_ROOT" "$SCRIPT_DIR" "$@" <<'PY'
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="atomic_run.sh",
        description="Foreground hard-timeout atomic runner with process-group teardown.",
    )
    parser.add_argument("--run-id", required=True, help="Unique run identifier (e.g. p1-main-99420f1a-comm-01)")
    parser.add_argument("--timeout", type=int, default=1800, help="Hard wall-clock timeout in seconds (default: 1800)")
    parser.add_argument("--kill-after", type=int, default=30, help="Seconds between SIGTERM and SIGKILL on teardown")
    parser.add_argument("--work-root", default=None, help="Override work root (default: repo parent)")
    parser.add_argument("--no-gpu-check", action="store_true", help="Skip G1 8-GPU idle pre/post check")
    parser.add_argument("--allow-existing", action="store_true", help="Allow writing into an existing record directory")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to run (prefix with --)")
    args = parser.parse_args(argv)
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("missing command after --")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}", args.run_id):
        parser.error(f"invalid --run-id: {args.run_id!r}")
    if args.timeout <= 0 or args.kill_after <= 0:
        parser.error("--timeout and --kill-after must be positive integers")
    args.cmd = cmd
    return args


def check_gpu_idle(script_dir):
    res = subprocess.run(
        [sys.executable, "-B", str(Path(script_dir) / "resources.py")],
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    return res.returncode == 0, (res.stdout + res.stderr).strip()


def stop_arena_units(script_dir):
    if os.getenv("OMX_ARENA") != "1":
        return []
    stopped = []
    sys.path.insert(0, str(script_dir))
    try:
        import arena_runtime as ar
        for unit in ("gateway", "phase1-engine"):
            try:
                if ar.members(unit):
                    ar.stop(unit)
                    stopped.append(unit)
            except Exception as exc:
                stopped.append(f"{unit}:error:{exc}")
    except Exception as exc:
        stopped.append(f"arena_runtime:error:{exc}")
    return stopped


def find_tagged_linux_pids(run_id):
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return []
    needle = f"OMX_ATOMIC_RUN_ID={run_id}".encode()
    self_pid = os.getpid()
    found = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == self_pid:
            continue
        try:
            env_bytes = (entry / "environ").read_bytes().split(b"\0")
            if needle in env_bytes:
                found.append(pid)
        except OSError:
            pass
    return found


def kill_process_group(child, pgid, run_id, kill_after):
    def signal_targets(sig):
        sent_pg = False
        if pgid > 0:
            try:
                os.killpg(pgid, sig)
                sent_pg = True
            except ProcessLookupError:
                sent_pg = True
            except PermissionError:
                pass
        if not sent_pg and child is not None and child.poll() is None:
            try:
                os.kill(child.pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
        for pid in find_tagged_linux_pids(run_id):
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass

    def any_alive():
        if child is not None and child.poll() is None:
            return True
        if pgid > 0:
            try:
                os.killpg(pgid, 0)
                return True
            except (ProcessLookupError, PermissionError):
                pass
        return bool(find_tagged_linux_pids(run_id))

    signal_targets(signal.SIGTERM)
    deadline = time.monotonic() + kill_after
    while time.monotonic() < deadline:
        if not any_alive():
            return
        time.sleep(0.2)
    signal_targets(signal.SIGKILL)


def atomic_write_json(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    default_root = Path(sys.argv[1]).resolve()
    script_dir = Path(sys.argv[2]).resolve()
    args = parse_args(sys.argv[3:])

    work_root = Path(args.work_root).resolve() if args.work_root else default_root
    phase1_dir = work_root / ".phase1"
    run_dir = phase1_dir / "run"
    record_dir = phase1_dir / "records" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    lock_path = run_dir / "atomic.lock"
    lock_file = lock_path.open("a+")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"[atomic_run] ERROR: another atomic_run holds {lock_path}", file=sys.stderr, flush=True)
        return 2

    if record_dir.exists() and not args.allow_existing:
        print(f"[atomic_run] ERROR: record dir already exists: {record_dir}", file=sys.stderr, flush=True)
        return 2
    record_dir.mkdir(parents=True, exist_ok=True)
    meta_path = record_dir / "atomic.json"

    should_check_gpu = (not args.no_gpu_check) and (socket.gethostname() == "arena-gpu1")
    gpu_before = None
    if should_check_gpu:
        ok, detail = check_gpu_idle(script_dir)
        gpu_before = {"idle": ok, "detail": detail}
        if not ok:
            print(f"[atomic_run] ERROR: G1 GPUs not idle before start: {detail}", file=sys.stderr, flush=True)
            atomic_write_json(meta_path, {
                "run_id": args.run_id,
                "status": "rejected_gpu_busy",
                "gpu_before": gpu_before,
            })
            return 3

    started = time.time()
    meta = {
        "run_id": args.run_id,
        "host": socket.gethostname(),
        "work_root": str(work_root),
        "cmd": args.cmd,
        "timeout_s": args.timeout,
        "kill_after_s": args.kill_after,
        "started_at": started,
        "status": "running",
        "gpu_before": gpu_before,
    }
    atomic_write_json(meta_path, meta)

    child = None
    pgid = -1
    received_signal = None
    timed_out = False
    exit_code = None

    def handle_signal(signum, _frame):
        nonlocal received_signal
        received_signal = signum
        raise KeyboardInterrupt()

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, handle_signal)

    env = dict(os.environ)
    env["OMX_ATOMIC_RUN_ID"] = args.run_id

    try:
        child = subprocess.Popen(
            args.cmd,
            cwd=str(work_root),
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )
        pgid = child.pid
        try:
            exit_code = child.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            print(
                f"[atomic_run] TIMEOUT after {args.timeout}s for {args.run_id}; terminating process group {pgid}",
                file=sys.stderr,
                flush=True,
            )
            exit_code = 124
    except KeyboardInterrupt:
        sig_name = signal.Signals(received_signal).name if received_signal else "SIGINT"
        print(
            f"[atomic_run] SIGNAL {sig_name} for {args.run_id}; terminating process group {pgid}",
            file=sys.stderr,
            flush=True,
        )
        exit_code = 128 + (received_signal or signal.SIGINT)
    finally:
        if pgid > 0 or child is not None:
            kill_process_group(child, pgid, args.run_id, args.kill_after)
        if child is not None and child.poll() is None:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        arena_stopped = stop_arena_units(script_dir)
        gpu_after = None
        if should_check_gpu:
            ok, detail = check_gpu_idle(script_dir)
            gpu_after = {"idle": ok, "detail": detail}
        ended = time.time()
        meta.update({
            "ended_at": ended,
            "duration_s": round(ended - started, 3),
            "exit_code": exit_code,
            "timed_out": timed_out,
            "signal": received_signal,
            "arena_units_stopped": arena_stopped,
            "gpu_after": gpu_after,
            "status": "timeout" if timed_out else ("interrupted" if received_signal else ("ok" if exit_code == 0 else "failed")),
        })
        atomic_write_json(meta_path, meta)
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        finally:
            lock_file.close()

    return exit_code if exit_code is not None else 1


if __name__ == "__main__":
    sys.exit(main())
PY
