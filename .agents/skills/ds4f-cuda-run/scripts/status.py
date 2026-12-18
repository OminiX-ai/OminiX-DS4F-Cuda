"""G1-only, read-only check. Distinguish a stopped process from an active unit."""
import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

MODEL = Path(__file__).resolve().parents[4]
DB = MODEL.parent / ".phase1/records/plan.json"
sys.path.insert(0, str(MODEL / "ops/phase1"))


def classify(phase, process, engine, gpu):
    if phase in {"BLOCKED", "REVIEW", "DONE", "NO_GAIN", "PAUSED"}:
        return phase
    if process in {"T", "t"}:
        return "DISPATCH_STOPPED"
    if process in {"", "Z", "X"}:
        return "DISPATCH_UNAVAILABLE"
    if phase == "WAIT_GPU":
        return "WAIT_GPU"
    if phase != "RUNNING":
        return phase
    if gpu["other_compute"]:
        return "GPU_CONFLICT"
    if not engine or gpu["own_compute"] != list(range(8)):
        return "CHECK_ENGINE_OR_LOADING"
    return "EIGHT_OWNED"


def pid(unit):
    return int(subprocess.check_output(
        ["systemctl", "--user", "show", "-p", "MainPID", "--value", "omx-" + unit],
        timeout=8, text=True).strip() or 0)


def main():
    if not DB.is_file():
        raise SystemExit("Live plan unavailable. Run on G1 from the deployed source tree.")
    from resources import snapshot
    state = json.loads(DB.read_text())
    process = pid("plan")
    try:
        status = Path(f"/proc/{process}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        status = ""
    engine = pid("phase1-engine")
    gpu = snapshot("phase1-engine")
    phase = state["phase"]
    print(json.dumps(dict(phase=phase, epoch=state["epoch"], run=state["current"].get("id"),
        next=state["current"].get("next"), plan_pid=process, process_state=status,
        engine_pid=engine, observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        since_transition_s=int(time.time()-state["updated"]), gpu=gpu,
        observation=classify(phase, status, engine, gpu)), ensure_ascii=False))


if __name__ == "__main__":
    main()
