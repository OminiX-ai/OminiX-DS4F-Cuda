#!/usr/bin/env bash
# Explicit controls for the tester containers. No unit installation or automatic restart.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
W=$PWD
P=$PWD/.phase1
s=submission
role=$(hostname)
case "$role:$W" in
 arena-agent:/workspace/submission/larry_cx) jobs=(agent1 mirror1 report1); plan=$P/campaigns/arena-gpu1-20261218/g1/records/plan.json ;;
 arena-gpu1:/scratch/submission/larry_cx) jobs=(bridge1 mirror1 telemetry1 plan1); plan=$P/records/plan.json ;;
 *) echo 'Use this command only from the assigned tester work root.' >&2; exit 2;;
esac
running() { tmux -L "$s" has-session -t "=$1" 2>/dev/null; }
start_job() {
    if ! running "$1"; then
        test -s "$P/jobs/$1.sh"
        tmux -L "$s" new-session -d -s "$1" -c "$W" "bash .phase1/jobs/$1.sh"
    fi
}
stop_job() {
    running "$1" || return 0
    local pid
    pid=$(tmux -L "$s" list-panes -t "=$1" -F '#{pane_pid}')
    /usr/bin/python3 -IB - "$pid" "$W" "$1" <<'PY'
from pathlib import Path
import os,sys,signal
pid=int(sys.argv[1])
fd=os.pidfd_open(pid)
cmd=Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0')
target={'plan1':'supervisor.py','telemetry1':'telemetry.py','agent1':'agent.py','mirror1':'arena_mirror.py','report1':'arena_report.py','bridge1':'link.py'}[sys.argv[3]]
if not any(a.startswith(os.fsencode(sys.argv[2]+'/OminiX-ds4f-Cuda/')) and a.endswith(os.fsencode('/'+target)) for a in cmd):
    raise SystemExit('not a confirmed project process')
signal.pidfd_send_signal(fd,signal.SIGTERM)
PY
    for i in {1..90}; do running "$1" || return 0; sleep 1; done
    echo "Timed out stopping $1" >&2
    return 1
}
case "${1:-status}" in
 status)
    for j in "${jobs[@]}"; do
        if running "$j"; then echo "$j running"; else echo "$j stopped"; fi
    done
    if test -s "$plan"; then
        /usr/bin/python3 -IB - "$plan" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
s=json.loads(p.read_text())
print(s['campaign'],s['phase'],s['epoch'],s.get('current'))
gpu=p.parent/'evidence/gpu-latest.json'
if gpu.exists():
    g=json.loads(gpu.read_text())
    print('last telemetry (not live)',{k:g[k] for k in ('ts','stage','own_compute','other_compute','used_MiB')})
PY
    fi;;
 pause)
    if [[ "$role" == arena-gpu1 ]]; then stop_job plan1; else echo "Pause the GPU plan first."; exit 2; fi;;
 stop)
    if [[ "$role" == arena-gpu1 ]]; then
        stop_job plan1
        stop_job telemetry1
        stop_job bridge1
        stop_job mirror1
    else
        stop_job agent1
        stop_job mirror1
        stop_job report1
    fi;;
 resume)
    test -s "$plan"
    /usr/bin/python3 -IB - "$plan" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]))
if p['campaign']!='arena-gpu1-20261218' or p['phase'] in ('BLOCKED','DONE','NO_GAIN','REVIEW'):
    raise SystemExit('Review campaign state and evidence before proceeding')
PY
    for j in "${jobs[@]}"; do start_job "$j"; done;;
 *) echo 'Usage: arena.sh status|pause|resume|stop' >&2; exit 2;;
esac
