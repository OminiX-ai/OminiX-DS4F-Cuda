#!/bin/bash
# Recreate only the current user's units on an already provisioned host.
set -euo pipefail
umask 077
HOMEBASE=$(cd -- "$(dirname "$0")/../../.." && pwd)
cd "$HOMEBASE"
[[ "$HOMEBASE" =~ ^/[a-zA-Z0-9_./-]+$ ]] || exit 2
R=$HOMEBASE/OminiX-ds4f-Cuda
P=$HOMEBASE/.phase1
TLS_DIR=$P/tls
case "$HOMEBASE" in
    /workspace/submission/larry_cx|/scratch/submission/larry_cx) TLS_DIR=${HOMEBASE%/submission/larry_cx}/.submission-private/tls ;;
esac
unitsdir=$HOME/.config/systemd/user
case "${1:-}" in
   c0) units=(omx-agent);;
   g1) units=(omx-bridge omx-telemetry omx-recheck omx-plan);;
   *) echo 'services.sh c0|g1 status|install|start|pause|resume' >&2; exit 2;;
esac
makeunit(){
    local name=$1 command=$2 tmp
    tmp=$(mktemp "$unitsdir/.omx-$name.XXXXXX")
    cat > "$tmp" <<EOF
[Unit]
Description=OminiX 1214 $name
StartLimitIntervalSec=1800
StartLimitBurst=3
[Service]
WorkingDirectory=$HOMEBASE
ExecStart=$command
Restart=on-failure
RestartSec=12
TimeoutStopSec=30
KillMode=control-group
UMask=0077
StandardOutput=append:$P/logs/$name.log
StandardError=inherit
[Install]
WantedBy=default.target
EOF
    mv "$tmp" "$unitsdir/omx-$name.service"
}
case "${2:-status}" in
  status)
    loginctl show-user "$USER" -p Linger
    systemctl --user show "${units[@]}" -p Id -p ActiveState -p MainPID -p Result -p UnitFileState
    if [[ "$1" == g1 && -f "$P/records/plan.json" ]]; then
        python3 -c 'import json; s=json.load(open(".phase1/records/plan.json"));print(s["phase"],s["current"])'
    fi;;
  install)
    for f in local.key local.pem peer.pem auth.json; do test -r "$TLS_DIR/$f"; done
    mkdir -p "$unitsdir" "$P"/{run,records,logs,inbox,outbox}
    if [[ "$1" == c0 ]]; then
        test -x "$P/cpuenv/bin/python"
        makeunit agent "$P/cpuenv/bin/python -B $R/tests/phase1/tools/agent.py"
    else
        test -x "$P/optenv/bin/python"
        test -x "$P/baseenv/bin/python"
        test -x "$R/target/debug/ominix-ds4f-cuda"
        test -r "$TLS_DIR/engine.key"
        makeunit bridge "/usr/bin/python3 -B $R/ops/phase1/link.py serve"
        makeunit telemetry "/usr/bin/python3 -B $R/ops/phase1/telemetry.py"
        makeunit recheck "/usr/bin/python3 -B $R/ops/phase1/recheck.py"
        makeunit plan "/bin/bash $R/ops/phase1/run.sh"
        makeunit gateway "/bin/bash $R/ops/phase1/gateway.sh"
    fi
    systemctl --user daemon-reload
    systemctl --user enable "${units[@]}";;
  start|resume)
    if [[ "$1" == g1 && "$2" == resume ]]; then
        pid=$(systemctl --user show -p MainPID --value omx-plan)
        if [[ "$pid" =~ ^[1-9][0-9]*$ && -r "/proc/$pid/stat" ]]; then
            state=$(awk '{print $3}' "/proc/$pid/stat")
            if [[ "$state" == T ]]; then
                systemctl --user kill --kill-whom=main --signal=SIGCONT omx-plan
            elif [[ "$state" == t ]]; then
                echo "Plan is under debugger control. Check the debugging session." >&2
                exit 3
            fi
        fi
    fi
    systemctl --user start "${units[@]}";;
  pause)
    if [[ "$1" == g1 ]]; then
        systemctl --user stop omx-recheck omx-plan
    else
        systemctl --user stop omx-agent
    fi;;
  *) exit 2;;
esac
