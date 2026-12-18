#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh" opt
exec 8>"$P/run/plan.lock"
flock -n 8 || exit 0
exec python -B "$M/ops/phase1/supervisor.py"
