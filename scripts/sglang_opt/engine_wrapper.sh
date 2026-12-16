#!/bin/bash
# Supervisor entry for the optimization engines. $1 = slot (trial|dev).
# The controller / dev_engine.py writes the launch script for the slot before starting the program.
set -euo pipefail
slot="${1:?slot}"
case "$slot" in trial|dev) ;; *) echo "invalid slot" >&2; exit 2 ;; esac
project_root="${DEEPSEEK_PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
output_root="${SGLANG_OPT_OUTPUT:-${project_root}/results/sglang-live}"
cmd="${output_root}/slots/${slot}/engine_cmd.sh"
[ -f "$cmd" ] || { echo "missing $cmd"; exit 2; }
exec /bin/bash "$cmd"
