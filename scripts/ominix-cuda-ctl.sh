#!/usr/bin/env bash
# ==============================================================================
# ominix-cuda-ctl.sh — Single-Node 8xSM120 Controller for OminiX-DS4F-Cuda
#                      DeepSeek-V4.1-Flash-1214 (SGLang SM120 + Native Rust OASP)
#
# Mirrors `OminiX-DS4F-Ascend/scripts/ominix-ascend-ctl.sh` for side-by-side
# topology switching and benchmark parity:
#
# Topologies (8x RTX PRO 6000 Blackwell 96 GB, Dual-NUMA PCIe Gen5):
#   perf        DP1 / TP8 / EP8 — lowest C=1 latency & C<=16 interactive champion
#   throughput  DP2 / TP4 / EP4 — dual-NUMA isolated (zero cross-UPI traffic; Ascend DP2 match)
#   dp8         DP8 / TP1 / EP8 — max concurrency & 266M CakeMix KV pool champion
#
# Commands:
#   start <perf|throughput|dp8>   Launch engine (+ sgl-router for DP2/DP8) + Rust OASP GW
#   stop                          Gracefully stop all components and wait for 8/8 GPU idle
#   switch <perf|throughput|dp8>  Atomic stop + 15s PCIe/thermal cooldown + start
#   status                        Show running PIDs, active topology, endpoints & KV stats
#   logs [engine|router|oasp]     Tail component logs
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL_PATH="${DEEPSEEK_MODEL_PATH:-/models/DeepSeek-V4.1-Flash-1214}"
MODEL_ID="${OMX_MODEL_ID:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
PYTHON_BIN="${SGLANG_PYTHON:-/opt/sglang/bin/python3}"
ROUTER_BIN="${SGLANG_ROUTER_BIN:-/opt/sglang/bin/sgl-router}"
GW_BIN="${OMX_GATEWAY_BIN:-${ROOT_DIR}/target/release/ominix-ds4f-cuda}"
AUTH_CFG="${OMX_AUTH_CONFIG:-${ROOT_DIR}/configs/auth-dev.json}"

API_HOST="${OMX_HOST:-127.0.0.1}"
ENGINE_PORT="${OMX_ENGINE_PORT:-30001}"
ROUTER_PORT="${OMX_ROUTER_PORT:-8000}"
OASP_PORT="${OMX_OASP_PORT:-18193}"
CONTEXT_LEN="${OMX_CONTEXT_LEN:-262144}"
SCHEDULE_POLICY="${OMX_SCHEDULE_POLICY:-}"
MAX_TOTAL_TOKENS="${OMX_MAX_TOTAL_TOKENS:-}"
COOLDOWN_SECS="${OMX_COOLDOWN_SECS:-15}"

LOG_DIR="${OMX_LOG_DIR:-${ROOT_DIR}/logs}"
STATE_FILE="${LOG_DIR}/.active_cuda_mode"
ENGINE_PID_FILE="${LOG_DIR}/sglang-engine.pid"
ROUTER_PID_FILE="${LOG_DIR}/sgl-router.pid"
OASP_PID_FILE="${LOG_DIR}/oasp-gateway.pid"
LOCK_FILE="${OMX_LOCK_FILE:-/tmp/ominix-cuda-ctl.lock}"

mkdir -p "$LOG_DIR"

acquire_lock() {
  exec 9>"$LOCK_FILE"
  if ! flock -n 9; then
    echo "ERROR: Another ominix-cuda-ctl.sh operation is in progress." >&2
    exit 1
  fi
}

is_pid_alive() {
  local pf="$1"
  if [[ -f "$pf" ]]; then
    local pid
    pid="$(cat "$pf" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  fi
  return 1
}

stop_one() {
  local name="$1" pf="$2"
  if is_pid_alive "$pf"; then
    local pid
    pid="$(cat "$pf")"
    echo "Stopping ${name} (PID ${pid})..."
    kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
      if ! kill -0 "$pid" 2>/dev/null; then
        break
      fi
      sleep 0.5
    done
    if kill -0 "$pid" 2>/dev/null; then
      kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    fi
  fi
  rm -f "$pf"
}

wait_gpus_idle() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return 0
  fi
  echo "Verifying 8/8 GPUs are idle (<200 MiB)..."
  for _ in $(seq 1 30); do
    local max_mb
    max_mb="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | awk 'BEGIN{m=0} {if($1+0>m) m=$1+0} END{print m}')"
    if [[ "${max_mb:-0}" -lt 200 ]]; then
      echo "All GPUs idle (max=${max_mb:-0} MiB)."
      return 0
    fi
    sleep 1
  done
  echo "WARNING: GPUs still show >200 MiB after stop." >&2
}

stop_all() {
  stop_one "oasp-gateway" "$OASP_PID_FILE"
  stop_one "sgl-router" "$ROUTER_PID_FILE"
  stop_one "sglang-engine" "$ENGINE_PID_FILE"
  rm -f "${ROOT_DIR}/.cache/oasp.sock" "$STATE_FILE"
  wait_gpus_idle
}

ensure_auth_config() {
  if [[ ! -f "$AUTH_CFG" ]]; then
    mkdir -p "$(dirname "$AUTH_CFG")"
    cat >"$AUTH_CFG" <<'JSON'
[
  {
    "token": "dev-local-token",
    "principal": "dev-local",
    "max_priority": 255,
    "max_pinned_tokens": 2097152
  }
]
JSON
    echo "Created default local dev auth config at ${AUTH_CFG}"
  fi
}

wait_http() {
  local url="$1" timeout_s="${2:-900}" label="$3" pid_file="${4:-}"
  local start_ts
  start_ts="$(date +%s)"
  while true; do
    if curl -fsS --max-time 3 "$url" >/dev/null 2>&1; then
      echo "${label} ready (${url})."
      return 0
    fi
    if [[ -n "$pid_file" ]] && ! is_pid_alive "$pid_file"; then
      echo "ERROR: ${label} process exited prematurely." >&2
      return 1
    fi
    local now_ts
    now_ts="$(date +%s)"
    if (( now_ts - start_ts >= timeout_s )); then
      echo "ERROR: ${label} did not become ready within ${timeout_s}s." >&2
      return 1
    fi
    sleep 2
  done
}

start_mode() {
  local mode="${1:-dp8}"
  case "$mode" in
    perf|tp8) mode="perf" ;;
    throughput|dp2) mode="throughput" ;;
    dp8|max-throughput|throughput-max) mode="dp8" ;;
    *)
      echo "ERROR: Unknown mode '${mode}'. Use one of: perf | throughput | dp8" >&2
      exit 1
      ;;
  esac

  if is_pid_alive "$ENGINE_PID_FILE"; then
    echo "Server already running (mode=$(cat "$STATE_FILE" 2>/dev/null || echo unknown)). Use 'switch ${mode}' or 'stop'." >&2
    exit 1
  fi

  ensure_auth_config

  # Enforce SM120 dual-socket PCIe safety invariants
  export NCCL_P2P_LEVEL=NODE
  export NCCL_IB_DISABLE=1
  unset NCCL_IB_HCA || true
  export NCCL_P2P_READ_ENABLE=1

  local extra_args=()
  if [[ -n "$SCHEDULE_POLICY" ]]; then
    extra_args+=(--schedule-policy "$SCHEDULE_POLICY")
  fi
  if [[ -n "$MAX_TOTAL_TOKENS" ]]; then
    extra_args+=(--max-total-tokens "$MAX_TOTAL_TOKENS")
  fi

  local engine_log="${LOG_DIR}/sglang-engine-${mode}.log"
  local router_log="${LOG_DIR}/sgl-router-${mode}.log"
  local oasp_log="${LOG_DIR}/oasp-gateway-${mode}.log"

  echo "=== Starting OminiX-DS4F-Cuda (${mode}) ==="
  setsid "$PYTHON_BIN" "${ROOT_DIR}/scripts/launch_unified_ds4f.py" \
    --mode "$mode" \
    --model-path "$MODEL_PATH" \
    --model-id "$MODEL_ID" \
    --python "$PYTHON_BIN" \
    --host "$API_HOST" \
    --engine-port "$ENGINE_PORT" \
    --context "$CONTEXT_LEN" \
    "${extra_args[@]}" \
    >"$engine_log" 2>&1 </dev/null 9>&- &
  echo $! >"$ENGINE_PID_FILE"
  echo "$mode" >"$STATE_FILE"

  wait_http "http://${API_HOST}:${ENGINE_PORT}/health" 900 "SGLang (${mode}) engine" "$ENGINE_PID_FILE"

  if [[ "$mode" != "perf" && -x "$ROUTER_BIN" ]]; then
    setsid "$ROUTER_BIN" \
      --model-id "$MODEL_ID" \
      --tokenizer-path "${MODEL_PATH}/tokenizer.json" \
      --disable-input-ids-forwarding \
      --worker-urls "http://${API_HOST}:${ENGINE_PORT}" \
      --policy cache_aware \
      --dp-aware \
      --dp-rank-policy least_tokens \
      --cache-prefix-provider radix_tree \
      --cache-pending-prefix-ttl-ms 180000 \
      --cache-pending-prefix-consult-below 0.5 \
      --disable-circuit-breaker \
      --shutdown-drain-secs 0 \
      --host "$API_HOST" \
      --port "$ROUTER_PORT" \
      >"$router_log" 2>&1 </dev/null 9>&- &
    echo $! >"$ROUTER_PID_FILE"
    wait_http "http://${API_HOST}:${ROUTER_PORT}/v1/models" 60 "sgl-router" "$ROUTER_PID_FILE"
    # Wait for kv-events subscriber registration to avoid 503 race
    for _ in $(seq 1 30); do
      if grep -q "kv-events: subscribing" "$router_log" 2>/dev/null; then
        sleep 2
        break
      fi
      sleep 1
    done
  fi

  if [[ -x "$GW_BIN" ]]; then
    mkdir -p "${ROOT_DIR}/.cache"
    rm -f "${ROOT_DIR}/.cache/oasp.sock"
    setsid "$GW_BIN" \
      --sglang-url "http://${API_HOST}:${ENGINE_PORT}" \
      --model-id "$MODEL_ID" \
      --context-limit "$CONTEXT_LEN" \
      --max-inflight 512 \
      --listen "${API_HOST}:${OASP_PORT}" \
      --uds "${ROOT_DIR}/.cache/oasp.sock" \
      --auth-config "$AUTH_CFG" \
      >"$oasp_log" 2>&1 </dev/null 9>&- &
    echo $! >"$OASP_PID_FILE"
    wait_http "http://${API_HOST}:${OASP_PORT}/readyz" 30 "Native Rust OASP gateway" "$OASP_PID_FILE"
  else
    echo "WARNING: Rust OASP gateway binary not found at ${GW_BIN}; build with 'cargo build --release'." >&2
  fi

  show_status
}

show_status() {
  local mode="stopped"
  [[ -f "$STATE_FILE" ]] && mode="$(cat "$STATE_FILE")"
  echo "=== OminiX-DS4F-Cuda Status ==="
  echo "Active topology : ${mode}"
  echo "Model           : ${MODEL_ID} (${MODEL_PATH})"
  printf "  %-14s: %s\n" "sglang-engine" "$(is_pid_alive "$ENGINE_PID_FILE" && echo "RUNNING (PID $(cat "$ENGINE_PID_FILE")) -> http://${API_HOST}:${ENGINE_PORT}" || echo "STOPPED")"
  printf "  %-14s: %s\n" "sgl-router" "$(is_pid_alive "$ROUTER_PID_FILE" && echo "RUNNING (PID $(cat "$ROUTER_PID_FILE")) -> http://${API_HOST}:${ROUTER_PORT}" || echo "STOPPED")"
  printf "  %-14s: %s\n" "oasp-gateway" "$(is_pid_alive "$OASP_PID_FILE" && echo "RUNNING (PID $(cat "$OASP_PID_FILE")) -> ws://${API_HOST}:${OASP_PORT}/v1/oasp/ws" || echo "STOPPED")"
  if is_pid_alive "$ENGINE_PID_FILE"; then
    local kv_json
    kv_json="$(curl -fsS --max-time 3 "http://${API_HOST}:${ENGINE_PORT}/internal/kv/pin_stats" 2>/dev/null || true)"
    if [[ -n "$kv_json" ]]; then
      echo "KV pin stats    : ${kv_json}"
    fi
  fi
}

cmd="${1:-status}"
case "$cmd" in
  start)
    acquire_lock
    start_mode "${2:-dp8}"
    ;;
  stop)
    acquire_lock
    stop_all
    ;;
  switch)
    acquire_lock
    target="${2:?Usage: ominix-cuda-ctl.sh switch <perf|throughput|dp8>}"
    stop_all
    echo "Cooling down ${COOLDOWN_SECS}s before launching ${target}..."
    sleep "$COOLDOWN_SECS"
    start_mode "$target"
    ;;
  status)
    show_status
    ;;
  logs)
    comp="${2:-engine}"
    mode="$(cat "$STATE_FILE" 2>/dev/null || echo dp8)"
    case "$comp" in
      engine) tail -n 100 -f "${LOG_DIR}/sglang-engine-${mode}.log" ;;
      router) tail -n 100 -f "${LOG_DIR}/sgl-router-${mode}.log" ;;
      oasp) tail -n 100 -f "${LOG_DIR}/oasp-gateway-${mode}.log" ;;
      *) echo "Usage: $0 logs [engine|router|oasp]" >&2; exit 1 ;;
    esac
    ;;
  *)
    echo "Usage: $0 {start <perf|throughput|dp8>|stop|switch <perf|throughput|dp8>|status|logs [engine|router|oasp]}" >&2
    exit 1
    ;;
esac
