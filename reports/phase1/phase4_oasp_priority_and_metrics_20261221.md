# Phase 4: Native OASP Priority Scheduling & Prometheus Observability (`/metrics`)

- **Date**: 2026-12-21
- **Hardware**: `8× NVIDIA RTX PRO 6000 Blackwell Max-Q` (`TP8/EP8`, `NCCL_P2P_LEVEL=NODE`, `--sm120-opt-profile --priority-scheduling --oasp-kv-pin`)
- **Model**: `DeepSeek-V4.1-Flash-1214` (`/models/DeepSeek-V4.1-Flash-1214`)
- **Raw Evidence**: `docs/benchmarks/phase4_oasp_priority_metrics_8gpu_20261221.json`

## 1. Implemented Changes (Closing OASP Gap #4)

1. **End-to-End Native Priority Forwarding (`OASP → SGLang`)**:
   - `src/runtime/remote.rs`: `validate_task()` accepts `schedule.class` (`interactive=220`, `control=190`, `agent=140`, `batch=80`, `background=20`) and `schedule.priority` (`0..255`) when connected to an OASP-native SGLang backend (`supports_kv_pin`), while preserving strict `-32602` rejection on plain upstream SGLang.
   - `src/runtime.rs`: Clamps requested priority to principal `max_priority` and reports `"priority_forwarded": true` in `task.submit` response.
   - `src/sglang.rs`: Forwards clamped `priority` directly in `POST /v1/chat/completions` (`ChatCompletionRequest.priority`, matching SGLang's native `larger integer = higher priority` default when `--enable-priority-scheduling` is enabled).
   - `scripts/start_ds4f.py`: Added `--priority-scheduling` passing `--enable-priority-scheduling --default-priority-value 140`.
2. **Unified Prometheus Observability (`GET /metrics` + `GET /v1/oasp/metrics`)**:
   - `sglang-opt/python/sglang/srt/entrypoints/http_server.py`: Added `GET /v1/oasp/metrics` exposing `ominix_pinned_kv_tokens`, `ominix_pinned_contexts`, `ominix_protected_kv_tokens`, `ominix_evictable_kv_tokens`, `ominix_total_kv_tokens`, and cumulative counters `ominix_oasp_{warm,warm_fast_path,pin,unpin}_requests_total`.
   - `src/transport.rs` & `src/runtime.rs` & `src/sglang.rs`: Added `GET /metrics` on the Rust OASP gateway exposing gateway gauges/counters (`oasp_gateway_*`) merged seamlessly with backend SGLang `/v1/oasp/metrics` in standard Prometheus text format (`0.0.4`).

## 2. Unit & Integration Verification

| Suite | Result |
|---|---|
| `cargo test --locked --offline` | `7/7` passed |
| `cargo build --release --locked --offline` | clean |
| `python3 -B -m unittest discover -s tests` | `49/49` passed |
| `python3 -B -m unittest discover -s tests/phase1/tools` | `24/24` passed |
| `python3 -B tests/sglang_gateway.py` | `13/13` passed (`schedule.priority` forwarding/clamping + `GET /metrics` verified; 1 optional SDK check skipped) |

## 3. Live 8-GPU Verification Results (`8× RTX PRO 6000`)

### 3.1 Priority Queue Contention (`12` concurrent `background` `prio=20` jobs + `2` late `interactive` `prio=250 → 220` jobs)

With `--chunk 2048 --max-prefill-tokens 2048 --priority-scheduling`, 12 unique long background requests (~3.6K tokens each) saturated the prefill queue; 2 `interactive` requests arrived **+165 ms later** (requested `250`, clamped to principal ceiling `220`, `priority_forwarded=true`):

| Metric | Interactive (`prio=220`, late `+165 ms`) | Background (`prio=20`, queued) | Gain |
|---|---:|---:|---:|
| **Completion Rank (out of 14)** | **#1 and #2** | #3 .. #14 | **Jumped 10 queued jobs** |
| **Mean TTFT** | **275.62 ms** (`276.94 / 274.29 ms`) | **2,585.64 ms** (`p50 2,266.36 ms`) | **`9.38×` lower TTFT** |
| **vs Tail Background Max TTFT** | **275.62 ms** | **3,989.61 ms** | **`14.48×` lower TTFT** |

### 3.2 Live Prometheus `/metrics` & Fast-Path Warm Verification

- **Cold `ctx.fork(warm="eager", pin="l1")`**: `516.96 ms` (`warm_fast_path=false`) → **Repeat identical warm**: **`27.73 ms`** (`warm_fast_path=true`, **`18.6×` faster**).
- **While pinned (`GET /metrics`)**: `oasp_gateway_pinned_contexts=2`, `oasp_gateway_pinned_tokens=14530`, `ominix_pinned_kv_tokens=14336`, `ominix_protected_kv_tokens=7168`, `ominix_oasp_warm_requests_total=4`, `ominix_oasp_warm_fast_path_total=2`.
- **Immediately after `ctx.drop`**: `oasp_gateway_pinned_contexts=0`, `ominix_pinned_kv_tokens=0`, `ominix_protected_kv_tokens=0`, `ominix_oasp_unpin_requests_total=4` (**0 leaked pins**).
