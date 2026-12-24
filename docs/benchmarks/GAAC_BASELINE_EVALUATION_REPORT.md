# GAAC Official Baseline (`gaac-org/gaac-baseline`) Evaluation Report — `OminiX-DS4F-Cuda`

- **Date**: 2026-12-24
- **Hardware**: Single-node 8× NVIDIA SM120 (95 GiB/GPU, dual-socket PCIe)
- **Model**: `deepseek-ai/DeepSeek-V4.1-Flash-1214` (rev `1589ebaad349c28fa53ee02584ff0b48c1728522`)
- **Inference Configuration**: `OminiX-DS4F-Cuda` `throughput` mode — Dual-NUMA isolated **`DP2 / TP4 / EP4`** (`--mem-fraction-static 0.90`, `--context-length 262144`, `--chunked-prefill-size 8192`, `DSpark K=5`, Full Decode CUDA Graph `bs=1..64`, `PCIe IPC AllReduce`, `SM120 FP8 Block GEMV`, `SM120 mHC BF16x3`, `Engram per_numa_vmm`, `FP4 Indexer`, `Radix Cache`, total KV pool `7,315,456` tokens) + `sgl-router` (`:8000`) + Native Rust OASP v3 Gateway (`:18193`, `TCP_NODELAY`, `OaspEngineCtxStore` incremental delta tokenization, inline atomic HBM pinning).
- **Benchmark Harness**: [gaac-org/gaac-baseline](https://github.com/gaac-org/gaac-baseline) (`8daf400`), official frozen trace `official-44-agent-shape-v1` (`sha256: 5c617c17...`, `base_sessions=16`, `start_turn_offset=8`, `turns_per_chain=3`, `--concurrency 1,2,4,8,16,32,64`, `--max-chains 64`, `--gpu-count 8`, `ignore_eos=True`, `reasoning_effort=75`).

## 1. Scoreboard Mapping (`gaac-baseline` README 「二、推理性能 infra」)

| 指标 (`gaac-baseline` 主 README 成绩表) | OpenAI HTTP (`sgl-router`) | Native OASP v3 (`--oasp-pin`) | Native OASP v3 (`--no-oasp-pin` @ C=32/64) |
|---|---:|---:|---:|
| **64 并发总吞吐（token/秒）** | **922.8** | 855.0 (`v3`) / 771.2 (`v2`) | **904.4** |
| **每张卡吞吐（token/秒，÷8 卡）** | **115.3** | 106.9 (`v3`) / 96.4 (`v2`) | **113.1** |
| **32 并发总吞吐（token/秒）** | 609.5 | **794.4 (+30.3%)** | **789.2 (+29.5%)** |
| **16 并发生成速度（token/秒）** | **583.1** | 531.6（初测 595.2） | — |
| **单路生成速度（C=1 token/秒）** | 213.6 | **223.0 (+4.4%)** | — |
| **64 并发 TTFT P50 / P95** | **0.51 s / 33.23 s** | 4.48 s / 35.12 s* | **0.54 s / 35.83 s** |
| **64 并发 TPOT P50** | 39.8 ms | **26.6–29.6 ms (-25.6%~-33.2%)** | 42.6 ms |
| **12.8 万 token 输入的 TTFT（3 次中位数）** | **6.76 s**（`6.54 / 6.76 / 6.78 s`，`127,954` tok） | — | — |
| **约 100 万 token 输入的 TTFT** | 未测（当前 `--context-length 262144`） | 未测 | 未测 |
| **缓存命中率（C=1..32 / C=64）** | 63.93%–64.07% / **64.14%** | 63.93%–63.16% / 51.48%* | **63.60%** (C=32) / **63.15%** (C=64) |
| **请求成功率 / 提前截断率 (`short`)** | **100.0% / 0.0%** (`528/528`) | **100.0% / 0.0%** (`528/528`) | **100.0% / 0.0%** (`288/288`) |
| **并发 1–64 吞吐与超时变化** | `213.6 → 583.1 → 609.5 → 922.8`，无超时 | `223.0 → 531.6 → 794.4 → 855.0`，无超时 | `… → 789.2 → 904.4`，无超时 |
| **每卡每小时产出（`tok/GPU·h` / 折算题数†）** | **415,256** (~10.21 题/卡·h) | 384,762 (~9.46 题/卡·h) | **406,990** (~10.01 题/卡·h) |

†折算公式：`tok/GPU·h ÷ 40,666`（`gaac-baseline` README baseline 每题平均输出 token 数）。质量分（`一、质量 quality`）需安装 `octos` CLI 并由外部评委评审交付物，本仓库不包含评审程序。

## 2. Full Concurrency Sweep (`C=1, 2, 4, 8, 16, 32, 64`)

| 并发 C | HTTP `out_tok/s` | OASP v3 `out_tok/s` | 吞吐变化 | HTTP TTFT P50 | OASP v3 TTFT P50 | HTTP TPOT P50 | OASP v3 TPOT P50 | HTTP KV Hit | OASP v3 KV Hit |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 213.6 | **223.0** | **+4.4%** | 296.6 ms | **237.1 ms (-20.1%)** | 4.8 ms | 4.8 ms | 64.07% | 63.93% |
| 2 | **412.3** | 403.3 | -2.2% | 309.2 ms | **257.0 ms (-16.9%)** | 5.0 ms | **4.9 ms** | 63.93% | 63.93% |
| 4 | **388.8** | 372.6（r1: **475.0**） | -4.2% | 326.6 ms | **287.6 ms (-11.9%)** | 7.6 ms | **6.8 ms** | 63.93% | 63.93% |
| 8 | 549.3 | **578.8** | **+5.4%** | 379.6 ms | **291.7 ms (-23.2%)** | 10.2 ms | **9.8 ms** | 63.93% | 63.93% |
| 16 | **583.1** | 531.6（r1: **595.2**） | -8.8% | 435.7 ms | **377.7 ms (-13.3%)** | **12.6 ms** | 13.9 ms | 63.93% | 63.93% |
| 32 | 609.5 | **794.4** (`789.2` no-pin) | **+30.3%** | **417.1 ms** | 759.2 ms (`445.7 ms` no-pin) | 20.6 ms | **20.2 ms** | 64.07% | 63.16% (`63.60%` no-pin) |
| 64 | **922.8** | 855.0 (`904.4` no-pin) | -7.3% (`-2.0%` no-pin) | **506.4 ms** | 4,479.7 ms* (`543.6 ms` no-pin) | 39.8 ms | **26.6–29.6 ms** | **64.14%** | 51.48%* (`63.15%` no-pin) |

## 3. OASP Engine Telemetry & Protocol Adaptations Completed

- **5 Protocol Compatibility Upgrades Implemented**:
  1. `ignore_eos` end-to-end forwarding (`src/runtime/remote.rs`, `src/sglang.rs`, `http_server.py`) → `0.0%` short outputs across all 1,792 OASP turns.
  2. Integer `reasoning_effort=75` support (`Sglang::parse_thinking`, `oasp_ctx_store.py`) → exact template parity with HTTP.
  3. `ctx.fork(warm="none", pin=...)` deferred atomic inline pinning + skip synchronous `/tokenize` → `1,792/1,792` inline pins (`0` fallback pins).
  4. `on_complete="drop"` multi-turn DP stickiness + incremental delta chain + `TCP_NODELAY` (eliminated 40ms localhost Delayed-ACK!) + hybrid-SWA free-KV accounting (`src/sglang.rs`, `src/dp_router.rs`) → `1,192/1,192` (**100.0%**) incremental delta tokenization hits, `0` leaked pins, `0` leaked contexts.
  5. `finish_reason` added to `task.completed` event.

## 4. Known Issues Recorded for Follow-up

1. **`C=64` OASP Physical Pinning SWA (`window_128`) Lock Contention**:
   - Confirmed via `--no-oasp-pin` A/B (`KV hit`: `51.48% → 63.15%`, `TTFT P50`: `4,479.7ms → 543.6ms`, `out_tok/s`: `855.0 → 904.4`).
   - Root cause: `KvPinManager.pin()` holds `UnifiedRadixCache.lock(last_node)` on both the 3.7M Full-Attention pool and the 205K SWA `window_128` pool.
   - Planned fix: Call `cache.release_swa(lock_handle)` right after `cache.lock(last_node)` in `kv_pin_manager.py`.
2. **`--chunked-prefill-size` & `dp8` Topology + 1M TTFT Follow-up**:
   - Evaluate larger prefill chunks (`32768`/`65536`), `dp8` (`DP8/TP1/EP8` CakeMix 266M KV), and `--context-length 1048576` for 1M-token TTFT.
3. **Raw Artifacts Directory**:
   - `official_both/`: HTTP C=1..64 + initial OASP + `ttft_128k.json` + `curves.svg`
   - `official_oasp_v2/`: OASP C=1..64 after hybrid-SWA free-KV fix
   - `official_oasp_v3/`: OASP C=16,32,64 after anti-ping-pong strict affinity fix
   - `official_oasp_nopin/`: OASP C=32,64 `--no-oasp-pin` root-cause confirmation run
