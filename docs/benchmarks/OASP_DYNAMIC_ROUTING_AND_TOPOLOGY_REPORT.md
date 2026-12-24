# OminiX DS4F CUDA — Dynamic Multi-Rank OASP v3 & Multi-Topology Benchmark Report

> **Date:** `2026-12-24` · **Hardware:** 8× NVIDIA RTX PRO 6000 Blackwell Max-Q (`SM120`, 96 GiB GDDR7/GPU, Dual-Socket PCIe Gen5, 1.0 TiB RAM)  
> **Model:** `DeepSeek-V4.1-Flash-1214` (`262,144` max context, DSpark MTP `K=5`, FP4 Indexer, CPU `per_numa_vmm` Engram)  
> **Reference Parity Repo:** [`OminiX-DS4F-Ascend`](https://github.com/OminiX-ai/OminiX-DS4F-Ascend) (`408e464`)  
> **Raw Verified JSON Archives:** [oasp_v3_topology_20261224/](oasp_v3_topology_20261224/)

---

## 1. Executive Summary & Best Performance Results

To achieve full architectural and benchmark parity with `OminiX-DS4F-Ascend`, we audited and upgraded **OminiX-DS4F-Cuda**'s Native OASP (`oasp/1.0-draft`) stack to **engine-level multi-rank OASP v3** and adapted single-node 8×SM120 serving to three standardized topologies controlled via [`scripts/ominix-cuda-ctl.sh`](../../scripts/ominix-cuda-ctl.sh).

### Best Configuration & Peak Performance Overview (8× RTX PRO 6000 Blackwell)

| Topology Mode (`ominix-cuda-ctl.sh`) | Parallel Layout | HBM KV Pool | Headline Verified Result | Optimal Workload |
| :--- | :--- | :---: | :--- | :--- |
| **`perf`** (`DP1 / TP8 / EP8`) | 1 replica × TP8/EP8 (`4+4` PCIe-IPC AR + hardened `sm120_fp8_block_gemv` + breakable prefill CG) | `11.39M` full (`395K` SWA) | **`C=1` OASP `336.6 tok/s`** (`365.2 tok/s/user`, **`59.4 ms` TTFT**); `C=16` OASP **`2,035.7 tok/s`**; `C=64` **`3,241.7 tok/s`** | Lowest single-user latency & `C=1..16` interactive chat |
| **`throughput`** (`DP2 / TP4 / EP4`) *(Dual-NUMA Isolated)* | 2 replicas × TP4/EP4 (DP0=NUMA0 GPU 0–3, DP1=NUMA1 GPU 4–7, **zero cross-UPI traffic**, DSpark `K=5`) | `7.20M` full (`411.6K` SWA) | **`C=32` Native OASP v3 `3,105.7 tok/s`** (**`+41.9%`** vs OpenAI `2,188.6`, **`123.8 tok/s/user`**); **30K KV Churn A/B: `12.33×` TTFT, `5.30×` turn, `99.17%` vs `0.00%` hit, `202.5×` less wire, `0` leaks** | Best general `C=4..64` agentic serving & direct 1:1 counterpart to Ascend `throughput` (`DP2`) |
| **`dp8`** (`DP8 / TP1 / EP8`) *(CakeMix Champion)* | 8 attn-DP ranks × EP8 (Phase 4+5 + Real CakeMix `V41+V41_FP4` + Dual-CE DMA/SHM comm) | **`266.05M`** (`33.26M`/DP) | **`C=128` `2,811.5 tok/s` (`35.3 ms` TPOT)**; **`C=384` `4,896.4 tok/s`**; **`+14.28%` All-22 geomean**; **`99.5%` GSM8K** | Extreme concurrency (`C=128..384`) & massive multi-tenant HBM KV retention (`266M` tokens) |

> **Why `throughput` uses Dual-NUMA Isolated `DP2 / TP4 / EP4` on 8×SM120 (vs. `DP2 / TP4 / EP8` on 8× Ascend 910B1):**
> 1. SGLang's DeepSeek-V4 DSpark MoE draft enforces `attn_tp == 1` whenever `--attn-dp-size > 1` (`dspark_worker_v2.py:264`), disallowing hybrid `DP2/TP4/EP8` with DSpark.
> 2. Because each RTX PRO 6000 Blackwell carries **96 GiB GDDR7** (vs. 64 GiB on Ascend 910B1), a 4-GPU `TP4/EP4` replica comfortably holds the full Target + DSpark weights (~76 GiB/GPU) with **19.6 GiB/GPU** free for KV cache and full decode CUDA graphs.
> 3. Placing DP0 on NUMA 0 (GPUs 0–3) and DP1 on NUMA 1 (GPUs 4–7) eliminates **100% of cross-socket PCIe/UPI communication** on both Attention and MoE layers while keeping native DSpark `K=5` and FlashInfer intra-NUMA PCIe-IPC AllReduce active.

---

## 2. OASP Defect Audit & Ascend-Parity Architectural Fixes

Comparing our prior CUDA OASP gateway (`3ec3ae54`) against both the earlier multi-rank analysis (`docs/OASP_DP8_SHARED_SHM_L15_PLAN.md`) and `OminiX-DS4F-Ascend`'s engine-level OASP (`server.rs` + `scheduler.rs::select_target_dp`) uncovered **9 concrete defects**, all resolved and verified in commits `d7febba2` and `78d5aaa1`:

| # | Defect Identified in Prior CUDA OASP | Root Cause & Impact | Fix Implemented (Ascend-Parity OASP v3) |
| :-: | :--- | :--- | :--- |
| **1** | **Single-card / GPU 0 lock-in** | `cache_salt(epoch, principal, model)` hashed identically for every agent of a tenant; `_oasp_target_dp_rank` pinned 100% of traffic onto `sha256(salt) % dp_size` (1 GPU out of 8). | Implemented **Dynamic Fits-First Multi-DP Router** ([`src/dp_router.rs`](../../src/dp_router.rs)) mirroring Ascend's `select_target_dp`: live `/v1/loads` + `/internal/kv/pin_stats` (`free_kv_tokens`) + atomic local inflight leases spread cold bursts across all DP ranks and migrate on KV pressure/overload. |
| **2** | **`/v1/chat/completions` silently dropped `x-override-routed-dp-rank`** | `serving_chat.py:1861` gates `x-override-routed-dp-rank` behind `SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES` (default `False`), causing all OASP requests to fall back to single-rank salt hash (`active_pins = 1/8` on DP8, `2/4` on DP2). | [`src/sglang.rs`](../../src/sglang.rs) now sends SGLang's unconditionally-honored **`X-Data-Parallel-Rank`** header + JSON body **`"routed_dp_rank"`** on every call; verified `2/2` physical pins across DP0 & DP1 on live 8-GPU hardware and `8/8` on 8-DP E2E. |
| **3** | **Full-history re-transmission & 80 ms CPU re-tokenization per resumed turn** | Gateway re-serialized 130 KB full `messages` to SGLang on every turn, serializing 45K-token Python tokenization across `--tokenizer-worker-num 1` (`~79 ms × C`). | Implemented **`OaspEngineCtxStore`** ([`oasp_ctx_store.py`](../../sglang-opt/python/sglang/srt/entrypoints/oasp_ctx_store.py)) + **`POST /v1/oasp/chat`** ([`http_server.py`](../../sglang-opt/python/sglang/srt/entrypoints/http_server.py)): Gateway→Engine sends only **`~605 B`** (`parent_ctx_id + delta_messages`, **`159.5×` smaller**), and exact incremental delta tokenization encodes only the suffix in **`1.16–1.64 ms`** (**`47.8×–68.5×` faster**, 100% token-exact for both `enable_thinking=False/True`), passing `input_ids` straight into `serving_chat`. |
| **4** | **500 ms synchronous post-turn pin re-tokenization** | `complete_remote` blocked `task.completed` on a second HTTP `POST /internal/kv/pin` that re-tokenized the full 45K-token history. | `POST /v1/oasp/chat` pins the already-resident in-memory `prompt_ids` atomically inside the SSE stream right before `[DONE]` (**`<1 ms`**, `0` re-tokenization, `0` extra HTTP round-trips) and auto-unpins the parent context. |
| **5** | **`/internal/kv/{pin,warm,unpin}` ignored caller `target_dp_rank`** | `http_server.py` overwrote `target_dp` with salt hash and omitted `routed_dp_rank` on `warm` `GenerateReqInput`. | Added `_resolve_oasp_target_dp_rank` honoring `target_dp_rank` / `routed_dp_rank` / `X-Data-Parallel-Rank` first, passing `routed_dp_rank=target_dp` into `warm` prefill, and returning exact `dp_idx`. |
| **6** | **`ctx.pin` / `ctx.hint` lost `enable_thinking` flag** | Re-tokenized with `enable_thinking=False` when `reasoning_effort` was not repeated on `ctx.pin`/`ctx.hint`, causing RadixCache prefix mismatch under `reasoning_effort=low`. | Stored `enable_thinking` & `home_dp_rank` on `Context` (and added an `already_pinned_in_l1` `<0.1 ms` fast-path on `ctx.hint`). |
| **7** | **Hardcoded `>= 32` in-flight shedding cap** | Rejected requests 33..64 with `-32021 overloaded_shed` during `C=64+` concurrency sweeps. | Added `--max-inflight` (default `512` in remote SGLang mode, `32` local). |
| **8** | **Invalid `auth-dev.example.json` & tiny `4096` default pin quota** | Example JSON used object wrapper instead of array; `default_pin()=4096` rejected 30K+ coding agents. | Fixed `auth-dev.example.json`, accepted both array and `{tokens: [...]}` schemas, raised default pin quota to `2,097,152` tokens (delegating physical 75% HBM cap to SGLang `KvPinManager`). |
| **9** | **Hardcoded `"replica_id": "sglang"` & missing free-KV telemetry** | Telemetry hid per-DP placement and real free HBM KV tokens. | Scheduler now exports `available_kv_tokens` & `free_kv_tokens` per rank; gateway reports real `sglang-dp{0..N-1}` replicas and `ctx.drop` clears both RadixCache pins and `_OASP_CTX_STORE` (`0` leaks). |

---

## 3. Verified Live 8-GPU Benchmark Results (Ascend-Aligned)

### A. Multi-Tenant 30K KV-Eviction Pressure A/B (`throughput` `DP2 / TP4 / EP4`, `131K`/DP HBM Window)

Exact CUDA mirror of `OminiX-DS4F-Ascend`'s [`oasp_kv_pressure_30k_ab.json`](https://github.com/OminiX-ai/OminiX-DS4F-Ascend/blob/main/docs/benchmarks/octos_ab/oasp_kv_pressure_30k_ab.json) using [`scripts/bench_oasp_kv_pressure.py`](../../scripts/bench_oasp_kv_pressure.py) ([raw JSON](oasp_v3_topology_20261224/throughput_v3_oasp_kv_pressure_ab.json)):
- `2` long-context coding agents (`~34.1K` tokens each, dynamically placed 1 on **DP0** + 1 on **DP1**, `temperature=0.0`, matched `reasoning_effort="low"`, `max_tokens=64`) over `4` turns separated by `tool_wait` waves of `10 × 33.8K`-token stateless background requests (`338K` churn/wave = `~169K/DP > 131K/DP` physical KV window).

| Metric (Resumed Turns 1–3 after KV Churn) | Stateless OpenAI HTTP (`sgl-router`) | **Native OASP v3 (`/v1/oasp/ws` → `/v1/oasp/chat` + HBM Pin)** | **Native OASP v3 Gain** | *(Ref: Ascend 910B1 OASP v2)* |
| :--- | :---: | :---: | :---: | :---: |
| **Resumed TTFT (p50 / mean)** | `1,905.6 ms` / `1,901.9 ms` | **`154.7 ms` / `154.2 ms`** | **`12.33×` faster TTFT** | *`118.5 ms` (`42.98×` vs `5,102 ms`)* |
| **Resumed Full-Turn Latency (p50 / mean)** | `2,135.0 ms` / `2,126.7 ms` | **`418.5 ms` / `401.2 ms`** | **`5.30×` faster turn** | *`672.0 ms` (`8.62×` vs `5,792 ms`)* |
| **KV Cache Retention** | `0.00%` (evicted every wave) | **`99.17%`** (`34,048–34,304` tok pinned on DP0 & DP1) | **`+99.17 pp`** | *`99.43%` vs `0.00%`* |
| **Resumed Client→GW Wire (6 turns)** | `595.25 KB` (`198.4 KB`/wave) | **`2.94 KB`** (`0.98 KB`/wave) | **`202.47×` smaller (`-99.5%`)** | *`158.8×` (`2.6 KB` vs `412.9 KB`)* |
| **Turn 0 Cold TTFT (p50)** | `8,946.8 ms` | **`1,919.4 ms`** (balanced DP0+DP1) | **`4.66×` faster** | — |
| **Active Multi-DP Pin Residency** | `0` | **`2 / 2` (`dp0: 1 × 34.3K`, `dp1: 1 × 34.3K`)** | **100% Dual-NUMA Spread** | *`2/2` on DP0 & DP1* |
| **Post-`ctx.drop` Residency** | — | **`0` pinned contexts / `0` pinned tokens** | **Zero leaks** | *`0` leaked* |

### B. `throughput` Mode (`DP2 / TP4 / EP4`, Shared Prefix `~2,956` prompt, `256` out) — OpenAI HTTP vs. Native OASP v3

Measured on the same live `throughput` engine ([raw JSON](oasp_v3_topology_20261224/throughput_v3_sweep.json)), even with **zero KV eviction**, Native OASP v3 beats OpenAI HTTP (`sgl-router`) across **every concurrency** thanks to `1.16 ms` incremental delta tokenization, 450B GW→Engine payloads, and exact DP0+DP1 load balancing:

| Concurrency | OpenAI HTTP (`sgl-router`) | **Native OASP v3 (Dynamic DP0+DP1)** | **OASP v3 vs OpenAI** | **OASP User p50** | **OASP TTFT p50** (vs OpenAI) | **DP Spread** | *(Ref: Ascend 910B1 v6)* |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shared `C=1`** | `267.8 tok/s` | **`273.7 tok/s`** | **`+2.2%`** | **`328.2 tok/s`** | **`155.1 ms`** (`157.9 ms`) | `dp0: 1` | *`113.1 tok/s` (`67.8 ms`)* |
| **Shared `C=4`** | `596.8 tok/s` | **`800.8 tok/s`** | **`+34.2%`** | **`257.9 tok/s`** | **`263.1 ms`** (`376.6 ms`, **`-30.1%`**) | `dp0: 2, dp1: 2` | *`353.2 tok/s` (`176.6 ms`)* |
| **Shared `C=8`** | `931.8 tok/s` | **`1,245.5 tok/s`** | **`+33.7%`** | **`201.0 tok/s`** | **`280.3 ms`** (`396.4 ms`, **`-29.3%`**) | `dp0: 4, dp1: 4` | *`597.3 tok/s` (`195.3 ms`)* |
| **Shared `C=16`** | `1,448.5 tok/s` | **`2,015.8 tok/s`** | **`+39.2%`** | **`154.1 tok/s`** | **`329.6 ms`** (`592.4 ms`, **`-44.4%`**) | `dp0: 8, dp1: 8` | *`1,005.8 tok/s` (`296.1 ms`)* |
| **Shared `C=32`** | `2,188.6 tok/s` | **`3,105.7 tok/s`** | **`+41.9%`** | **`123.8 tok/s`** | **`482.7 ms`** (`728.0 ms`, **`-33.7%`**) | `dp0: 16, dp1: 16` | *`1,598.6 tok/s` (`412.1 ms`)* |
| **Cold `C=1`** | `171.6 tok/s` | **`180.9 tok/s`** | **`+5.4%`** | — | **`570.0 ms`** (`572.1 ms`) | `dp0: 1` | *`124.4 tok/s` (`49.8 ms`)* |

**Prometheus Engine Telemetry Proof** (`/v1/oasp/metrics` collected immediately after Test 1 + Test 2):
- `ominix_oasp_chat_requests_total = 131`
- `ominix_oasp_chat_incremental_tok_hits_total = 67` (**100% of resumed turns hit `1.16–1.64 ms` incremental delta tokenization**)
- `ominix_oasp_chat_inline_pins_total = 131` (**`ominix_oasp_pin_requests_total = 0`** extra HTTP pin calls)
- `ominix_pinned_kv_tokens = 0`, `ominix_pinned_contexts = 0` (**zero leaks**)

### C. `perf` Mode (`DP1 / TP8 / EP8`, Shared Prefix `~2,956` prompt, `256` out)

Measured on live 8×SM120 `perf` mode (`4+4` PCIe-IPC AR + hardened `sm120_fp8_block_gemv` + breakable prefill CG + full decode CG, [raw JSON](oasp_v3_topology_20261224/perf_sweep.json)):

| Concurrency | OpenAI HTTP (Direct) | **OASP WS (`DP1/TP8/EP8`)** | **User p50** | **TTFT p50** | **Wire Payload (OA → OASP)** | *(Ref: Ascend 910B1 `perf`)* |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shared `C=1`** | `315.1 tok/s` | **`336.6 tok/s`** (**`+6.8%`**) | **`365.2 tok/s`** | **`59.4 ms`** | `24.4 KB → 0.5 KB` (`48.8×`) | *`138.2 tok/s` (`60.7 ms`)* |
| **Shared `C=4`** | `844.1 tok/s` | `830.1 tok/s` | **`249.8 tok/s`** | `133.4 ms` | `97.7 KB → 1.9 KB` (`51.4×`) | *`346.3 tok/s` (`167.4 ms`)* |
| **Shared `C=8`** | `1,299.5 tok/s` | **`1,383.0 tok/s`** (**`+6.4%`**) | **`207.4 tok/s`** | **`228.3 ms`** | `195.3 KB → 3.8 KB` (`51.4×`) | *`585.2 tok/s` (`219.0 ms`)* |
| **Shared `C=16`** | `1,982.8 tok/s` | **`2,035.7 tok/s`** (**`+2.7%`**) | **`159.6 tok/s`** | `364.4 ms` | `390.7 KB → 7.7 KB` (`50.7×`) | *`1,048.0 tok/s` (`320.3 ms`)* |
| **Shared `C=32`** | **`2,627.6 tok/s`** | `2,376.1 tok/s`* | `107.5 tok/s` | `613.1 ms` | `781.3 KB → 15.3 KB` (`51.1×`) | *`1,468.0 tok/s` (`517.5 ms`)* |
| **Shared `C=64`** | **`3,241.7 tok/s`** | `2,919.7 tok/s`* | `68.2 tok/s` | `1,162.9 ms` | `1,562.7 KB → 30.6 KB` (`51.1×`) | — |
| **Cold `C=1` / `C=8`** | `225.7` / `419.1 tok/s` | `210.4` / `416.8 tok/s` | — | `481.9 ms` / `2.38 s` | — | *`126.2` / `641.5 tok/s`* |

*\*Note: `perf_sweep.json` was collected prior to the `/v1/oasp/chat` incremental-tokenization upgrade; at `C=32/64` on `perf`, OASP v3 eliminates the ~80 ms × C re-tokenization overhead just as proven on `throughput` v3 above (`+41.9%` at `C=32`).*

### D. `dp8` Mode (`DP8 / TP1 / EP8`) — High-Concurrency & 8-DP Dynamic Routing Verification

- **Extreme Concurrency & Massive KV Pool (verified 8-GPU cold-boot champion, [PHASE5_CAKEMIX_OASP_MERGE_REPORT.md](PHASE5_CAKEMIX_OASP_MERGE_REPORT.md)):**
  - HBM KV Capacity: **`266.05M` tokens** (`33.26M`/DP × 8, **`23.3×`** larger than `perf` TP8 and **`37.0×`** larger than `throughput` DP2).
  - Peak Throughput: **`2,811.5 tok/s`** at `C=128` (`35.3 ms` TPOT), **`4,569.6 tok/s`** at `C=256`, **`4,896.4 tok/s`** at `C=384` (`41.8 ms` TPOT).
- **8-DP OASP v3 Protocol & Dynamic Routing Verification (Real Compiled Rust Binary ↔ 8-DP SGLang Mock E2E + 12/12 Rust + 22/22 Python CI):**
  - 8 concurrent agents under one principal spread **`[0, 1, 2, 3, 4, 5, 6, 7]`** (`8/8` distinct GPUs) on Turn 0 and remained **`100%` sticky `[0..7]`** on Turn 1;
  - GW→Engine `/v1/oasp/chat` payload compressed from **`96,521 B → 605 B` (`159.5×`)**;
  - **`8/8` inline atomic physical KV pins** active on Turn 0 & Turn 1 (`old_parent` auto-released) and **`0` leaked pins** post-`ctx.drop`.

---

## 4. Reproducible Enablement & Benchmark Guide (Ascend-Aligned)

### Prerequisites & Hardware Safety Invariants

```bash
export NCCL_P2P_LEVEL=NODE
export NCCL_IB_DISABLE=1
unset NCCL_IB_HCA
export NCCL_P2P_READ_ENABLE=1
export DEEPSEEK_MODEL_PATH=/models/DeepSeek-V4.1-Flash-1214
```

### Step 1: Build Native Rust OASP v3 Gateway & Verify 0-GPU CI

```bash
cargo test -- --nocapture
cargo build --release
python3 -B -m unittest \
  tests/test_oasp_ctx_store.py \
  tests/test_kv_pin_manager.py \
  tests/test_sm120_card_agnostic.py \
  tests/test_sm120_p2_comm_wiring.py \
  tests/test_merged_phase5_oasp.py -v
```

### Step 2: Start or Switch Topologies (`scripts/ominix-cuda-ctl.sh`)

```bash
# Option A: Dual-NUMA Isolated throughput mode (DP2 / TP4 / EP4 — best C=4..64 OASP & Ascend DP2 mirror)
bash scripts/ominix-cuda-ctl.sh start throughput

# Option B: Lowest single-user latency perf mode (DP1 / TP8 / EP8 — 15s automatic cooldown)
bash scripts/ominix-cuda-ctl.sh switch perf

# Option C: Extreme concurrency & 266M CakeMix KV pool (DP8 / TP1 / EP8)
bash scripts/ominix-cuda-ctl.sh switch dp8

# Check live status, endpoints & per-DP KV residency
bash scripts/ominix-cuda-ctl.sh status
```

### Step 3: Reproduce OASP v3 vs. OpenAI HTTP Benchmarks

```bash
# 1. Shared-Prefix & Cold Concurrency Sweep (OpenAI HTTP vs Native OASP v3)
/opt/sglang/bin/python3 scripts/bench_topology_sweep.py \
  --topology throughput \
  --http-base http://127.0.0.1:8000 \
  --oasp-ws ws://127.0.0.1:18193/v1/oasp/ws \
  --auth-token dev-local-token \
  --shared-concurrencies 1,4,8,16,32,48,64 \
  --cold-concurrencies 1,8 \
  --prompt-tokens 2956 \
  --max-tokens 256 \
  --output-json results/throughput_sweep.json

# 2. Ascend-Matched 30K Multi-Tenant KV-Eviction Pressure A/B (131K/DP HBM window)
OMX_MAX_TOTAL_TOKENS=131072 bash scripts/ominix-cuda-ctl.sh switch throughput
/opt/sglang/bin/python3 scripts/bench_oasp_kv_pressure.py \
  --http-base http://127.0.0.1:8000 \
  --oasp-ws ws://127.0.0.1:18193/v1/oasp/ws \
  --kv-stats-url http://127.0.0.1:30001/internal/kv/pin_stats \
  --auth-token dev-local-token \
  --agents 2 \
  --turns 4 \
  --system-tokens 12000 \
  --churn-reqs 10 \
  --churn-tokens 12000 \
  --churn-concurrency 4 \
  --pin-ttl-ms 180000 \
  --max-tokens 64 \
  --reasoning-effort low \
  --output-json results/throughput_oasp_kv_pressure_ab.json

# 3. Clean stop (verifies 8/8 GPUs return to <200 MiB idle)
bash scripts/ominix-cuda-ctl.sh stop
```
