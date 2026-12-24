<div align="center">

# OminiX DS4F CUDA

**Unified High-Performance NVIDIA Blackwell (`SM120`) Inference Engine & Native Rust OASP (`oasp/1.0-draft`) Gateway for `DeepSeek-V4.1-Flash-1214`**

[![Hardware](https://img.shields.io/badge/GPU-8%C3%97%20RTX%20PRO%206000%20Blackwell%20(SM120)-76b900?style=flat-square&logo=nvidia)](docs/ARCHITECTURE.md)
[![Model](https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash--1214%20(262K)-38bdf8?style=flat-square)](configs/models/1214.json)
[![Protocol](https://img.shields.io/badge/Protocol-OpenAI%20%2B%20OASP%201.0--draft-818cf8?style=flat-square)](src/)
[![GSM8K](https://img.shields.io/badge/GSM8K%20(n%3D200)-99.5%25-10b981?style=flat-square)](docs/benchmarks/PHASE5_CAKEMIX_OASP_MERGE_REPORT.md)
[![KV Pool](https://img.shields.io/badge/DP8%20HBM%20KV%20Pool-266.05M%20Tokens-f59e0b?style=flat-square)](docs/benchmarks/PHASE5_CAKEMIX_OASP_MERGE_REPORT.md)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue?style=flat-square)](LICENSE-MIT)

[Highlights](#-highlights) • [Architecture](#-architecture) • [Benchmarks](#-benchmarks-8-rtx-pro-6000-blackwell-max-q) • [Optimizations](#-key-optimizations) • [Quick Start](#-quick-start) • [Repository Structure](#-repository-structure) • [Documentation](#-documentation--reports)

</div>

---

**OminiX DS4F CUDA** is a unified, production-hardened inference stack for **`DeepSeek-V4.1-Flash-1214`** (`285.50 GiB` GPU weights + `188.83 GiB` CPU-offloaded Engram, 40 MLA/SWA layers + DSpark MTP, 384 MXFP4 routed experts, `262,144` full context) on **8× NVIDIA RTX PRO 6000 Blackwell Max-Q** (`96 GiB GDDR7/GPU`, dual-socket PCIe Gen5 without NVLink, `1.0 TiB` host RAM).

It merges the complete **Phase 4 + Real CakeMix + Phase 5 SM120 kernel/communication stack** with the **OminiX Native Rust OASP (`oasp/1.0-draft`) Gateway**, **engine-level physical KV cache pinning**, **upstream HiCache L2 fixes**, and **dual DP8/TP8 serving modes** into a single codebase.

> Sibling OminiX platforms: [OminiX-Cuda-ops](https://github.com/OminiX-ai/OminiX-Cuda-ops) (standalone SM120 CUDA/Triton ops) · [OminiX-ds4f-ascend](https://github.com/OminiX-ai/OminiX-ds4f-ascend) (8× Ascend 910B1) · [OminiX-ds4f-cluster](https://github.com/OminiX-ai/OminiX-ds4f-cluster) (Apple Silicon MLX/Metal)

---

## ✨ Highlights

- **Real CakeMix Mixed KV (`V41` + `V41_FP4`)**: Native SM120 footer `V41` (`528 B`) + lossless `V41_FP4` (`288 B`) secondary KV decoding expands per-replica HBM KV capacity from `18.07M` to **`33.26M` tokens (`+84.1%`, `266.05M` total across DP8)** with `0` OOMs.
- **Zero-NCCL Phase 4 Dual-CE Hierarchical NUMA Comm**: 4-GPU intra-NUMA sparse PCIe-IPC + 2-rank cross-NUMA pinned `/dev/shm` with Dual-CE DMA overlap, 4-way striped solo/skew prefill, and 64-bit packed SHM AllGather — delivering **`+14.28%` All-22 geomean speedup** over our prior Phase 3 stack (`2,811.5 tok/s` at `C=128`, `4,896.4 tok/s` at `C=384`).
- **Ascend-Aligned Native Engine-Level OASP (`oasp/1.0-draft`) + Dynamic Multi-Rank Fits-First Routing**:
  - **Dynamic Fits-First Multi-DP Router** ([src/dp_router.rs](src/dp_router.rs)): Polls `/v1/loads` + `/internal/kv/pin_stats` (`free_kv_tokens`), spreads cold bursts across all active DP ranks via `X-Data-Parallel-Rank` + `routed_dp_rank` (never locking a tenant onto one GPU), and preserves sticky `home_dp_rank` only when KV fits without evicting pins.
  - **Engine-Side `OaspEngineCtxStore` + `POST /v1/oasp/chat`** ([oasp_ctx_store.py](sglang-opt/python/sglang/srt/entrypoints/oasp_ctx_store.py), [http_server.py](sglang-opt/python/sglang/srt/entrypoints/http_server.py)): Delta-only gateway→engine continuations (`~605 B` vs `96.5 KB`, `159.5×` smaller), exact incremental delta tokenization (`48×–68.5×` faster CPU prompt prep on 45K-token histories for both `enable_thinking=False/True`), and `<1 ms` inline atomic physical KV pinning with zero re-tokenization and `0` leaked pins after `ctx.drop`.
- **Verified Quality & Speculative Fidelity**: Incorporates `#55624` (V4.1 FP8 KV `amax` floor `114 → 105`), `#53503` (inline PTX packed FP4 indexer), `#56180` (in-place score reduction, `-1 GiB` transient VRAM), `#54412` (8-thread `os.preadv` Engram loader), `#60529`/`#59194` (HiCache L2 fixes), achieving **`99.5%` GSM8K (`199/200`)**, **`99.0%` Mixed-Prefix GSM8K (`99/100`)**, **`6/6` NIAH (24K/40K)**, and **`5e-6` cold-vs-warm KL**.
- **Single-Codebase Multi-Topology Controller (`scripts/ominix-cuda-ctl.sh`)**: Mirrors `OminiX-DS4F-Ascend`'s `ominix-ascend-ctl.sh` with 3 single-node 8×SM120 topologies: **`perf`** (`DP1/TP8/EP8`), **`throughput`** (`DP2/TP4/EP4` dual-NUMA isolated, zero cross-UPI traffic), and **`dp8`** (`DP8/TP1/EP8`, `266.05M` CakeMix HBM KV pool).

---

## 🏗 Architecture

```text
                       ┌───────────────────────────────────────────────┐
                       │   Clients / Agent Frameworks / OpenAI / OASP  │
                       └───────────────┬──────────────────┬────────────┘
                                       │ OpenAI HTTP      │ WS / UDS (oasp/1.0-draft)
                                       ▼                  ▼
                       ┌──────────────────────┐  ┌──────────────────────────────┐
                       │  sgl-router (:8000)  │  │ Rust OASP L1 Gateway (:18193)│
                       │  cache_aware · DP8   │  │ ctx.pin · warm_only · /metrics│
                       │  radix_tree · ZMQ KV │  │ priority · reasoning stream  │
                       └──────────┬───────────┘  └──────────────┬───────────────┘
                                  └──────────────┬──────────────┘
                                                 ▼
         ┌───────────────────────────────────────────────────────────────────────────┐
         │              SGLang SM120 Unified Engine (sglang-opt, :30001)             │
         │  • DP8+EP8 Attention/MoE + KvPinManager (199.5M pinnable / 266M total KV) │
         │  • Real CakeMix KV (V41 528B + V41_FP4 288B) + PTX FP4 Indexer (#53503)   │
         │  • Phase 4 Dual-CE Hierarchical NUMA Comm (0% NCCL decode/extend, 0 miss) │
         │  • 3D Split-K MXFP8 · WOA_GROUP_M · Hardened Block-FP8 GEMV · mHC BF16x3  │
         │  • In-Graph DSpark Verify Post-Fold + per_numa_vmm Engram (preadv #54412) │
         └───────────────────────────────────────────────────────────────────────────┘
                   │ NUMA 0 (PCIe Gen5 IPC)               │ NUMA 1 (PCIe Gen5 IPC)
                   ▼                                      ▼
           [ GPU 0 · GPU 1 · GPU 2 · GPU 3 ] ◄── /dev/shm ──► [ GPU 4 · GPU 5 · GPU 6 · GPU 7 ]
```

---

## 📊 Benchmarks (8× RTX PRO 6000 Blackwell Max-Q)

All measurements enforce `NCCL_P2P_LEVEL=NODE`, `NCCL_IB_DISABLE=1`, `unset NCCL_IB_HCA`, `--context-length 262144`, `8/8` GPU idle gates before launch and after teardown, and mandatory `15s` thermal/PCIe cooldown between heavy runs.

### 1. Unified Champion vs. Prior OminiX & `gaac-sglang` Phase 5 (Same-Config 8-GPU Apples-to-Apples)

Controlled cold-boot comparison on `arena-gpu2` (325 W TDP, identical CLI: `DP8+EP8`, `shortest-prefill-first aging=0.25`, `--stream-interval 1`, `--tokenizer-worker-num 1`, `--language-model-only`, `mem=0.80`, `chunk=65536`, `sgl-router --disable-circuit-breaker`) using the full 22-case suite + MLPerf/GenAI-Perf SLO Goodput + GSM8K. Raw JSONs archived in [docs/benchmarks/phase5_cakemix_oasp_20261224/](docs/benchmarks/phase5_cakemix_oasp_20261224/).

| Metric / Workload | Prior `OminiX` (`87c407b4`) | `gaac-sglang` P5 (`152dd3b1`) | **Unified Champion (Confirmed)** | **vs. Prior OminiX** | **vs. `gaac-sglang` P5** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Core-8 Geomean** | `1.0000×` | `1.1327×` | **`1.1463×`** *(2-run mean `1.1362×`)* | **`+14.63%`** | **`+1.20%`** |
| **Core-9 Geomean** | `1.0000×` | `1.1352×` | **`1.1373×`** *(2-run mean `1.1320×`)* | **`+13.73%`** | **`+0.18%`** |
| **All-22 Geomean** | `1.0000×` | `1.1135×` | **`1.1428×`** *(2-run mean `1.1376×`)* | **`+14.28%`** | **`+2.63%`** |
| **8-GPU Cold Boot** | `598 s` | `524 s` | **`532 s`** | **`-66 s` (`-11.0%`)** | `+8 s` |
| **HBM KV Capacity (per DP / Total)** | `18.07M` / `144.5M` | `33.26M` / `266.05M` | **`33.26M` / `266.05M`** | **`+84.1%`** | Parity |
| **`decode_short_4k_c16`** (`tok/s`) | `883.3` | `1,001.1` | **`1,069.8`** *(R1: `1,098.7`)* | **`+21.11%`** | **`+6.86%`** |
| **`decode_short_4k_c128`** (`tok/s` / `TPOT`) | `2,430.0` (`44.4 ms`) | `2,636.1` (`37.1 ms`) | **`2,811.5` (`35.3 ms`)** | **`+15.70%`** | **`+6.65%`** |
| **`decode_short_4k_c256`** (`tok/s`) | `4,155.5` | `4,393.4` | **`4,297.6`** *(R1: **`4,569.6`**)* | **`+3.4%–10.0%`** | Parity (`+0.9%` mean) |
| **`decode_short_4k_c384`** (`tok/s` / `TPOT`) | `4,578.7` (`45.2 ms`) | `4,969.6` (`43.1 ms`) | **`4,867.0` (`41.8 ms`)** *(R1: `4,896.4`)* | **`+6.30%`** | `-2.06%` (`-3.0%` TPOT) |
| **`decode_long_32k_c64`** (`tok/s` / `TPOT`) | `675.8` (`43.1 ms`) | `732.8` (`39.6 ms`) | **`785.2` (`36.1 ms`)** | **`+16.19%`** | **`+7.15%`** |
| **`decode_long_48k_c16`** (`tok/s` / `TTFT`) | `123.1` (`7.04 s`) | `143.4` (`7.23 s`) | **`170.2` (`5.37 s`)** | **`+38.26%`** | **`+18.69%`** |
| **`prefill_32k_c1` / `64k_c1` TTFT P50** | `2.03 s` / `4.03 s` | `1.68 s` / `3.37 s` | **`1.68 s` / `3.37 s`** | **`-17.1%` / `-16.2%`** | Parity |
| **`mixed_rate8` Goodput / ITL P99** | `20.31%` / `56.8 ms` | `45.31%` / `52.5 ms` | **`46.88%–51.56%` / `51.2–51.9 ms`** | **`2.31×–2.54×` Goodput** | **`+1.6–6.3 pp` Goodput** |
| **`multiturn_warm_24k` TTFT / ITL P99** | `327.7 ms` / `436.4 ms` | `310.6 ms` / `445.0 ms` | **`269.4 ms` / `327.2 ms`** | **`-17.8%` / `-25.0%`** | **`-13.3%` / `-26.5%`** |
| **`GSM8K (n=200)` / `Mixed-Prefix (n=100)`** | — | `99.0%` / `99.0%` | **`99.5%` (`199/200`) / `99.0%`** | — | **`+0.5 pp`** |
| **OASP L1 Physical KV Pin (`4K warm_only`)** | Supported | N/A | **`3.78 ms` (`68.29×` vs `258.1 ms`) · `99.9%` hit · `0` leaks** | **`+84%` pinnable pool** | **Exclusive** |

### 2. Native OASP v3 vs. Stateless OpenAI HTTP (Ascend-Aligned `throughput` `DP2 / TP4 / EP4`)

Measured on the live 8× RTX PRO 6000 server using [`scripts/bench_oasp_kv_pressure.py`](scripts/bench_oasp_kv_pressure.py) and [`scripts/bench_topology_sweep.py`](scripts/bench_topology_sweep.py) ([Full OASP v3 & Topology Report](docs/benchmarks/OASP_DYNAMIC_ROUTING_AND_TOPOLOGY_REPORT.md) · [Raw JSONs](docs/benchmarks/oasp_v3_topology_20261224/)):

#### A. Multi-Tenant 30K KV-Eviction Pressure A/B (`131K`/DP HBM Window, `2` Agents across DP0 & DP1, `10×34K` Churn/Wave, `reasoning_effort=low`)

| Metric (Resumed Turns 1–3 after KV Churn) | Stateless OpenAI HTTP (`sgl-router`) | **Native OASP v3 (`/v1/oasp/chat` + HBM Pin)** | **Native OASP v3 Gain** |
| :--- | :---: | :---: | :---: |
| **Resumed TTFT (p50 / mean)** | `1,905.6 ms` / `1,901.9 ms` | **`154.7 ms` / `154.2 ms`** | **`12.33×` faster TTFT** |
| **Resumed Full-Turn Latency (p50 / mean)** | `2,135.0 ms` / `2,126.7 ms` | **`418.5 ms` / `401.2 ms`** | **`5.30×` faster turn** |
| **KV Cache Retention** | `0.00%` (evicted every wave) | **`99.17%`** (`34.3K` tok pinned on DP0 & DP1) | **`+99.17 pp`** |
| **Resumed Client→GW Wire (6 turns)** | `595.25 KB` | **`2.94 KB`** (`~605 B` GW→Engine delta) | **`202.47×` smaller (`-99.5%`)** |
| **Dynamic Multi-DP Placement & Cleanup** | — | **`2/2` pins (`dp0: 1, dp1: 1`) · `0` leaks post-drop** | **100% Balanced · Zero Leaks** |

#### B. Shared-Prefix Concurrency Sweep (`~2,956` prompt, `256` out — Zero KV Eviction)

| Topology & Concurrency | OpenAI HTTP | **Native OASP v3** | **OASP vs OpenAI** | **User p50** | **TTFT p50** | **DP Spread** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`throughput` (`DP2/TP4/EP4`) `C=1`** | `267.8 tok/s` | **`273.7 tok/s`** | **`+2.2%`** | `328.2 tok/s` | **`155.1 ms`** | `dp0: 1` |
| **`throughput` (`DP2/TP4/EP4`) `C=4`** | `596.8 tok/s` | **`800.8 tok/s`** | **`+34.2%`** | `257.9 tok/s` | **`263.1 ms`** (`-30.1%`) | `dp0: 2, dp1: 2` |
| **`throughput` (`DP2/TP4/EP4`) `C=8`** | `931.8 tok/s` | **`1,245.5 tok/s`** | **`+33.7%`** | `201.0 tok/s` | **`280.3 ms`** (`-29.3%`) | `dp0: 4, dp1: 4` |
| **`throughput` (`DP2/TP4/EP4`) `C=16`** | `1,448.5 tok/s` | **`2,015.8 tok/s`** | **`+39.2%`** | `154.1 tok/s` | **`329.6 ms`** (`-44.4%`) | `dp0: 8, dp1: 8` |
| **`throughput` (`DP2/TP4/EP4`) `C=32`** | `2,188.6 tok/s` | **`3,105.7 tok/s`** | **`+41.9%`** | `123.8 tok/s` | **`482.7 ms`** (`-33.7%`) | `dp0: 16, dp1: 16` |
| **`perf` (`DP1/TP8/EP8`) `C=1` / `C=8` / `C=16`** | `315.1` / `1,299.5` / `1,982.8` | **`336.6` / `1,383.0` / `2,035.7 tok/s`** | **`+6.8%` / `+6.4%` / `+2.7%`** | **`365.2`** / `207.4` / `159.6` | **`59.4 ms`** / `228.3 ms` | `dp0` (TP8) |
| **`perf` (`DP1/TP8/EP8`) `C=64` (Direct)** | **`3,241.7 tok/s`** | `2,919.7 tok/s` | — | `68.2 tok/s` | `1,162.9 ms` | `dp0` (TP8) |
| **`dp8` (`DP8/TP1/EP8`) `warm_only` (4K)** | `258.12 ms` | **`3.78 ms`** (`0` GPU compute) | **`68.29×` faster** | — | **`3.78 ms`** | `dp0..dp7` |

### 3. Single-Node 8×SM120 Topology Selection Guide (Aligned with `OminiX-DS4F-Ascend`)

| Mode (`ominix-cuda-ctl.sh`) | Parallel Topology | HBM KV Pool | Recommended Workload & Key Profile |
| :--- | :--- | :---: | :--- |
| **`perf`** (`--mode perf` / `tp8`) | **`DP1 / TP8 / EP8`** | `11.39M` full (`395K` SWA) | Lowest `C=1` latency & `C=1..64` interactive throughput (`4+4` PCIe-IPC AR + hardened `sm120_fp8_block_gemv` + breakable prefill CG) |
| **`throughput`** (`--mode throughput` / `dp2`) | **`DP2 / TP4 / EP4`** *(Dual-NUMA Isolated)* | `7.20M` full (`411.6K` SWA) | Zero cross-socket UPI communication (NUMA 0 GPUs 0–3, NUMA 1 GPUs 4–7), 1:1 dual-replica parity with Ascend `throughput`, DSpark `K=5` + dynamic DP2 OASP |
| **`dp8`** (`--mode dp8` / `max-throughput`) | **`DP8 / TP1 / EP8`** | **`266.05M` (`33.26M`/DP)** | Extreme concurrency (`C=128–384`, `4,896 tok/s`) & massive multi-tenant KV retention (Phase 4+5 + Real CakeMix + Dual-CE NUMA Comm + dynamic 8-rank OASP) |

---

## ⚙️ Key Optimizations

| Layer | Component | Description | Status |
| :--- | :--- | :--- | :---: |
| **KV & Attention** | **Real CakeMix (`V41` + `V41_FP4`)** | Native SM120 footer `V41` + lossless `V41_FP4` mixed decode (`+84.1%` KV pool) | Default (`DP8`) |
| **KV & Attention** | **Upstream `#55624` + `#53503` + `#56180`** | V4.1 FP8 KV `amax` floor `114→105`, inline PTX FP4 indexer, `-1 GiB` in-place score reduce | Default (Always-On) |
| **KV & Attention** | **Upstream `#60529` + `#59194` + SWA Counter** | HiCache L2 shortfall reclaim, `_ongoing_backup_leaf` protection, `#gate-lost-token` telemetry | Default (Always-On) |
| **Collectives** | **Phase 4 Dual-CE Hierarchical NUMA Comm** | 4-GPU intra-NUMA sparse PCIe-IPC + 2-rank cross-NUMA pinned SHM + Dual-CE DMA overlap (`0` cross-UPI P2P) | Default (`DP8`) |
| **Collectives** | **4+4 Dual-NUMA PCIe-IPC AllReduce** | FlashInfer `PcieIpcAllReduceWorkspace` + `NCCL_P2P_READ_ENABLE=1` (`NODE` safe) | Default (`TP8`) |
| **GEMM & MoE** | **3D Split-K MXFP8 & `WOA_GROUP_M`** | `sm120_mxfp8_splitk.py` (skinny-N `wqkv_a`), wire-speed `_quant_o`, MMA `tiny_gemm`, shared 1D MXFP8 `lm_head`, routed MXFP8 gather | Default (`DP8`) |
| **GEMM & MoE** | **Hardened `sm120_fp8_block_gemv`** | SM120 PTX W8A16/W8A8 block-FP8 GEMV (`kMaxSlots=8` per-stream SplitState pool, `retired_ws` UAF guard, clamped SwiGLU) | Default (`TP8`) / Opt-In (`DP8`) |
| **Runtime & DSpark** | **In-Graph Verify Post-Fold & `#54412` Engram** | Lock-free `ShmTagExchange`, compact in-graph `DsparkVerifyEpilogue`, dense decode CG grid (`bs=34/36/38`), 8-thread `preadv` `per_numa_vmm` Engram | Default (`DP8`) |
| **Gateway & OASP** | **Native Rust OASP L1 + `KvPinManager`** | Zero-overhead `cache_salt` sticky routing, DP8 `dp_rank` physical KV pinning, `<4 ms` `warm_only`, Prometheus `/metrics` | Default (`--oasp-kv-pin`) |

---

## 🚀 Quick Start

### Prerequisites

- **Hardware**: 8× NVIDIA RTX PRO 6000 Blackwell Max-Q (`SM120`, 96 GiB/GPU, dual-socket PCIe Gen5, ≥ 512 GiB host RAM).
- **Software**: Linux x86_64, CUDA 13.0+, Python 3.12 (SGLang environment at `/opt/sglang/bin/python3`), Rust `1.94.1` (`rust-toolchain.toml`).
- **Mandatory Hardware Safety Invariants** *(never use `NCCL_P2P_LEVEL=SYS` on dual-socket SM120 PCIe hosts)*:
  ```bash
  export NCCL_P2P_LEVEL=NODE
  export NCCL_IB_DISABLE=1
  unset NCCL_IB_HCA
  export NCCL_P2P_READ_ENABLE=1
  ```

### 1. Build Rust OASP Gateway & Run 0-GPU CI

```bash
# Build native Rust OASP gateway
cargo test --locked --offline
cargo build --release --locked --offline

# Copy example auth config for local development
cp configs/auth-dev.example.json configs/auth-dev.json

# Run 0-GPU Python verification suite (22/22 tests)
python3 -B -m unittest \
  tests/test_oasp_ctx_store.py \
  tests/test_kv_pin_manager.py \
  tests/test_sm120_card_agnostic.py \
  tests/test_sm120_p2_comm_wiring.py \
  tests/test_merged_phase5_oasp.py
```

### 2. One-Command Topology Controller (`ominix-cuda-ctl.sh`, Mirrors `OminiX-DS4F-Ascend`)

```bash
# Start any of the 3 single-node 8-GPU topologies (+ sgl-router for DP2/DP8 + Rust OASP Gateway)
bash scripts/ominix-cuda-ctl.sh start perf        # DP1 / TP8 / EP8
bash scripts/ominix-cuda-ctl.sh switch throughput # DP2 / TP4 / EP4 (dual-NUMA isolated, 15s cooldown)
bash scripts/ominix-cuda-ctl.sh switch dp8        # DP8 / TP1 / EP8 (266M CakeMix KV champion)
bash scripts/ominix-cuda-ctl.sh status
bash scripts/ominix-cuda-ctl.sh stop

# Run Ascend-aligned benchmarks (OpenAI HTTP vs Native OASP WS)
python3 scripts/bench_topology_sweep.py --topology dp8 --output-json results/dp8_sweep.json
python3 scripts/bench_oasp_kv_pressure.py --agents 8 --turns 4 --output-json results/dp8_oasp_kv_pressure.json
```

### 3. Direct Launcher (`scripts/launch_unified_ds4f.py`)

```bash
# Default DP8+EP8 Champion + sgl-router (:8000) + Rust OASP Gateway (:18193)
python3 scripts/launch_unified_ds4f.py \
  --mode dp8 \
  --model-path /models/DeepSeek-V4.1-Flash-1214 \
  --with-router \
  --with-oasp-gateway

# Dual-NUMA isolated DP2/TP4/EP4 mode
python3 scripts/launch_unified_ds4f.py --mode throughput --with-router --with-oasp-gateway

# Ultra-low-latency DP1/TP8/EP8 mode
python3 scripts/launch_unified_ds4f.py --mode perf --with-oasp-gateway
```

> Use `--dry-run` with any invocation above to print the exact resolved command line and environment toggles without starting the engine.

---

## 🎯 GAAC Official Baseline (`gaac-org/gaac-baseline`) Integration & Results

`OminiX-DS4F-Cuda` natively supports the official [gaac-org/gaac-baseline](https://github.com/gaac-org/gaac-baseline) trace replay harness (`bench.sh` / `bench/replay_official.py`) over both **OpenAI HTTP** (`sgl-router :8000`) and **Native OASP v3 WebSocket** (`ws://127.0.0.1:18193/v1/oasp/ws`), including `ignore_eos=True`, integer `reasoning_effort` budgets (`75`), deferred inline HBM pinning on `ctx.fork(warm="none", pin=...)`, `on_complete="drop"` multi-turn DP stickiness + incremental delta tokenization, `TCP_NODELAY` WebSocket/HTTP transport, and `finish_reason` reporting.

### How to Run `gaac-baseline` Against `OminiX-DS4F-Cuda`

```bash
# 1. Start the best unified 8-GPU stack (Dual-NUMA DP2/TP4/EP4 + sgl-router + Rust OASP v3 gateway)
bash scripts/ominix-cuda-ctl.sh start throughput

# 2. Run official C=1..64 HTTP vs Native OASP v3 trace replay (--max-chains 64 is required for C=64)
cd /path/to/gaac-baseline
./bench.sh \
  --protocol both \
  --api-base http://127.0.0.1:8000/v1 \
  --oasp-url ws://127.0.0.1:18193/v1/oasp/ws \
  --api-key dev-admin \
  --model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --concurrency 1,2,4,8,16,32,64 \
  --max-chains 64 \
  --gpu-count 8 \
  --label ominix-ds4f-cuda-dp2 \
  --out-dir bench-runs/ominix-dp2-both
```

### Official Infra Scoreboard (8× SM120, `throughput` `DP2 / TP4 / EP4`, 2026-12-24)

Measured on the frozen `official-44-agent-shape-v1` trace (`base_sessions=16`, `start_turn_offset=8`, `turns_per_chain=3`, `--max-chains 64`, `ignore_eos=True`, `reasoning_effort=75`, `0` failed requests, `0` short outputs):

#### 1. `gaac-baseline` README Infra Scoreboard Mapping (`二、推理性能 infra`)

| Metric (`gaac-baseline` Scoreboard) | OpenAI HTTP (`sgl-router`) | Native OASP v3 (`--oasp-pin`) | Native OASP v3 (`--no-oasp-pin` @ C=32/64) |
|---|---:|---:|---:|
| **64-Concurrency Output Throughput (`out_tok/s`)** | **922.8** | 855.0 (`v3`) / 771.2 (`v2`) | **904.4** |
| **Per-GPU Throughput (`out_tok/s / 8 GPUs`)** | **115.3** | 106.9 (`v3`) / 96.4 (`v2`) | **113.1** |
| **32-Concurrency Output Throughput (`out_tok/s`)** | 609.5 | **794.4 (+30.3%)** | **789.2 (+29.5%)** |
| **16-Concurrency Output Throughput (`out_tok/s`)** | **583.1** | 531.6 (595.2 pre-fix) | — |
| **Single-Stream (`C=1`) Throughput (`out_tok/s`)** | 213.6 | **223.0 (+4.4%)** | — |
| **64-Concurrency TTFT P50 / P95** | **0.51 s / 33.23 s** | 4.48 s / 35.12 s* | **0.54 s / 35.83 s** |
| **64-Concurrency TPOT P50** | 39.8 ms | **26.6–29.6 ms (-25.6%~-33.2%)** | 42.6 ms |
| **128K-Token Input Cold TTFT (3-trial median)** | **6.76 s** (min `6.54 s`, `127,954` tok) | — | — |
| **1M-Token Input TTFT** | N/A (`--context-length 262144`) | N/A | N/A |
| **Cache Hit Rate (`KV hit`, C=1..32 / C=64)** | 63.93%–64.07% / **64.14%** | 63.93%–63.16% / 51.48%* | **63.60%** (C=32) / **63.15%** (C=64) |
| **Request Success Rate / Short Output Ratio** | **100.0% / 0.0%** (`528/528`) | **100.0% / 0.0%** (`528/528`) | **100.0% / 0.0%** (`288/288`) |
| **C=1 → C=16 → C=32 → C=64 Scaling (0 timeouts)** | 213.6 → 583.1 → 609.5 → 922.8 | 223.0 → 531.6 → **794.4** → 855.0 | … → **789.2** → **904.4** |
| **Output per GPU·hour (`tok/GPU·h` @ C=64)** | **415,256** (~10.21 tasks/GPU·h†) | 384,762 (~9.46 tasks/GPU·h†) | **406,990** (~10.01 tasks/GPU·h†) |

<sub>*See Known Issues below for the exact root cause of the C=64 `--oasp-pin` KV-hit drop (SWA `window_128` lock contention). †Estimated equivalent tasks/GPU·h = `tok/GPU·h ÷ 40,666` avg output tokens/task from `gaac-baseline`. Quality scores (`一、质量`) require `octos` CLI + external judge not included in `gaac-baseline`.</sub>

#### 2. Full Concurrency Breakdown (`C=1..64`, HTTP vs Native OASP v3)

| Concurrency | HTTP `out_tok/s` | OASP v3 `out_tok/s` | Δ Throughput | HTTP TTFT P50 | OASP v3 TTFT P50 | HTTP KV Hit | OASP v3 KV Hit |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **C=1** | 213.6 | **223.0** | **+4.4%** | 296.6 ms | **237.1 ms (-20.1%)** | 64.07% | 63.93% |
| **C=2** | **412.3** | 403.3 | -2.2% | 309.2 ms | **257.0 ms (-16.9%)** | 63.93% | 63.93% |
| **C=4** | **388.8** | 372.6 (475.0 r1) | -4.2% | 326.6 ms | **287.6 ms (-11.9%)** | 63.93% | 63.93% |
| **C=8** | 549.3 | **578.8** | **+5.4%** | 379.6 ms | **291.7 ms (-23.2%)** | 63.93% | 63.93% |
| **C=16** | **583.1** | 531.6 (595.2 r1) | -8.8% | 435.7 ms | **377.7 ms (-13.3%)** | 63.93% | 63.93% |
| **C=32** | 609.5 | **794.4** (`789.2` no-pin) | **+30.3%** | 417.1 ms | 759.2 ms (**445.7 ms** no-pin) | 64.07% | 63.16% (**63.60%** no-pin) |
| **C=64** | **922.8** | 855.0 (`904.4` no-pin) | -7.3% (`-2.0%` no-pin) | **506.4 ms** | 4,479.7 ms* (**543.6 ms** no-pin) | **64.14%** | 51.48%* (**63.15%** no-pin) |

- **OASP Engine Health Counters (across all 1,792 live OASP turns)**: `ominix_oasp_chat_incremental_tok_hits_total = 1,192 / 1,192` (**100.0%** exact incremental delta tokenization on Turn 9/10 continuations), `ominix_oasp_chat_inline_pins_total = 1,792 / 1,792` (**100.0%** atomic inline pinning, `0` slow fallback HTTP pins), post-cleanup `active_pins = 0`, `stored_contexts = 0` (**0 leaks**).

### Known Issues & Follow-up Fixes (Tracked for Next Iteration)

1. **`C=64` OASP Physical Pinning SWA (`window_128`) Lock Contention (Root Cause Confirmed)**:
   - **Symptom**: On DeepSeek-V4.1-Flash (hybrid SWA + Full Attention), running `gaac-baseline` at `C=64` with `--oasp-pin` drops `KV hit` from `63.15%` (`--no-oasp-pin`) to `50.97%`–`51.48%` and raises TTFT P50 from `543.6 ms` to `4,479.7 ms`. Disabling only pinning (`--no-oasp-pin`) immediately restores `KV hit = 63.15%`, `TTFT P50 = 543.6 ms`, and `904.4 tok/s`.
   - **Root Cause**: `KvPinManager.pin()` calls `UnifiedRadixCache.lock(last_node)`, which locks **both** the 3.7M-token Full-Attention KV pool and the much smaller 205K-token SWA `window_128` sliding-window pool. At `C=64` (32 concurrently pinned chains per DP rank), locked SWA pages pressure the 205K `window_128` pool and force SWA eviction/miss on freshly unpinned Turn 9/10 transitions.
   - **Planned Fix**: Immediately call `cache.release_swa(lock_handle)` after `cache.lock(last_node)` in `sglang-opt/python/sglang/srt/mem_cache/kv_pin_manager.py` (using `UnifiedRadixCache.release_swa()` in `unified_radix_cache.py:1721`) so OASP physical pins protect Full-Attention KV while leaving the SWA sliding window evictable.
2. **High-Concurrency Prefill Chunk Size & `dp8` Topology Evaluation on `gaac-baseline`**:
   - On `gaac-baseline`'s multi-session trace (16–64 distinct 26K–66K sessions, ~36% cold prefill per turn), `throughput` (`DP2/TP4/EP4`) currently defaults to `--chunked-prefill-size 8192` and `--context-length 262144` (`128K TTFT = 6.76 s`, 1M TTFT not enabled).
   - **Planned Follow-up**: After landing the `release_swa()` fix, benchmark `dp2` with `--chunked-prefill-size 32768/65536` and `dp8` (`DP8/TP1/EP8`, CakeMix 266M KV) on `gaac-baseline` `C=1..64`, plus a `--context-length 1048576` run for 1M-token TTFT.
3. **End-to-End Agent Quality (`一、质量 quality`)**:
   - Local replay covers all infra metrics (`二、推理性能`); quality scoring over the 9 public tasks requires installing `octos` CLI + `python-pptx` and running external LLM judging (not bundled in `gaac-baseline`).

---

## 📁 Repository Structure

```text
OminiX-ds4f-Cuda/
├── src/                      # Native Rust OASP 1.0-draft gateway (dp_router Fits-First, WS/UDS, /v1/oasp/chat)
├── sglang-opt/               # Unified SM120 SGLang engine (Phase 4+5, CakeMix, OaspEngineCtxStore, KvPinManager)
├── scripts/
│   ├── ominix-cuda-ctl.sh      # Single-node 8-GPU topology controller (perf / throughput / dp8)
│   ├── launch_unified_ds4f.py  # One-command DP8/DP2/TP8 + sgl-router + Rust OASP launcher
│   ├── bench_topology_sweep.py # Ascend-aligned multi-topology OpenAI vs OASP concurrency sweep
│   ├── bench_oasp_kv_pressure.py # Ascend-aligned multi-tenant KV-eviction pressure A/B harness
│   └── sglang_opt/             # 8-GPU ablation, 262K concurrency, OASP A/B, and profiling harnesses
├── configs/
│   ├── models/1214.json        # Locked DeepSeek-V4.1-Flash-1214 checkpoint revision manifest
│   └── auth-dev.example.json   # Sanitized OASP gateway bearer-token auth template
├── docs/
│   ├── ARCHITECTURE.md         # System & memory architecture guide
│   ├── adr/                    # Hardware safety & kernel design ADRs (ADR-0001, ADR-0002)
│   └── benchmarks/             # Full 3-way merge report & raw 8-GPU benchmark JSON archives
└── tests/                    # 0-GPU CI tests (KvPinManager, merged Phase 5+OASP wiring, gateway)
```

---

## 📚 Documentation & Reports

- **GAAC Official Baseline (`gaac-org/gaac-baseline`) Evaluation Report (2026-12-24)**: [docs/benchmarks/GAAC_BASELINE_EVALUATION_REPORT.md](docs/benchmarks/GAAC_BASELINE_EVALUATION_REPORT.md) · [Raw JSONs/CSVs/SVGs](docs/benchmarks/gaac_baseline_20261224/)
- **Dynamic Multi-Rank OASP v3 & Multi-Topology Report (2026-12-24)**: [docs/benchmarks/OASP_DYNAMIC_ROUTING_AND_TOPOLOGY_REPORT.md](docs/benchmarks/OASP_DYNAMIC_ROUTING_AND_TOPOLOGY_REPORT.md) · [Raw JSONs](docs/benchmarks/oasp_v3_topology_20261224/)
- **3-Way Merge Benchmark Report (2026-12-24)**: [docs/benchmarks/PHASE5_CAKEMIX_OASP_MERGE_REPORT.md](docs/benchmarks/PHASE5_CAKEMIX_OASP_MERGE_REPORT.md) · [Raw JSONs](docs/benchmarks/phase5_cakemix_oasp_20261224/)
- **Architecture Guide**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **ADRs**: [ADR-0001: SM120 PCIe Safety & P0 Fixes](docs/adr/ADR-0001-sm120-hardware-safety-and-p0-fixes.md) · [ADR-0002: Card-Agnostic SM120 Kernels, Engram VMM & OASP KV Pin](docs/adr/ADR-0002-card-agnostic-sm120-kernels-engram-vmm-and-oasp-kv-pin.md)
- **Historical Reports**: [P0–P3 3-Way Integration Guide](docs/benchmarks/THREE_WAY_INTEGRATION_README.md) · [Phase 1–6 Gain-Ranked Report](docs/benchmarks/FINAL_OPTIMIZATION_REPORT.md)
- **Standalone SM120 Operator Library**: [OminiX-Cuda-ops](https://github.com/OminiX-ai/OminiX-Cuda-ops)

---

## 📄 License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
