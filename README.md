# OminiX DS4F CUDA

High-performance NVIDIA Blackwell (`SM120`) CUDA inference engine and native Rust **OASP (`oasp/1.0-draft`)** gateway for **`DeepSeek-V4.1-Flash-1214`** (`285.50 GiB` GPU weights + `188.83 GiB` CPU-offloaded Engram, 40 target layers + DSpark MTP, 384 FP4 routed experts) on **8× NVIDIA RTX PRO 6000 Blackwell Max-Q** (`96 GiB/GPU`, dual-socket PCIe Gen5, `1.0 TiB` host RAM).

The NVIDIA CUDA counterpart to [OminiX-ds4f-ascend](https://github.com/OminiX-ai/OminiX-ds4f-ascend) (8× Huawei Ascend 910B1) and [OminiX-ds4f-cluster](https://github.com/OminiX-ai/OminiX-ds4f-cluster) (Apple Silicon MLX/Metal).

- **Architecture guide:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Phase 5 + Real CakeMix + OASP 3-Way Merge Benchmark Report (2026-12-24):** [docs/benchmarks/PHASE5_CAKEMIX_OASP_MERGE_REPORT.md](docs/benchmarks/PHASE5_CAKEMIX_OASP_MERGE_REPORT.md)
  - **Raw 3-Way Same-Config 8-GPU JSONs (`maolin_p5` vs `ominix_orig` vs `merged`):** [docs/benchmarks/phase5_cakemix_oasp_20261224/](docs/benchmarks/phase5_cakemix_oasp_20261224/)
- **Historical 3-Way Integration Guide (P0–P3):** [docs/benchmarks/THREE_WAY_INTEGRATION_README.md](docs/benchmarks/THREE_WAY_INTEGRATION_README.md)
  - **Raw 3-Way + P0 8-GPU Benchmark JSONs (10 arms):** [docs/benchmarks/three_way_20261222/](docs/benchmarks/three_way_20261222/)
- **Historical Phase 1–6 Optimization Report (Ranked by Measured Gain):** [docs/benchmarks/FINAL_OPTIMIZATION_REPORT.md](docs/benchmarks/FINAL_OPTIMIZATION_REPORT.md)
  - **Raw 8-GPU Benchmark JSONs:** [3-Pair Engine Acceptance](docs/benchmarks/phase5_3pair_acceptance_8gpu_20261221.json) · [OASP A/B Thinking-ON (`low`)](docs/benchmarks/oasp_kv_pressure_8gpu_thinking_low_20261221.json) · [OASP A/B Thinking-OFF](docs/benchmarks/oasp_kv_pressure_8gpu_20261221.json) · [Priority & `/metrics`](docs/benchmarks/phase4_oasp_priority_metrics_8gpu_20261221.json) · [8-GPU Hierarchical Sparse RS](docs/benchmarks/phase6_step1_hier_rs_8gpu_20261222.json)
- **ADRs:**
  - [ADR-0001: SM120 Dual-Socket PCIe Safety & P0 Correctness Fixes](docs/adr/ADR-0001-sm120-hardware-safety-and-p0-fixes.md)
  - [ADR-0002: Card-Agnostic SM120 Kernels, Engram CUDA VMM & OASP Physical KV Pinning](docs/adr/ADR-0002-card-agnostic-sm120-kernels-engram-vmm-and-oasp-kv-pin.md)
- **Standalone Operator Library:** [OminiX-Cuda-ops](https://github.com/OminiX-ai/OminiX-Cuda-ops)

---

## Benchmarks (8× NVIDIA RTX PRO 6000 Blackwell Max-Q)

All measurements enforce `NCCL_P2P_LEVEL=NODE`, `NCCL_IB_DISABLE=1`, `--context-length 262144`, and exclusive 8-GPU idle checks before launch and after teardown.

### 0. Unified 3-Way Merged Champion (`OminiX DS4F CUDA`, P0–P3 + Final Verified)

Single unified codebase combining **`maolin Phase 3`** (zero-NCCL PCIe/SHM hierarchical comm + DMA overlap), **`kamico`** fast-boot/control flags, **Official SGLang `#53503` + `#55624` + `#55118` (SM120 FA4 `ldmatrix`) + `#54412` (Engram `preadv`) + `#60529/#59194/#56180` KV/HiCache fixes**, **`maolin 0002` SWA `#gate-lost-token` counter**, **`--enable-dynamic-chunking`**, **`--radix-eviction-policy priority`**, **`maolin PR #1`** SM120 FP8 block GEMV (auto-enabled in `--mode tp8`), and **native Rust OASP L1 physical KV pinning** (fixed across all 8 DP ranks via `get_parallel().dp_rank`). See [THREE_WAY_INTEGRATION_README.md](docs/benchmarks/THREE_WAY_INTEGRATION_README.md) for all 21 raw 8-GPU benchmark arms, KV Cache 10× post-churn TTFT results, config recipes, and avoidance rules.

| Arm / Profile | Cold Boot | `C=1` (`TPOT`) | `C=16` | `C=64` | `C=128` (`TPOT`) | `C=256` | `32K` TTFT (`/u`) | `18K C=32` | KV Churn / OASP / Burst |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `kamico` (stock DP8) | 362.1 s | 54.7 (`7.82 ms`) | 370.5 | 849.2 | 963.6 (`52.61 ms`) | 1,057.0 | 16.33 s (`164.9`) | 531.2 | — |
| `maolin` (Phase 3 DP8) | 726.1 s | 116.1 (`4.86 ms`) | 341.2 | 1,231.5 | 1,403.3 (`32.82 ms`) | 2,151.2 | 12.48 s (`224.2`) | 739.9 | L0 (no pin) |
| **`Merged DP8 + OASP` (Final Default)** | **350.1 s** (-52%) | 120.9 (**`4.06 ms`**) | **437.9** (`5.39 ms`) | **1,512.3** (`8.92 ms`) | **2,028.9** (`12.64 ms`) | **2,368.3** | 11.89 s (`221.4`) | **1,066.3** | **`10.0×` post-churn TTFT (`99.2%` hit) · `35×` warm · `192/192` burst `4,711 tok/s` · 0 leaks** |
| **`Merged TP8 + PR#1 + OASP` (`C≤16`)** | 514.1 s | **154.4** (**`3.70 ms`**) | **440.4** | 707.2 | 359.0 (`232.08 ms`) | — | **7.16 s** (**`270.4`**) | 473.4 | **`30.24×` (`19.1 ms`) / `2.78×` prio / 0 leaks** |

> **One-command unified launch:** `python3 scripts/launch_unified_ds4f.py --mode dp8 --with-router --with-oasp-gateway` (default champion; pass `--mode tp8` for `C≤16` ultra-low-latency).

### 1. Pure Inference Engine: `OminiX DS4F CUDA` vs. Pure Upstream SGLang (`B0 9b0ad089`)

3 alternating cold-boot pairs (`B0_1 → opt_1 → B0_2 → opt_2 → B0_3 → opt_3`) on `TP8/EP8` with `--sm120-opt-profile`, reporting **3-pair medians** (peak in parentheses). Both engines are **5/5 deterministic** across cold boots; all workloads pass promotion gates (3/3 positive, median ≥ +3%, P95 ≤ 105%).

| Workload | Pure SGLang (`B0`) | **OminiX DS4F CUDA** | **Speedup** | **TTFT p50** | **TPOT p50** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **C=1 Decode** (256 in / 128 out) | 321.47 tok/s | **390.55 tok/s** (390.81) | **+21.57%** (1.22×) | **48.54 ms** (-11.5%) | **2.19 ms** (-18.6%) |
| **Cold Prefix Prime** (768 in) | 96.13 ms TTFT | **86.55 ms TTFT** (86.08) | **-10.16% TTFT** | **86.55 ms** | — |
| **C=8 Cold** (2048 in / 128 out) | 827.28 tok/s | **958.22 tok/s** (958.82) | **+15.83%** (1.16×) | **219.61 ms** (-9.9%) | **4.89 ms** (-17.5%) |
| **C=16 Shared** (66.7% hit, 128 out) | 1,019.36 tok/s | **1,493.44 tok/s** (1,502.11) | **+43.79%** (1.44×) | **324.29 ms** (-8.3%) | **7.51 ms** (-37.3%) |
| **C=4 Long Prefill** (4×2048 = 8192 in) | Crashes (`c2.cuh:476`) | **156.50 tok/s** (3/3 pass) | **Upstream crash fixed** | **395–499 ms** | **5.75–5.92 ms** |
| **8-GPU Cold Boot Time** | 447.1 s | **381.1 s** (367.1 s) | **-66.0 s** (-14.8%) | — | — |

> **High-Concurrency `DP8/EP8` Snapshot (`--context 262144` max server context):** After fixing the CUDA `sm120_routed_mxfp8_gather` path in `moe_transport.py`, `DP8` scales to **1,529.61 tok/s** at C=32, **2,307.24 tok/s** at C=64, and **2,494.85 tok/s** at C=128 (`TP8/EP8` remains optimal for low-to-medium latency C=1..16).

### 2. Native OASP (`oasp/1.0-draft`) vs. Stateless OpenAI HTTP (Same 8-GPU Engine)

Controlled A/B on the exact same live 8× RTX PRO 6000 `--sm120-opt-profile --oasp-kv-pin` server (`max_total_tokens=131072`, `178.6K` tok/wave eviction churn, `16K` 4-branch fan-out, 0 leaked KV pins post-`ctx.drop`):

| Scenario & Metric | Stateless OpenAI HTTP | **Native OASP (`thinking=OFF`)** | **Native OASP (`reasoning_effort=low`)** | **Best OASP Gain** |
| :--- | :---: | :---: | :---: | :---: |
| **KV Churn — Resumed TTFT p50** | 2,251.8 / 2,389.8 ms | **261.0 ms** (8.63×) | **261.4 ms** (9.14×) | **9.14× faster** (-89.1%) |
| **KV Churn — Full Turn Mean** | 3,155.2 / 3,305.0 ms | **533.2 ms** (5.92×) | **508.1 ms** (6.50×) | **6.50× faster** (-84.6%) |
| **KV Churn — Prefix Cache Hit** | 0.00% | **98.97%** | **98.86%** (47,616 tok pinned) | **+98.97 pp** |
| **KV Churn — Resumed Wire (6 turns)** | 324.32 / 324.55 KB | **2.83 KB** (114.6×) | **2.83 KB** (114.7×) | **114.7× smaller** (-99.1%) |
| **4-Branch Eager Fan-Out TTFT p50** | 1,294.5 / 1,723.5 ms | **266.4 ms** (4.86×) | **276.5 ms** (6.23×) | **6.23× faster** (-84.0%) |
| **Queue Contention Priority TTFT** | 2,585.6 ms (max 3,989.6 ms) | — | **275.6 ms** (prio=220 vs 20) | **9.38×** (14.48× vs tail) |
| **Repeat `warm_only` Latency** | 517.0–1,208.7 ms (cold) | — | **27.7–72.0 ms** (0 GPU compute) | **16.8×–18.6× faster** |
| **DP8 Sticky `cache_salt` Hit Rate** | 8.33% (non-sticky) | **98.80%** | — | **11.86× hit rate** |

---

## Custom SM120 Kernels, Dual-NUMA Collectives & OASP Stack

| # | Component | Scope & Mechanism | Hardware Verification | Speedup / Impact | Status |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | **4+4 Dual-NUMA PCIe-IPC AR** | FlashInfer `PcieIpcAllReduceWorkspace` + `NCCL_P2P_READ_ENABLE=1` (`NODE` safe) | 3-pair 8-GPU accepted | **+15.8% to +43.8%** E2E | Active (`TP8`) |
| 2 | **`Sm120HierarchicalReduceScatter`** | 2-stage 8-GPU sparse RS: 4-GPU intra-NUMA IPC → 2-GPU cross-NUMA `/dev/shm` | 50× CG exact, `cos=0.999995` | **1.17×–2.25×** vs 8-GPU NCCL | Active (`DP8`) |
| 3 | **Max-Q FP8 GEMM Fallback** | 7 Server-Edition `[32, 32]` FP8 GEMM configs for RTX PRO 6000 Max-Q | 37/37 unit tests + 8-GPU | **+5.8%–6.1%** over IPC alone | Active |
| 4 | **`sm120_mhc_bf16x3`** | BF16×3 packed mHC Sinkhorn/projection (`MIN_TOKENS=32`) | `max_abs_err=0.0`, 50× CG | **1.69×** (M=2048), -23.8% prefill | Active |
| 5 | **Engram `per_numa_vmm`** | CUDA Driver VMM `HOST_NUMA` 2 MiB huge pages + `SCM_RIGHTS` FD sharing | `numa_miss=0`, 100% 2 MiB | **1.09×–1.14×** (188.8 GiB) | Active |
| 6 | **`sm120_routed_mxfp8_gather`** | Fused MXFP8 pack/unpack + 128×4 swizzle + `pad_id=384` | 100% bit-exact, 50× CG | **2.09×–2.15×**, -48.1% wire | Active (`DP>1`) |
| 7 | **Shared 1D MXFP8 `lm_head`** | Reuses FP8 weights (`backend="auto"`, zero extra VRAM) | `cos=0.99930`, 50× CG | **1.56×–2.90×** | Active (`DP>1`) |
| 8 | **`sm120_wo_a_mxfp8`** | Triton Swap-AB `tl.dot_scaled` MXFP8 `wo_a` + fused `wo_b` swizzle | `cos=0.99930`, -1.28 GiB | 1.54× microbench (regresses `TP8`) | Gated (`DP>1` only) |
| 9 | **Native Rust OASP Gateway** | WS/UDS `oasp/1.0-draft`, physical `UnifiedRadixCache` pin, `warm_only`, `pin_on_tool_calls`, priority forwarding, `reasoning` streaming, `/metrics` | 8-GPU A/B, 0 leaks | **9.14×** TTFT, **114.7×** wire | Active (`--oasp-kv-pin`) |

---

## Reproducible End-to-End Setup & Verification

### Prerequisites
- **Hardware:** 8× NVIDIA RTX PRO 6000 Blackwell Max-Q (`SM120`, 96 GiB/GPU, dual-NUMA PCIe Gen5, ≥ 512 GiB host RAM).
- **Mandatory Dual-Socket Safety Env:** Always set `NCCL_P2P_LEVEL=NODE`, `NCCL_IB_DISABLE=1`, and `unset NCCL_IB_HCA` (never `NCCL_P2P_LEVEL=SYS` on dual-socket SM120 PCIe).
- **Software:** Linux, CUDA 13.0+, Python 3.12 (SGLang environment), Rust `1.94.1` (`rust-toolchain.toml`).

### 1. Build Gateway & Run 0-GPU Unit Tests
```bash
cargo test --locked --offline
cargo build --release --locked --offline

python3 -B -m unittest discover -s tests -p "test_*.py"
python3 -B tests/sglang_gateway.py
```

### 2. Launch 8-GPU Engine & Native Rust OASP Gateway
```bash
export NCCL_P2P_LEVEL=NODE NCCL_IB_DISABLE=1
unset NCCL_IB_HCA

# Terminal 1: Launch 8-GPU TP8/EP8 SM120-optimized SGLang engine
python3 -B scripts/start_ds4f.py \
  --engine opt \
  --model-path /models/DeepSeek-V4.1-Flash-1214 \
  --python /opt/sglang/bin/python3 \
  --context 262144 --chunk 8192 --port 31010 \
  --sm120-opt-profile --oasp-kv-pin --priority-scheduling

# Terminal 2: Launch Rust OASP Gateway (WS :18193, UDS, Prometheus /metrics)
./target/release/ominix-ds4f-cuda \
  --sglang-url http://127.0.0.1:31010 \
  --auth-config configs/auth-dev.json \
  --listen 127.0.0.1:18193 --uds .cache/oasp.sock
```

### 3. Reproduce 8-GPU Benchmarks
```bash
# Pure engine B0 vs opt (--sm120-opt-profile)
python3 -u scripts/sglang_opt/bench_8gpu_ablation.py \
  --name opt_1 --engine opt --sm120-opt-profile \
  --log /tmp/opt_1.log --out /tmp/opt_1.json

# High-concurrency 262K max-context benchmark (bs=1..128)
python3 -u scripts/sglang_opt/bench_8gpu_maxctx_highconc.py \
  --name opt_maxctx_tp8 --engine opt --sm120-opt-profile \
  --context 262144 --batches 1,16,32,64,128 \
  --log /tmp/opt_262k.log --out /tmp/opt_262k.json

# Native OASP vs Stateless OpenAI HTTP A/B (thinking ON: reasoning_effort=low)
python3 -u scripts/sglang_opt/bench_oasp_vs_openai_8gpu.py \
  --sm120-opt-profile --phase1-graphs --reasoning-effort low --max-tokens 128 \
  --out-json /tmp/oasp_ab_low.json
```

---

## Repository Layout

| Path | Role |
| :--- | :--- |
| `src/` | Native Rust OASP `1.0-draft` gateway (WS/UDS, context tree, KV pin/warm, priority forwarding, reasoning streaming, `/metrics`) |
| `sglang-opt/` | Rebased `9b0ad089` SGLang SM120 engine (4+4 PCIe-IPC AR, `Sm120HierarchicalReduceScatter`, `kv_pin_manager`, Engram VMM, mHC BF16×3, prefill-graph fixes) |
| `scripts/` | `start_ds4f.py` launcher, 8-GPU ablation / 262K high-concurrency / OASP A/B / profiler scripts, and `microbench/` probes |
| `configs/models/1214.json` | Locked `DeepSeek-V4.1-Flash-1214` checkpoint revision manifest |
| `docs/` | Architecture guide ([ARCHITECTURE.md](docs/ARCHITECTURE.md)), ADRs ([docs/adr/](docs/adr/)), and gain-ranked benchmark report & JSONs ([docs/benchmarks/](docs/benchmarks/)) |
| `tests/` | Unit tests for gateway (`sglang_gateway.py`), KV pin manager, launcher, SM120 operators, and Rust SDK interop |

---

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
