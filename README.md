# OminiX DS4F CUDA

High-performance CUDA (`SM120` Blackwell) inference engine optimization and native Rust **OASP (`oasp/1.0-draft`)** gateway for **`DeepSeek-V4.1-Flash-1214`** (`285.50 GiB` GPU weights + `188.83 GiB` CPU-offloaded Engram, 40 target layers + 3-layer DSpark MTP, 384 FP4 routed experts) on **8× NVIDIA RTX PRO 6000 Blackwell Max-Q** (`96 GiB/GPU`, dual-socket PCIe Gen5, `1.0 TiB` host RAM).

The NVIDIA CUDA counterpart to [OminiX-ds4f-ascend](https://github.com/OminiX-ai/OminiX-ds4f-ascend) (8× Huawei Ascend 910B1) and [OminiX-ds4f-cluster](https://github.com/OminiX-ai/OminiX-ds4f-cluster) (Apple Silicon MLX/Metal).

- **Master Final Optimization Report (Ranked by Measured Gain):** [docs/benchmarks/FINAL_OPTIMIZATION_REPORT.md](docs/benchmarks/FINAL_OPTIMIZATION_REPORT.md)
- **Architecture guide:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Phase-by-Phase Reports (All 5 Phases Complete & 8-GPU Verified):**
  - **Phase 1 — 8-GPU L6 Hardware Screening & 5-Arm Ablation:** [reports/phase1/phase1_8gpu_ablation_20261221.md](reports/phase1/phase1_8gpu_ablation_20261221.md)
  - **Phase 2 — `9b0ad089` Rebase, Prefill Graph Fixes & OASP #1/#2:** [reports/phase1/phase2_9b0ad089_rebase_and_oasp12_20261221.md](reports/phase1/phase2_9b0ad089_rebase_and_oasp12_20261221.md)
  - **Phase 3 — Dual-NUMA PCIe-IPC AllReduce, DP8 vs TP8 & OASP #3:** [reports/phase1/phase3_8gpu_dual_numa_ipc_and_dp8_oasp3_20261221.md](reports/phase1/phase3_8gpu_dual_numa_ipc_and_dp8_oasp3_20261221.md)
  - **Phase 4 — Native OASP Priority Scheduling & Prometheus `/metrics` (OASP #4):** [reports/phase1/phase4_oasp_priority_and_metrics_20261221.md](reports/phase1/phase4_oasp_priority_and_metrics_20261221.md)
  - **Phase 5 — 3-Pair Official 8-GPU Acceptance & OASP #5 (`reasoning_effort="low"`):** [phase5_3pair_acceptance_8gpu_20261221.json](docs/benchmarks/phase5_3pair_acceptance_8gpu_20261221.json) · [oasp_kv_pressure_8gpu_thinking_low_20261221.json](docs/benchmarks/oasp_kv_pressure_8gpu_thinking_low_20261221.json)
  - **Base OASP A/B (`enable_thinking=False`) & Tier 0 Probes:** [reports/phase1/oasp_ab_8gpu_20261221.md](reports/phase1/oasp_ab_8gpu_20261221.md) · [reports/phase1/tier0_sm120_20261221.md](reports/phase1/tier0_sm120_20261221.md)
- **ADRs & Specs:** [ADR-0001](docs/adr/ADR-0001-sm120-hardware-safety-and-p0-fixes.md) · [ADR-0002](docs/adr/ADR-0002-card-agnostic-sm120-kernels-engram-vmm-and-oasp-kv-pin.md) · [SPEC.md](SPEC.md) · [Sibling Operator Repo (OminiX-Cuda-ops)](https://github.com/OminiX-ai/OminiX-Cuda-ops)

---

## Adaptation & Optimization Status (All 5 Phases Complete — 2026-12-21)

> **Milestone Summary:** All **5 unified optimization phases** and all **5 OASP parity items vs. `OminiX-ds4f-ascend`** are implemented and **verified live on 8× RTX PRO 6000 Blackwell Max-Q** under strict `8/8` GPU idle gating.
> - **8-GPU 3-Pair Alternating Official Acceptance (`opt --sm120-opt-profile` vs `B0 9b0ad089`):** **`+21.57%`** (`bs=1`), **`+15.83%`** (`bs=8` cold), **`+43.79%`** (`bs=16` shared), **`-10.2%`** (`prefix_prime` TTFT), all 3/3 pairs positive, all `P95 <= 92.4%` of B0, fixes 4 upstream `9b0ad089` `breakable_prefill_graph` crashes at `8192` tokens.
> - **8-GPU Native OASP vs. Stateless OpenAI HTTP (`reasoning_effort="low"`, thinking ON):** **`9.14×`** resumed TTFT (`2,389.8 → 261.4 ms`), **`6.50×`** full-turn latency, **`98.86%`** vs `0.00%` cache hit under `178.6K`-tok/wave eviction churn, **`114.7×`** wire reduction, **`6.23×`** eager 4-branch fan-out TTFT, **`9.38×`** priority queue interactive TTFT speedup (`14.48×` vs tail), **`0`** leaked KV pins.

| Area | Scope | Adaptation Level | Measured 8-GPU Evidence | Status |
| :--- | :--- | :---: | :--- | :---: |
| **P0 Safety & Correctness** | `NCCL_P2P_LEVEL=NODE` reboot guard, 5-site `breakable_prefill_graph` slice fix (`c1`/`c2`/`fp4_indexer`), `dspark.py` SM120 `mm_mxfp8` fix | **Complete** | Zero reboots; fixes upstream `B0` crash on `8192` prefill; `73/73` Python + `7/7` Rust + `13/13` GW tests | **Active** |
| **L5 SGLang `9b0ad089` Rebase** | Full rebase of `sglang-opt` from `0958d8a` → `9b0ad089` (`B0`) carrying all SM120 & OASP patches | **Complete** | `3.58×` `bs=16` TTFT recovery, `10.5×` `8192`-tok prefill speedup, `11.67M` KV token capacity | **Promoted** |
| **L6 Dual-NUMA Comm & SM120 Profile** | FlashInfer 4+4 Dual-NUMA PCIe-IPC AllReduce + `NCCL_P2P_READ_ENABLE=1` (`-4.6%..-15.1%`) + Max-Q FP8 fallback + `mHC` BF16×3 (`MIN_TOKENS=32`) + `per_numa_vmm` (`100%` 2 MiB huge pages); `wo_a` MXFP8 gated to `DP>1` only | **3-Pair 8-GPU Accepted** | `bs=1` **`+21.57%`** (`-18.6%` TPOT), `bs=8` **`+15.83%`**, `bs=16` **`+43.79%`** (`-37.3%` TPOT), all `P95 <= 92.4%` | **Promoted (`--sm120-opt-profile`)** |
| **L4–L3 Native OASP Gateway & Scheduler** | TP8/DP8 physical `UnifiedRadixCache` pinning, `warm_only` + `<30ms` fast-path, `pin_on_tool_calls_ttl_ms`, DP8 Sticky `cache_salt` routing (`98.8%` hit), `schedule.priority` forwarding, `reasoning_content` streaming, Prometheus `/metrics` | **5/5 Ascend Parity + 8-GPU A/B** | **`9.14×`** TTFT (`thinking=low`) / **`8.63×`** (`thinking=off`), **`114.7×`** wire, **`18.6×`** repeat warm, **`9.38×`** priority TTFT, `0` leaks | **Complete (`--oasp-kv-pin --priority-scheduling`)** |
| **Standalone Operator Library** | Extracted `mxfp8_epilogue.py`, `sm120_wo_a_mxfp8.py`, `sm120_p2_comm.py` into [OminiX-Cuda-ops](https://github.com/OminiX-ai/OminiX-Cuda-ops) + 0-GPU CI tests + 8-GPU L6 screening | **Complete** | `0` SGLang imports (AST-verified), `4/4` 0-GPU CPU CI tests pass, 8-GPU L6 archived | **Complete** |

---

## Key 8-GPU Benchmarks (`8× NVIDIA RTX PRO 6000 Blackwell Max-Q`)

### 1. Official 3-Pair Alternating 8-GPU Engine Acceptance (`B0 9b0ad089` vs `opt --sm120-opt-profile`, `TP8/EP8`)

| Workload | `B0` Median (Peak) | **`opt --sm120-opt-profile` Median (Peak)** | **Throughput Gain (3 Pairs)** | **Latency Ratio (`opt/B0`)** | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`bs=1` (`256in/128out`)** | `321.47 t/s` (`321.84`) · `54.62 ms` · `2.69 ms` | **`390.55 t/s` (`390.81`) · `48.54 ms` · `2.19 ms`** | **`+21.57%`** (`+22.1 / +21.3 / +21.6%`) | TTFT `88.5%` · TPOT `81.4%` (`-18.6%`) | **PASS** |
| **`bs=8` cold (`2048in/128out`)** | `827.28 t/s` (`832.93`) · `243.59 ms` · `5.93 ms` | **`958.22 t/s` (`958.82`) · `219.61 ms` · `4.89 ms`** | **`+15.83%`** (`+14.8 / +15.8 / +16.7%`) | TTFT `90.1%` · TPOT `82.5%` (`-17.5%`) | **PASS** |
| **`bs=16` shared (`66.7%` hit)** | `1,019.36 t/s` (`1,038.62`) · `355.82 ms` · `11.93 ms` | **`1,493.44 t/s` (`1,502.11`) · `324.29 ms` · `7.51 ms`** | **`+43.79%`** (`+43.5 / +43.8 / +46.8%`) | TTFT `91.7%` · TPOT `62.7%` (`-37.3%`) | **PASS** |
| **`prefix_prime` (`768` cold)** | `96.13 ms` TTFT | **`86.55 ms` (`86.08 ms`) TTFT** | **`-10.2%` TTFT** | TTFT `89.8%` | **PASS** |
| **`bs=4×2048` (`8192in`)** | Crashes (`c1/c2/fp4_indexer` bug) | **`395–499 ms` TTFT · `156.5 t/s`** | **Bug fixed (3/3 pass)** | — | **PASS** |
| **Cold Boot Time** | `447.1 s` (`425–449 s`) | **`381.1 s` (`367–385 s`)** | **`-66.0 s` (`-14.8%`)** | — | **PASS** |

> **Active Path Audit & Next Pure-Engine Headroom** (full breakdown in [FINAL_OPTIMIZATION_REPORT.md](docs/benchmarks/FINAL_OPTIMIZATION_REPORT.md)):
> - **Active in `TP8/EP8`:** FlashInfer 4+4 PCIe-IPC AllReduce (`SGLANG_ENABLE_PCIE_IPC_ALLREDUCE=1`) + `NCCL_P2P_READ_ENABLE=1` + `per_numa_vmm` (`+15.1%` at `bs=1`, `+34.1%` at `bs=16`), plus `MAXQ_SERVER_CONFIG_FALLBACK` & `MHC_BF16X3 (MIN_TOKENS=32)` adding another `+5.8%..+6.1%` and `-23.8%` long-prefill TTFT.
> - **Not active in `TP8/EP8` (and why):** `sm120_wo_a_mxfp8` (regresses `+0.62 ms/step` at `G=4`, gated to `DP>1`), `sm120_routed_mxfp8_gather` & `lm_head MXFP8` (`DP>1` only), and `sm120_p2_comm.py` (`PinnedShmPairWorkspace` / `IntraNumaSparseIpcWorkspace`, not yet wired into EP8 MoE dispatch/combine — still on NCCL).
> - **Next Pure-Engine Roadmap (Phase 6, aligned at DS4F max `--context 262144`):** (1) Wire `sm120_p2_comm` into 8-GPU EP8 MoE communication; (2) Benchmark high concurrency (`bs=32/64/128`) & `TP8` vs `DP8` crossover at max `262144` context; (3) Full 8-GPU Torch/CUDA profiler breakdown.

### 2. 8-GPU Native OASP vs. Stateless OpenAI HTTP (Both `reasoning_effort="low"` Thinking-ON & `none` Thinking-OFF)

Controlled A/B on the **exact same live 8-GPU `--sm120-opt-profile --oasp-kv-pin` engine** (`max_total_tokens=131072`, `178.6K` tok/wave eviction churn, `16K` 4-branch fan-out):

| Scenario & Metric | Stateless OpenAI HTTP | **Native OASP (`thinking=OFF`)** | **Native OASP (`reasoning_effort="low"`, Thinking-ON)** | **Best OASP Advantage** |
| :--- | ---: | ---: | ---: | :--- |
| **A. Resumed TTFT p50** | `2,251.8 / 2,389.8 ms` | `261.0 ms` (`8.63×`) | **`261.4 ms` (`9.14×`)** | **`9.14×` faster (`-89.1%`)** |
| **A. Resumed Full-Turn mean** | `3,155.2 / 3,305.0 ms` | `533.2 ms` (`5.92×`) | **`508.1 ms` (`6.50×`)** | **`6.50×` faster (`-84.6%`)** |
| **A. Prefix Cache Hit Rate** | `0.00%` | `98.97%` | **`98.86%`** (`47,616` tok pinned) | **`+98.97 pp`** |
| **A. Resumed Wire Payload** | `324.32 / 324.55 KB` | `2.83 KB` (`114.6×`) | **`2.83 KB` (`114.7×`)** | **`114.7×` smaller (`-99.1%`)** |
| **B. 4-Branch Fan-Out TTFT p50** | `1,294.5 / 1,723.5 ms` | `266.4 ms` (`4.86×`) | **`276.5 ms` (`6.23×`)** | **`6.23×` faster (`-84.0%`)** |
| **C. Priority Contention TTFT** | `2,585.6 ms` queued bg (`3,989.6 ms` max) | — | **`275.6 ms`** interactive (`prio=220`) | **`9.38×` vs queued / `14.48×` vs tail** |
| **D. Repeat `warm_only` Latency** | `516.96–1,208.73 ms` cold | — | **`27.73–72.02 ms`** (`warm_fast_path`) | **`16.8×–18.6×` faster (0 GPU compute)** |
| **Post-`ctx.drop` Pin Leaks** | N/A | **`0`** | **`0`** | **Zero leaks across all runs** |

---

## Reproducible Setup & Quick Start

### Prerequisites
- **Hardware**: 8× NVIDIA RTX PRO 6000 Blackwell Max-Q (`SM120`, 96 GiB/GPU, Dual-NUMA PCIe Gen5, `>= 512 GiB` host RAM).
- **Mandatory Dual-Socket Safety Env**: Always enforce `NCCL_P2P_LEVEL=NODE`, `NCCL_IB_DISABLE=1`, and `unset NCCL_IB_HCA` (never `NCCL_P2P_LEVEL=SYS`).
- **Software**: Linux, CUDA 13.0, Python 3.12 (`/opt/sglang/bin/python3`), Rust `1.94.1` (`rust-toolchain.toml`).

### 1. Run Unit & Mock-Gateway Regression Tests (0 GPU)
```bash
python3 -B -m unittest discover -s tests
python3 -B -m unittest discover -s tests/phase1/tools
cargo test --locked --offline
cargo build --release --locked --offline
python3 -B tests/sglang_gateway.py
```

### 2. Launch 8-GPU Production Engine & Rust OASP Gateway
```bash
export NCCL_P2P_LEVEL=NODE NCCL_IB_DISABLE=1
unset NCCL_IB_HCA

# Terminal 1: Launch 8-GPU TP8/EP8 SM120-optimized SGLang engine with OASP KV Pin & Priority Scheduling
python3 -B scripts/start_ds4f.py \
  --engine opt --model-path /models/DeepSeek-V4.1-Flash-1214 \
  --python /opt/sglang/bin/python3 --port 31010 \
  --sm120-opt-profile --oasp-kv-pin --priority-scheduling

# Terminal 2: Launch Native Rust OASP Gateway (WS :18193, UDS, Prometheus /metrics)
./target/release/ominix-ds4f-cuda \
  --sglang-url http://127.0.0.1:31010 \
  --auth-config configs/auth-dev.json \
  --listen 127.0.0.1:18193 --uds .cache/oasp.sock
```

### 3. Reproduce 8-GPU Official Acceptance & OASP A/B Benchmarks
```bash
# 8-GPU OASP vs OpenAI HTTP A/B (thinking-ON: reasoning_effort="low")
python3 -u scripts/sglang_opt/bench_oasp_vs_openai_8gpu.py \
  --sm120-opt-profile --phase1-graphs --reasoning-effort low --max-tokens 128 \
  --out-json docs/benchmarks/oasp_kv_pressure_8gpu_thinking_low_20261221.json

# 8-GPU B0 vs opt (--sm120-opt-profile) single pair
python3 -u scripts/sglang_opt/bench_8gpu_ablation.py \
  --name opt_1 --engine opt --sm120-opt-profile \
  --log /tmp/opt_1.log --out /tmp/opt_1.json
```

---

## Repository Layout

| Path | Role |
| :--- | :--- |
| `src/` (`main.rs`, `runtime.rs`, `runtime/remote.rs`, `sglang.rs`, `transport.rs`) | Native Rust OASP `1.0-draft` gateway, auth, context tree, physical KV pin/warm, priority forwarding, reasoning streaming, Prometheus `/metrics` |
| `sglang-opt/` | Rebased `9b0ad089` SGLang SM120 engine (4+4 Dual-NUMA PCIe-IPC AR, `kv_pin_manager`, DP8 sticky routing, `engram` VMM, `mhc` BF16×3, `dspark`/`breakable_prefill_graph` fixes) |
| `scripts/` (`start_ds4f.py`, `sglang_opt/bench_8gpu_ablation.py`, `bench_oasp_vs_openai_8gpu.py`) | Unified `B0`/`opt` launcher, 8-GPU 3-pair acceptance harness, 8-GPU OASP A/B suite |
| `docs/benchmarks/FINAL_OPTIMIZATION_REPORT.md` | Master gain-ranked final optimization report covering all 5 phases & 5 OASP gaps |
| `reports/phase1/` | Phase 1–4 detailed reports & historical interactive report |
| `tests/` | Python (`73`), gateway (`sglang_gateway.py`), and Rust (`7`) regression suites |

---

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
