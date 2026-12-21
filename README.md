# OminiX DS4F CUDA

High-performance CUDA (`SM120` Blackwell) inference engine optimization and native Rust **OASP (`oasp/1.0-draft`)** gateway for **`DeepSeek-V4.1-Flash-1214`** (`285.50 GiB` GPU weights + `188.83 GiB` CPU-offloaded Engram, 40 target layers + 3-layer DSpark MTP, 384 FP4 routed experts) on **8× NVIDIA RTX PRO 6000 Blackwell Max-Q** (`96 GiB/GPU`, dual-socket PCIe Gen5, `1.0 TiB` host RAM).

The NVIDIA CUDA counterpart to [OminiX-ds4f-ascend](https://github.com/OminiX-ai/OminiX-ds4f-ascend) (8× Huawei Ascend 910B1) and [OminiX-ds4f-cluster](https://github.com/OminiX-ai/OminiX-ds4f-cluster) (Apple Silicon MLX/Metal).

- **Architecture guide:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Adaptation status & full benchmark report:** [docs/benchmarks/CUDA_STATUS_AND_RESULTS.md](docs/benchmarks/CUDA_STATUS_AND_RESULTS.md)
  - **Tier 0 1/2/4-GPU & OASP verification (`2026-12-21`):** [reports/phase1/tier0_sm120_20261221.md](reports/phase1/tier0_sm120_20261221.md)
  - **8-GPU Native OASP vs. OpenAI HTTP A/B benchmark (`2026-12-21`):** [reports/phase1/oasp_ab_8gpu_20261221.md](reports/phase1/oasp_ab_8gpu_20261221.md)
  - **4-GPU NUMA-0 end-to-end paired validation (`2026-12-21`):** [reports/phase1/dev4gpu_sm120_20261221.md](reports/phase1/dev4gpu_sm120_20261221.md)
  - **Phase 1 historical 8-GPU interactive report:** [reports/phase1/index.html](reports/phase1/index.html)
- **ADRs:**
  - [ADR-0001: SM120 Dual-Socket PCIe Safety & P0 Correctness Fixes](docs/adr/ADR-0001-sm120-hardware-safety-and-p0-fixes.md)
  - [ADR-0002: Card-Agnostic SM120 Kernels, Engram CUDA VMM & OASP Physical KV Pinning](docs/adr/ADR-0002-card-agnostic-sm120-kernels-engram-vmm-and-oasp-kv-pin.md)
- **Execution contract & promotion gates:** [SPEC.md](SPEC.md) · [CUDA-PLAN.md](CUDA-PLAN.md) · [Sibling Operator Repo (OminiX-Cuda-ops)](https://github.com/OminiX-ai/OminiX-Cuda-ops)

---

## Adaptation & Optimization Status (as of 2026-12-21)

> **Current hardware window:** All **8 GPUs (`GPU 0..7`)** on arena node `G1` are online. **Native OASP physical `UnifiedRadixCache` KV pinning (`oasp/1.0-draft`) is complete and 8-GPU A/B verified** (`8.63×` resumed TTFT speedup, `98.97%` vs `0.00%` cache hit under KV eviction churn, `114.6×` wire reduction, `0` leaked pins). SM120 kernel/comm/Engram optimizations remain opt-in via `--sm120-opt-profile` pending prefill regression ablation and `0958d8a → 9b0ad089` base alignment.

| Area | Scope | Adaptation Level | Measured Evidence | Status |
| :--- | :--- | :---: | :--- | :--- |
| **P0 Safety & Correctness** | `NCCL_P2P_LEVEL=NODE` reboot guard, DP8 shared-expert CG fix, `c2.cuh:476` prefill CG slice fix | **Complete** | Zero host reboots; `B0 DP4` crash reproduced & fixed in `opt`; `73/73` unit tests | **Active** |
| **L6 SM120 Compute Kernels** | `wo_a` Triton Swap-AB MXFP8, shared 1D MXFP8 `lm_head` (DP), BF16×3 packed `mHC`, routed-MXFP8 gather + `pad_id=384`, Max-Q→Server FP8 fallback | **Tier 0 Complete / 4-GPU Paired** | 1-GPU `1.04×–2.90×`, `-48.06%` MoE wire, `-1.28 GiB/GPU`; 4-GPU `bs=1` **`+7.30%`** decode | **Opt-In** *(large-T prefill regression open)* |
| **L6 Dual-NUMA PCIe Comm** | 2-GPU cross-NUMA `PinnedShmPairWorkspace` (`GPU 0↔4`) + 4-GPU intra-NUMA `IntraNumaSparseIpcWorkspace` (`GPU 0..3`) | **Tier 0 Complete** | Cross-NUMA `1.13×–1.84×`; Intra-NUMA **`1.92×–2.72×`** vs NCCL; `0.0` err; 50× CG exact | **Ready for 8-GPU wiring** |
| **L5 CPU Engram (`188.83 GiB`)** | `per_numa_vmm`: CUDA Driver VMM `HOST_NUMA` 2 MiB pages + `AF_UNIX SCM_RIGHTS` POSIX FD sharing | **4-GPU Verified** | `0% → 100%` 2 MiB huge pages (bypasses `shmem_enabled='never'`), `numa_miss=0`, **`1.09×–1.14×`** | **Opt-In** (`--engram-replication per_numa_vmm`) |
| **L5 SGLang Base Alignment** | Upgrade `sglang-opt` base from `0958d8a` (Dec 3) → `9b0ad089` (Dec 16 `B0`) | **Not Started** | Base lag costs `-59.4%` KV tokens (`927k` vs `2.28M`) & blocks 4-GPU DP4 SWA budget | **High-Priority Next** |
| **L4–L3 Native OASP Gateway** | Rust WS/UDS gateway + TP8 scheduler `UnifiedRadixCache` `TreeLock` pinning (`ctx.hint`/`ctx.pin`/`ctx.fork warm="eager"`/`ctx.drop`) | **8-GPU A/B Verified** | **`8.63×`** resumed TTFT, **`5.92×`** turn latency, **`98.97%`** vs `0.0%` hit under churn, **`114.6×`** wire reduction, `0` leaks | **Complete (`--oasp-kv-pin`)** |

---

## Benchmarks

### 1. 8-GPU Native OASP vs. Stateless OpenAI HTTP (`DeepSeek-V4.1-Flash-1214`, `TP8/EP8`)

Controlled A/B on the **exact same live 8× RTX PRO 6000 Blackwell Max-Q engine** (`sglang-opt --oasp-kv-pin --context 32768 --chunk 8192 --max-total-tokens 131072`, `temperature=0.0`, `enable_thinking=False`, `max_tokens=64`), matching the [OminiX-ds4f-ascend](https://github.com/OminiX-ai/OminiX-ds4f-ascend) KV-eviction-pressure protocol. Full report: [reports/phase1/oasp_ab_8gpu_20261221.md](reports/phase1/oasp_ab_8gpu_20261221.md) · Raw JSON: [oasp_kv_pressure_8gpu_20261221.json](docs/benchmarks/oasp_kv_pressure_8gpu_20261221.json).

**Scenario A — Multi-Turn Long-Context KV-Eviction Pressure** (`2` agents × `~23.8K` tok × `4` turns, `8 × ~22.3K = ~178.6K` tok/wave background churn > `131K` KV pool):

| Metric (Resumed Turns 2–4, `N=6`) | Stateless OpenAI HTTP | **Native OASP WS + Physical RadixCache Pin** | **OASP Advantage** |
| :--- | ---: | ---: | :--- |
| **Resumed TTFT p50** | `2,251.8 ms` | **`261.0 ms`** | **`8.63×` faster** (`-88.4%`) |
| **Resumed TTFT mean** | `2,264.6 ms` | **`261.8 ms`** | **`8.65×` faster** (`-88.4%`) |
| **Resumed Full-Turn mean** | `3,155.2 ms` | **`533.2 ms`** | **`5.92×` faster** (`-83.1%`) |
| **Prefix Cache Hit Rate** | `0.00%` | **`98.97%`** | **`+98.97 pp`** *(survives 178.6K tok/wave churn)* |
| **Physical HBM Pin Residency** | `0` tok | **`47,616` tok pinned & protected (`active_pins=2`)** | **100% immune to LRU eviction** |
| **Resumed Wire Payload (6 turns)** | `324.32 KB` | **`2.83 KB`** (`0.47 KB/turn`) | **`114.6×` smaller** (`-99.1%`) |
| **Post-`ctx.drop` Leak Check** | N/A | **`active_pins=0, pinned_tokens=0, protected_tokens=0`** | **Zero leaks** |

**Scenario B — Eager Prefix Warmup (`ctx.fork(warm="eager", pin="l1")`) + 4-Branch Fan-Out** (`~16K` shared repo context):

| Metric (`C=4` concurrent branches) | Stateless OpenAI HTTP | **Native OASP (`ctx.fork warm="eager"+pin`)** | **OASP Advantage** |
| :--- | ---: | ---: | :--- |
| **Branch TTFT p50** | `1,294.5 ms` | **`266.4 ms`** | **`4.86×` faster** (`-79.4%`) |
| **Fan-Out Wall Time (4 branches)** | `1,673.6 ms` | **`607.3 ms`** *(warm `1,156.4 ms` amortized)* | **`2.76×` faster fan-out** |
| **Prefix Cache Hit Rate** | `74.29%` | **`98.23%`** | **`+23.94 pp`** |
| **Total Wire Payload (incl. `ctx.fork`)** | `146.35 KB` | **`38.03 KB`** *(branches: **`1.64 KB`**)* | **`3.85×` smaller** *(branches **`89.2×`**)* |

**Key OASP Adaptations Verified in This Run:**
- **TP8 Lockstep Physical `UnifiedRadixCache` Pinning (`sglang-opt`):** Dispatches `OaspKvPinReqInput` via `TokenizerCommunicator` into every TP Scheduler process (`scheduler.py:handle_oasp_kv_pin`), matching prefixes with `RadixKey(token_ids=array("q", ids), cache_salt=..., is_bigram=tree_core.is_eagle)` and holding real `TreeLock` handles (`cache.lock` / `cache.unlock`) across FULL (`c4`/`c128`) and SWA KV pages. Tokenizes via `openai_serving_tokenize` (`dsv4`) for 100% token parity with `/v1/chat/completions`.
- **Native Rust OASP Gateway (`src/`):** Supports `ctx.hint(state="tool_wait", eta_ms, target_tier="l1")`, `ctx.pin` / `ctx.unpin`, inline `task.submit(cache.pin_ttl_ms)` with automatic parent-pin replacement, `ctx.fork(warm="eager", pin={"tier": "l1"})`, automatic backend unpin on `ctx.drop(cascade=True)`, and `GET /v1/oasp/kv/stats`.

### 2. 4-GPU NUMA-0 End-to-End Paired Validation (`GPU 0..3`, `TP4/EP4`, Non-Submission Dev)

Real 40-layer `DeepSeek-V4.1-Flash-1214` (`--dev-4gpu --attention-dp 1 --static-memory 0.92 --context 32768 --chunk 2048 --decode-bs 32 --running 128 --seed 1214 --phase1-graphs`, `max_tokens=128`, exact `512`-token LCP shared prefix + `256`-token suffix). Full breakdown: [reports/phase1/dev4gpu_sm120_20261221.md](reports/phase1/dev4gpu_sm120_20261221.md).

| Metric | `B0` (`upstream/main` `9b0ad089`) | **`opt` (`0958d8a` + `--sm120-opt-profile`)** | **Delta** | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Loaded GPU VRAM (`MiB/GPU`)** | `93,700` | **`93,122`** | **`-578 MiB/GPU`** | `wo_a` MXFP8 weight savings (`+0.56 GB/GPU` free before KV) |
| **KV Cache `max_total_num_tokens`** | `2,284,032` | `927,232` | `-59.4%` | `0958d8a` vs `9b0ad089` `pool_configurator.py` base lag |
| **Engram Host Huge Pages (`L1 / L14`)** | `0%` (`shmem_enabled='never'`) | **`100%` (`2048 KiB` VMM)** | **Fixed TLB thrash** | `per_numa_vmm` `numa_node=0` (`96681 / 96684 MiB`) |
| **`/internal/kv/pin_stats`** | `HTTP 404` | **`HTTP 200`** (`131,048` max pins) | **Live** | OASP physical KV pin ready |
| **`bs=1` (`256` in / `128` out) Output** | `289.17 tok/s` (`3.01 ms` TPOT) | **`310.29 tok/s` (`2.76 ms` TPOT)** | **`+7.30%` / `-8.31%`** | Decode-bound win |
| **`prefix_prime` (`768` tok, cold) TTFT** | `111.19 ms` | `225.14 ms` | `2.02×` slower | **Open prefill regression** |
| **`bs=8` (`2048` in / `1024` out)** | `622.78 tok/s` (`425.6 ms` TTFT) | `549.14 tok/s` (`586.3 ms` TTFT) | `-11.8%` (`4.17×` prefill) | `1792`-tok prefill: `5,855` vs `24,392 tok/s` |
| **`bs=16` Shared Prefix (`66.7%` hit)** | `907.40 tok/s` (`351.0 ms` TTFT) | `402.07 tok/s` (`2,953.5 ms` TTFT) | `-55.7%` (`8.41×` TTFT) | **Open prefill regression** |

### 2. Historical 8-GPU Phase 1 Baseline (`GPU 0..7`, `TP8/EP8`, Pre-SM120 Profile)

From [reports/phase1/index.html](reports/phase1/index.html) (`p1-b0-seed-7` vs `p1-b1-seed-8`, `--seed 1214`, DSpark block 5, breakable prefill CG + full decode CG):

| Engine | Workload (`len / C`) | HTTP Output (`tok/s`) | HTTP `TTFT p50` | HTTP `TPOT p50` | OASP Output (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`B0` (`upstream/main` `9b0ad089`)** | `512 / C=1` | `239.27` | `84.48 ms` | `3.56 ms` | `234.96` |
| **`B0` (`upstream/main` `9b0ad089`)** | `8192 / C=16` | `231.10` | `4,431.1 ms` | `34.62 ms` | — |
| **`B1` (`sglang-opt` `0958d8a`, plain)** | `512 / C=1` | `235.07` | `84.76 ms` | `3.63 ms` | `232.90` |
| **`B1` (`sglang-opt` `0958d8a`, plain)** | `8192 / C=16` | `225.50` | `4,472.1 ms` | `36.06 ms` | — |

---

## Custom SM120 Kernels, Communication Primitives & Engram VMM (Tier 0 Verified)

All Tier 0 probes were measured on G1 RTX PRO 6000 Blackwell Max-Q (`SM120`) with CUDA Graph capture/replay (`50×`) and reference parity checks. Full logs: [reports/phase1/tier0_sm120_20261221.md](reports/phase1/tier0_sm120_20261221.md).

| # | Module / Kernel | Scope & Optimization | Hardware Parity | Speedup (SM120) | Status |
| :---: | :--- | :--- | :--- | :---: | :---: |
| 1 | `sm120_wo_a_mxfp8.py` | Triton Swap-AB `tl.dot_scaled` MXFP8 `wo_a` + fused `wo_b` 128×4 swizzle (`-1.28 GiB/GPU`) | `cos=0.99930`, 50× CG exact | **`1.54×–1.56×`** (`T<=64`), `1.14×–1.20×` (`T=128..512`) | Opt-In *(audit `T>=768`)* |
| 2 | `logits_processor.py` / `dspark.py` | Shared 1D MXFP8 `lm_head` (`backend="auto"` → `b12x`, zero extra VRAM) | `cos=0.99930`, 50× CG exact | **`1.56×–2.90×`** (DP `129280×4096`) | Opt-In (`--attention-dp > 1`) |
| 3 | `mhc.py` / `deepseek_v4_mhc.py` | BF16×3 packed `mHC` Sinkhorn/projection (`mhc_post_combine_norm_prefill.cuh`) | **`max_abs_err=0.0`**, 50× CG exact | `1.04×–1.06×` (`M<=512`), **`1.69×`** (`M=2048`) | Opt-In |
| 4 | `sm120_routed_mxfp8_gather.py` | Fused MXFP8 pack + unpack/128×4 swizzle + `pad_id=384` (`-48.06%` wire bytes) | **100% bit-exact**, 50× mutated CG | **`2.09×–2.15×`** (`L=16..512`, `~1.85 ms/step`) | Opt-In (`--attention-dp > 1`) |
| 5 | `fp8_kernel.py` + 7 JSON configs | Max-Q → Server Edition `[32, 32]` FP8 GEMM fallback + SM120 `fp4_indexer.py` | `37/37` PyTorch CPU unit tests | Eliminates untuned Max-Q fallback | Opt-In |
| 6 | `sm120_p2_comm.py` (`PinnedShmPairWorkspace`) | 2-GPU cross-NUMA (`GPU 0↔4`) host pinned `/dev/shm` (zero `mbind`, zero cross-UPI P2P) | **`0.0` bit-exact**, 50× CG exact | AG **`1.13×–1.84×`** / RS **`1.12×–1.76×`** | Tier 0 Verified |
| 7 | `sm120_p2_comm.py` (`IntraNumaSparseIpcWorkspace`) | 4-GPU intra-NUMA (`GPU 0..3`) direct PCIe CUDA IPC | **`0.0` bit-exact**, 50× CG exact | **`1.92×–2.72×`** vs 4-rank NCCL | Tier 0 Verified |
| 8 | `engram.py` (`per_numa_vmm`) | CUDA Driver VMM `HOST_NUMA` 2 MiB pages + `AF_UNIX SCM_RIGHTS` POSIX FD | `numa_miss=0`, `mapped=131072 mapmax=4` | **`1.09×–1.14×`** (100% 2 MiB huge pages) | Opt-In |
| 9 | `kv_pin_manager.py` + `src/sglang.rs` | Engine-side physical KV pin manager + `/internal/kv/{pin_stats,pin,unpin}` + Rust auto-probe | `72/72` Py, `7/7` Rust, `12/12` GW | Live `HTTP 200` on G1 | Opt-In |

---

## Known Issues & Open Blockers

1. **Large-T Prefill Regression on `opt (TP4)` (`T=768 / 1792 / 2048`)**: While `bs=1` decode improved **`+7.30%`** (`310.29` vs `289.17 tok/s`), large prefill batches regressed (`T=1792`: `5,854` vs `24,392 tok/s`, `bs=16`: `2,953.5 ms` vs `351.0 ms` TTFT). Needs immediate single-flag ablation on G1 (`plain 0958d8a` vs `wo_a` / `per_numa_vmm` / `mhc` / `fp8_kernel`) plus inspection of `/tmp/dev4gpu_opt_tp4.log` `bs=16` batches.
2. **`sglang-opt` Base Lag (`0958d8a` Dec 3 vs `B0` `9b0ad089` Dec 16)**: The 13-day base gap leaves `sglang-opt` with **`2.46×` smaller KV cache** (`927k` vs `2.28M` tokens despite `+0.56 GB/GPU` more free VRAM) and causes `opt (DP4)` + `SGLANG_SHARED_EXPERT_TP1=1` to fail KV pool allocation on 4 GPUs (`SWA pool cap 1.98 GB > available 1.51 GB`).
3. **G1 7-GPU Window & Transient SSH Outage**: `G1` currently has 7 visible GPUs (`GPU 0..6`), preventing 8-GPU (`TP8/EP8` & `DP8/EP8`) end-to-end runs. Since `2026-12-21 18:23` / `19:38` CST, `ssh-gpu1.gaac.cloud:22220` and `ssh-agent.gaac.cloud:22220` closed connections (`198.18.0.24x`), temporarily deferring retrieval of `/tmp/dev4gpu_{b0,opt}_tp4.json` (4-prompt Greedy parity) and live ablation.
4. **Upstream `B0 (DP4)` Concurrent Crash**: Unmodified `9b0ad089` crashes on `bs=8` DP4 concurrency in `c2.cuh:476` (`expected 256 but got 512`) due to unequal DP rank bucket padding (patched in `opt` via `low_ratio_compress.py:233-239`).
5. **OASP Scope Still Pending Live Multi-Tenant Stress**: Rust gateway auto-probing and `/internal/kv/pin*` pass unit/mock tests (`12/12`) and return `HTTP 200` on live G1, but full C0→G1 12-task sandbox verification and `ctx.pin` KV-eviction pressure A/B remain pending.

---

## Remaining Verification Checklist (Roadmap to 8-GPU Acceptance)

- [ ] **4-GPU Greedy Parity**: Pull `/tmp/dev4gpu_{b0,opt}_tp4.json` from G1 and verify 4/4 Greedy output equivalence.
- [ ] **Prefill Regression Isolation & Fix**: Run 5-minute single-flag ablation (`wo_a`, `per_numa_vmm`, `mhc`, `fp8_kernel`) and large-T (`T=768/1792/2048`) microbench on G1; eliminate the `4.17×–8.41×` TTFT regression.
- [ ] **Rebase / Port `9b0ad089` Base Improvements**: Sync `pool_configurator.py` + `deepseek_v4_backend.py` updates into `sglang-opt` (recover `2.28M` KV pool) and gate `SGLANG_SHARED_EXPERT_TP1=1` to 8-GPU mode so `opt (DP4)` passes on 4 GPUs.
- [ ] **8-GPU Hierarchical Comm Integration**: Wire verified `IntraNumaSparseIpcWorkspace` + `PinnedShmPairWorkspace` into 8-GPU `TP8/DP8` collectives once GPU 7 returns.
- [ ] **8-GPU Tier 1 Parity**: Pass `5/5` locked 1214 prompts on both `TP8/EP8` and `DP8/EP8` (`HCCL`/NCCL determinism & DSpark K=5 parity).
- [x] **8-GPU Native OASP vs. OpenAI HTTP A/B Verification**: Verified on 8× RTX PRO 6000 (`8.63×` resumed TTFT, `5.92×` turn latency, `98.97%` vs `0.00%` hit under 178.6K-tok/wave LRU churn, `114.6×` wire reduction, `4.86×` eager fan-out branch TTFT, `0` leaked pins after `ctx.drop`).
- [ ] **8-GPU Tier 2 Official Acceptance**: Pass 3 alternating `B0/opt` pairs (all positive, median `>= +3%`, P95 `<= 105%`), C0→G1 12-task OASP sandbox suite, and clean container cold-start verification before promoting to default zero-flag path.

---

## Reproducible End-to-End Setup & Verification

### Prerequisites
- **Hardware**: 8× NVIDIA RTX PRO 6000 Blackwell Max-Q (`SM120`, 96 GiB/GPU, dual-NUMA PCIe Gen5, `>= 512 GiB` host RAM; 4-GPU dev mode uses intact NUMA-0 `GPU 0..3`).
- **Software**: Linux, CUDA 13.0, Python 3.12 (`sglang` environment), Rust `1.94.1` (`rust-toolchain.toml`).
- **Weights**: Official `DeepSeek-V4.1-Flash-1214` (`1589ebaad349c28fa53ee02584ff0b48c1728522`, `DEEPSEEK_MODEL_PATH`).
- **Mandatory Dual-Socket Safety Env**: Always keep `NCCL_P2P_LEVEL=NODE`, `NCCL_IB_DISABLE=1`, and `unset NCCL_IB_HCA` (never `NCCL_P2P_LEVEL=SYS` on SM120 dual-socket PCIe).

### 1. Run Local Unit & Gateway Regression Tests (0 GPU)
```bash
# Python unit & Phase 1 tool tests (73/73 on Linux; 70 pass + 3 Linux-only skipped on macOS)
python3 -B -m unittest discover -s tests
python3 -B -m unittest discover -s tests/phase1/tools

# Rust OASP gateway tests (7/7)
cargo test --locked --offline

# OASP mock-backend gateway & KV pin tests (`ctx.hint`, `ctx.pin`, `ctx.fork warm=eager`, `ctx.drop` auto-unpin)
python3 -B tests/sglang_gateway.py
```

### 2. Run Tier 0 SM120 Microbenchmarks (1 / 2 / 4 GPUs)
```bash
# 1-GPU wo_a MXFP8, lm_head MXFP8, mHC BF16x3
python3 -B scripts/sglang_opt/microbench/sm120_tier0_probe.py
# 1-GPU routed-MXFP8 gather + pad_id=384
python3 -B scripts/sglang_opt/microbench/sm120_routed_gather_probe.py
# 2-GPU cross-NUMA PinnedShmPairWorkspace & 4-GPU IntraNumaSparseIpcWorkspace
python3 -B scripts/sglang_opt/microbench/sm120_comm_probe.py
# 4-GPU NUMA-0 Engram per_numa_vmm (2 MiB CUDA VMM)
python3 -B scripts/sglang_opt/microbench/sm120_engram_vmm_probe.py
```

### 3. Run 4-GPU NUMA-0 Paired Dev Validation (`GPU 0..3`)
```bash
python3 -B scripts/sglang_opt/bench_4gpu_pair.py \
  --engine base --attention-dp 1 --static-memory 0.92 --startup-timeout 900 \
  --port 31040 --log /tmp/dev4gpu_b0_tp4.log --out /tmp/dev4gpu_b0_tp4.json

python3 -B scripts/sglang_opt/bench_4gpu_pair.py \
  --engine opt --attention-dp 1 --sm120-opt-profile --static-memory 0.92 --startup-timeout 900 \
  --port 31040 --log /tmp/dev4gpu_opt_tp4.log --out /tmp/dev4gpu_opt_tp4.json
```

### 4. Run 8-GPU Native OASP vs. OpenAI HTTP A/B Benchmark (G1)
```bash
cargo build --release --locked
python3 -u scripts/sglang_opt/bench_oasp_vs_openai_8gpu.py \
  --model-path /models/DeepSeek-V4.1-Flash-1214 \
  --python /opt/sglang/bin/python3 \
  --gateway-bin ./target/release/ominix-ds4f-cuda \
  --context 32768 --chunk 8192 --max-total-tokens 131072 \
  --agents 2 --agent-tokens 22000 --turns 4 \
  --churn-jobs 8 --churn-tokens 20000 \
  --fanout-tokens 16000 --fanout-branches 4 --max-tokens 64 \
  --out-json results/oasp_ab_8gpu_20261221.json
```

### 5. Launch 8-GPU Production Engine & Rust OASP Gateway
```bash
# Terminal 1: Launch SGLang engine (port 31010 for opt, 31000 for base)
export DEEPSEEK_MODEL_PATH=/models/DeepSeek-V4.1-Flash-1214
export SGLANG_PYTHON=/opt/sglang/bin/python3
python3 -B scripts/start_ds4f.py --engine opt --dry-run
python3 -B scripts/start_ds4f.py --engine opt --oasp-kv-pin [--sm120-opt-profile]

# Terminal 2: Launch Rust OASP Gateway (WS :18193 + UDS .cache/oasp.sock)
cargo run --locked -- --sglang-url http://127.0.0.1:31010 \
  --auth-config configs/auth-dev.json --uds .cache/oasp.sock
```

---

## Repository Layout

| Path | Role |
| :--- | :--- |
| `src/` (`main.rs`, `runtime.rs`, `runtime/remote.rs`, `sglang.rs`) | Native Rust OASP `1.0-draft` gateway, auth, context tree, reconnect/cancel, physical KV pin client |
| `sglang-opt/` | Customized SGLang SM120 inference engine (`sm120_wo_a_mxfp8`, `sm120_p2_comm`, `kv_pin_manager`, `engram` VMM, `mhc` BF16×3, `routed_mxfp8_gather`) |
| `scripts/` (`start_ds4f.py`, `sglang_opt/bench_oasp_vs_openai_8gpu.py`, `bench_4gpu_pair.py`, `microbench/`) | Unified `B0`/`opt` launcher, 8-GPU OASP A/B runner, 4-GPU paired harness, and Tier 0 SM120 probes |
| `ops/phase1/` (`atomic_run.sh`, `ARENA.md`, `serve.py`) | Foreground atomic runner (hard timeout + GPU teardown trap) and arena ops scripts |
| `configs/models/1214.json` | Locked `DeepSeek-V4.1-Flash-1214` revision and checksum manifest |
| `docs/` (`ARCHITECTURE.md`, `adr/`, `benchmarks/`) | Architecture guide, ADRs, consolidated status/benchmark report, and historical docs |
| `reports/phase1/` | 8-GPU OASP A/B, Tier 0, 4-GPU paired, and historical 8-GPU Phase 1 reports |
| `tests/` | Python (`73`), gateway (`sglang_gateway.py`), and Rust SDK interop regression suites |

---

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
