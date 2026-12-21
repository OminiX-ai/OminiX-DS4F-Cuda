# DS4F-1214 CUDA Adaptation Status & Benchmark Reference Report

> **Last updated**: 2026-12-21 (CST) · **Model**: `DeepSeek-V4.1-Flash-1214` (`1589ebaad349c28fa53ee02584ff0b48c1728522`) · **Target Hardware**: 8× NVIDIA RTX PRO 6000 Blackwell Max-Q (`SM120`, 96 GiB/GPU, dual-socket PCIe Gen5, 1.0 TiB host RAM).
>
> **Honesty notice**: Because `G1` currently exposes only 7 GPUs (`GPU 0..6`, NUMA-0 `0..3` intact, NUMA-1 `4..6` missing GPU 7), the 2026-12-21 end-to-end paired results below are **non-submission 4-GPU dev validations (`--dev-4gpu`)**. Official 8-GPU (`TP8/EP8`) Tier 2 acceptance remains pending until GPU 7 returns.

Raw per-run reports:
- Tier 0 1/2/4-GPU & OASP report: [`reports/phase1/tier0_sm120_20261221.md`](../../reports/phase1/tier0_sm120_20261221.md)
- 4-GPU NUMA-0 paired report: [`reports/phase1/dev4gpu_sm120_20261221.md`](../../reports/phase1/dev4gpu_sm120_20261221.md)
- Phase 1 historical 8-GPU interactive report: [`reports/phase1/index.html`](../../reports/phase1/index.html)

---

## 0. 8-GPU Native OASP vs. Stateless OpenAI HTTP A/B Verification (`2026-12-21`)

All 8 GPUs (`GPU 0..7`) on `G1` verified end-to-end with `sglang-opt --oasp-kv-pin` + compiled Rust OASP gateway (`target/release/ominix-ds4f-cuda`). See full report [reports/phase1/oasp_ab_8gpu_20261221.md](../../reports/phase1/oasp_ab_8gpu_20261221.md) and raw JSON [oasp_kv_pressure_8gpu_20261221.json](oasp_kv_pressure_8gpu_20261221.json).

- **Scenario A (KV-Eviction Pressure, 2 agents × ~23.8K tok × 4 turns, 8×22.3K = ~178.6K tok/wave churn > 131K KV pool):**
  - Resumed TTFT p50: `2,251.8 ms` → **`261.0 ms`** (**`8.63×` faster**); Resumed Turn mean: `3,155.2 ms` → **`533.2 ms`** (**`5.92×` faster**).
  - Prefix Cache Hit: `0.00%` → **`98.97%`**; Physical HBM pin held `47,616` tokens (`protected_tokens=47,616`, `active_pins=2`) across all 3 churn waves; Wire payload: `324.32 KB` → **`2.83 KB`** (**`114.6×`** smaller); Post-`ctx.drop`: **`active_pins=0, pinned_tokens=0, protected_tokens=0`** (zero leaks).
- **Scenario B (Eager Prefix Warmup `ctx.fork(warm="eager", pin="l1")` + 4-Branch Fan-Out, ~16K shared context):**
  - Branch TTFT p50: `1,294.5 ms` → **`266.4 ms`** (**`4.86×` faster**); Cache Hit: `74.29%` → **`98.23%`**; Wire: `146.35 KB` → **`38.03 KB`** (**`3.85×`**, branches only `1.64 KB` = **`89.2×`**).

---

## 1. Adaptation & Optimization Progress Matrix

| Layer | Workstream | Implementation Status | Hardware Verification | Current State |
| :--- | :--- | :---: | :--- | :--- |
| **P0** | Dual-socket PCIe safety (`NCCL_P2P_LEVEL=NODE`, block `SYS`) | Done | G1 1/2/4-GPU zero reboots | **Default Active** |
| **P0** | DP8 shared-expert CG double-exec fix (`deepseek_v2.py`) | Done | CPU regression tests pass | **Active (`opt`)** · 8-GPU parity pending |
| **P0** | `c2.cuh:476` prefill CG slice fix (`low_ratio_compress.py`) | Done | Confirmed `B0 DP4` crash vs `opt` fix | **Active (`opt`)** |
| **L6** | `wo_a` Triton Swap-AB MXFP8 + fused `wo_b` 128×4 swizzle | Done | G1 1-GPU: **`1.54×–1.56×`** (`T<=64`), `-1.28 GiB/GPU`; 4-GPU `-578 MiB/GPU` | **Opt-In** (`--sm120-opt-profile`) · large-T ablation needed |
| **L6** | Shared 1D MXFP8 `lm_head` (`b12x`, DP-only) | Done | G1 1-GPU DP vocab: **`1.56×–2.90×`** (`M=8..128`) | **Opt-In** (`--attention-dp > 1`) |
| **L6** | BF16×3 packed `mHC` (`mhc.py`, `deepseek_v4_mhc.py`) | Done | G1 1-GPU: **`1.04×–1.69×`**, `max_abs_err=0.0`, 50× CG exact | **Opt-In** (`--sm120-opt-profile`) |
| **L6** | Routed-MXFP8 fused pack/unpack+swizzle + `pad_id=384` | Done | G1 1-GPU: **`-48.06%`** wire, **`2.09×–2.15×`** (`~1.85 ms/step`) | **Opt-In** (`--attention-dp > 1`) |
| **L6** | Max-Q → Server Edition FP8 GEMM fallback (7 configs) + SM120 FP4 Indexer | Done | G1 `37/37` PyTorch CPU unit tests green | **Opt-In** (`--sm120-opt-profile`) |
| **L6** | 2-GPU cross-NUMA `PinnedShmPairWorkspace` (`GPU 0↔4`) | Done | G1 2-GPU: AG **`1.13×–1.84×`**, RS **`1.12×–1.76×`**, `0.0` err | **Tier 0 Verified** · 8-GPU wiring pending |
| **L6** | 4-GPU intra-NUMA `IntraNumaSparseIpcWorkspace` (`GPU 0..3`) | Done | G1 4-GPU: **`1.92×–2.72×`** vs NCCL, `0.0` err | **Tier 0 Verified** · 8-GPU wiring pending |
| **L5** | Engram `per_numa_vmm` (2 MiB CUDA VMM + POSIX FD) | Done | G1 4-GPU: `0% → 100%` 2 MiB huge pages, `numa_miss=0`, **`1.09×–1.14×`** | **Opt-In** (`--sm120-opt-profile`) |
| **L5** | `sglang-opt` base upgrade (`0958d8a` Dec 3 → `9b0ad089` Dec 16) | **Pending** | Gap identified: `2.46×` KV pool & prefill deficit | **High-Priority Next** |
| **L4–L3** | OASP Physical KV Pinning (`KvPinManager` + `/internal/kv/pin*` + Rust probe) | Done | `72/72` Py, `7/7` Rust, `12/12` gateway; G1 live **`HTTP 200`** (`131,048` max pins) | **Opt-In** · 8-GPU C0→G1 12-task pending |

---

## 2. Historical 8-GPU Phase 1 Baseline (`TP8/EP8`, `G1` `GPU 0..7`)

From `reports/phase1/g1/{p1-b0-seed-7,p1-b1-seed-8}/result.json` (seed `1214`, DSpark block 5, breakable prefill CG + full decode CG, Radix cache, FP4 indexer, `engram=per_node`):

| Engine & Commit | Workload (`length / concurrency`) | HTTP `tok/s` | HTTP `ttft_p50` | HTTP `tpot_p50` | OASP `tok/s` | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`B0` (`upstream/main` `9b0ad089`)** | `512 / C=1` | `239.27` | `84.48 ms` | `3.56 ms` | `234.96` | Clean upstream reference |
| **`B0` (`upstream/main` `9b0ad089`)** | `8192 / C=16` | `231.10` | `4,431.1 ms` | `34.62 ms` | — | Prefill AllReduce 62.2% hotspot |
| **`B1` (`sglang-opt` `0958d8a`, plain)** | `512 / C=1` | `235.07` | `84.76 ms` | `3.63 ms` | `232.90` | Within 1.8% of `B0` before SM120 opt-in |
| **`B1` (`sglang-opt` `0958d8a`, plain)** | `8192 / C=16` | `225.50` | `4,472.1 ms` | `36.06 ms` | — | Baseline before Dec 21 SM120 work |

---

## 3. 4-GPU NUMA-0 Paired Validation (`GPU 0..3`, `TP4/EP4`, Non-Submission)

Hardware: `G1` `GPU 0..3` (NUMA-0 intact), `--static-memory 0.92 --context 32768 --chunk 2048 --decode-bs 32 --running 128 --seed 1214 --phase1-graphs`, `max_tokens=128`, exact `512`-token LCP shared prefix + `256`-token live suffix = `768` total.

| Metric | `B0` (`9b0ad089`) | `opt` (`0958d8a` + `--sm120-opt-profile`) | Delta | Verdict |
| :--- | ---: | ---: | ---: | :--- |
| Loaded GPU VRAM (`MiB/GPU`) | `93,700` | **`93,122`** | **`-578 MiB/GPU`** | Win (`wo_a` MXFP8) |
| Free VRAM before KV pool (`GB`) | `3.51` | **`4.07`** | **`+0.56 GB/GPU`** | Win |
| KV pool `max_total_num_tokens` | `2,284,032` | `927,232` | **`-59.4%`** | **Gap** (`0958d8a` vs `9b0ad089` `pool_configurator.py`) |
| Engram Host Table (`L1 / L14`) | `per_node`, **`0%` huge pages** (`shmem_enabled='never'`) | **`per_numa_vmm`, `2048 KiB` huge pages** | **`0% → 100%` 2 MiB** | Win |
| `/internal/kv/pin_stats` | `HTTP 404` | **`HTTP 200`** (`max_pinned_tokens=131048`) | Live endpoint | Win |
| **`bs=1` (`256` in / `128` out)** `output_tok_s` | `289.17 tok/s` | **`310.29 tok/s`** | **`+7.30%`** | **Win** |
| **`bs=1`** `tpot_p50_ms` / `ttft_p50_ms` | `3.01 ms` / `59.97 ms` | **`2.76 ms`** / `61.46 ms` | **`-8.31%` TPOT** | **Win** |
| `prefix_prime` (`768` tok, cold) `ttft_ms` | `111.19 ms` | `225.14 ms` | **`2.02×` slower** | **Regression (open)** |
| **`bs=8` (`2048` in / `1024` out)** `output_tok_s` | `622.78 tok/s` | `549.14 tok/s` | `-11.8%` | **Regression (open)** |
| **`bs=8`** `1792`-tok prefill rate / `ttft_p50` | `24,391.9 tok/s` / `425.55 ms` | `5,854.5 tok/s` / `586.27 ms` | **`4.17×` slower** | **Regression (open)** |
| **`bs=16` shared prefix (`66.7%` hit)** `output_tok_s` | `907.40 tok/s` | `402.07 tok/s` | **`-55.7%`** | **Regression (open)** |
| **`bs=16`** `ttft_p50` / `ttft_p95` | `351.00 ms` / `434.11 ms` | `2,953.54 ms` / `3,120.50 ms` | **`8.41×` slower TTFT** | **Regression (open)** |
| Post-shutdown GPU VRAM (`MiB`) | `[2, 2, 2, 2]` | `[2, 2, 2, 2]` | Clean release | Pass |

---

## 4. Known Issues & Open Blockers

1. **Large-T Prefill Regression (`T=768 / 1792 / 2048`) in `opt (TP4)`**: `bs=1` decode is `+7.30%` faster, but large-batch prefill regresses `2.02×–8.41×` TTFT (`5,854` vs `24,392 tok/s` at `T=1792`, `2,953 ms` vs `351 ms` at `bs=16`). Requires immediate single-flag ablation on G1 (`plain 0958d8a` vs `wo_a`, `per_numa_vmm`, `mhc`, `fp8_kernel`) and inspection of `/tmp/dev4gpu_opt_tp4.log` `bs=16` batches.
2. **`sglang-opt` Base Commit Deficit (`0958d8a` Dec 3 vs `9b0ad089` Dec 16)**: 13 days behind `B0`, losing `2.46×` KV cache capacity (`927k` vs `2.28M` tokens) and contributing to `opt (DP4)` SWA pool cap OOM (`1.98 GB > 1.51 GB`) when `SGLANG_SHARED_EXPERT_TP1=1` replicates shared-expert weights on 4 GPUs.
3. **Hardware & SSH Availability**: `G1` only exposed 7 GPUs (`GPU 0..6`) throughout Dec 21, and at `18:23` / `19:38` CST both `ssh-gpu1.gaac.cloud:22220` and `ssh-agent.gaac.cloud:22220` closed connections (`198.18.0.24x`), temporarily deferring retrieval of `/tmp/dev4gpu_{b0,opt}_tp4.json` (4-prompt Greedy parity) and live ablation.
4. **Upstream `B0 (DP4)` Concurrent Crash**: Confirmed `B0 (DP4)` crashes at `bs=8` in `c2.cuh:476` (`expected 256 but got 512`) due to uneven DP rank batch sizes padding to max bucket (already patched in `opt`).

---

## 5. Verification Checklist (Remaining Gates to 8-GPU Acceptance)

- [x] Local & C0 Python unit suites (`72/72` passing; 3 Linux-only skipped on macOS)
- [x] G1 PyTorch CPU unit tests (`37/37` passing), Rust `cargo test --offline` (`7/7`), OASP gateway tests (`12/12`)
- [x] Tier 0 SM120 1/2/4-GPU kernel, comm & Engram VMM hardware verification (`reports/phase1/tier0_sm120_20261221.md`)
- [x] 4-GPU NUMA-0 end-to-end paired baseline vs `opt` smoke (`reports/phase1/dev4gpu_sm120_20261221.md`)
- [ ] Fetch `/tmp/dev4gpu_{b0,opt}_tp4.json` & confirm 4/4 Greedy output parity on 4-GPU TP4
- [ ] Run 5-minute single-flag ablation on G1 to isolate & eliminate `T=768/1792/2048` prefill regression
- [ ] Rebase/port `9b0ad089` `pool_configurator.py` + `deepseek_v4_backend.py` updates into `sglang-opt` (recover `2.28M` KV pool & unlock 4-GPU DP4 with `SGLANG_SHARED_EXPERT_TP1` gated to 8-GPU)
- [ ] Wire 8-GPU hierarchical dual-NUMA comm (`IntraNumaSparseIpcWorkspace` + `PinnedShmPairWorkspace`) once GPU 7 returns
- [ ] Execute 8-GPU Tier 1 parity (`5/5` locked 1214 prompts, both `TP8` and `DP8`)
- [x] Execute 8-GPU Native OASP vs. OpenAI HTTP KV-pressure (`ctx.pin` / `ctx.hint` / `ctx.fork warm="eager"` / `ctx.drop`) A/B verification (`8.63×` TTFT, `98.97%` vs `0.0%` hit, `114.6×` wire reduction, `0` leaks)
- [ ] Execute 8-GPU Tier 2 official acceptance: 3 alternating `B0/opt` pairs (`median >= +3%`, `P95 <= 105%`), C0→G1 12-task OASP sandbox suite, and clean cold-start `start.sh` verification
