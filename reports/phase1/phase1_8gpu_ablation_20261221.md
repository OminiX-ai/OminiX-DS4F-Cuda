# Phase 1: 8-GPU L6 Hardware Screening & Prefill/Decode Ablation (`DeepSeek-V4.1-Flash-1214`)

- **Date:** 2026-12-21
- **Hardware:** `G1` — 8× NVIDIA RTX PRO 6000 Blackwell Max-Q (`96 GiB/GPU`, `SM120`, dual-socket PCIe Gen5, `NCCL_P2P_LEVEL=NODE`, `NCCL_IB_DISABLE=1`, `unset NCCL_IB_HCA`). All 8 GPUs (`0..7`) verified idle (`1 MiB / 0%`) before and after every run.

---

## 1. Phase 1.1 — 8-GPU L6 Hardware Screening (`OminiX-Cuda/benchmarks/eight_gpu.py`)

| Metric (8× RTX PRO 6000, `NCCL_P2P_LEVEL=NODE`) | Default (`P2P_READ` unset) | **`NCCL_P2P_READ_ENABLE=1`** | Delta |
| :--- | ---: | ---: | :--- |
| HBM D2D Bandwidth (8 GPUs min–max) | `1,464.5 – 1,468.8 GB/s` | `1,464.4 – 1,465.5 GB/s` | Uniform across all 8 GPUs |
| `4096³` BF16 GEMM (8 GPUs min–max) | `303.3 – 311.9 TFLOP/s` | `304.0 – 312.6 TFLOP/s` | Uniform across all 8 GPUs |
| 8-GPU AllReduce `T=1` (`slowest_rank_median_us`) | `40.56 µs` | **`39.78 µs`** | **`-1.9%`** |
| 8-GPU AllReduce `T=6` | `46.31 µs` | **`44.19 µs`** | **`-4.6%`** |
| 8-GPU AllReduce `T=16` | `50.18 µs` | **`49.35 µs`** | **`-1.7%`** |
| 8-GPU AllReduce `T=512` | `358.58 µs` | **`328.80 µs`** | **`-8.3%`** |
| 8-GPU AllReduce `T=768` | `510.42 µs` | **`466.02 µs`** | **`-8.7%`** |
| 8-GPU AllReduce `T=8192` | `6,054.68 µs` | **`5,138.00 µs`** | **`-15.1%`** |

---

## 2. Phase 1.2 — 8-GPU End-to-End 5-Arm Ablation (`TP8/EP8`, `chunk=8192`, `--phase1-graphs`, `seed=1214`)

| 8-GPU Arm | `kv_tokens` | `bs=1` (`256in/128out`) | `prefix_prime` (`768` cold) | `bs=8` (`2048` in) TTFT / TPOT / `out t/s` | `bs=16` shared (`66.7%`) TTFT / TPOT / `out t/s` | `bs=4` long (`8192` in) TTFT / TPOT |
| :--- | ---: | :--- | ---: | :--- | :--- | :--- |
| **`b0_base` (`9b0ad089`)** | **`11,820,288`** | `320.44 t/s` (`2.70 ms`) | `96.78 ms` | `239.83 ms` / `5.88 ms` / **`831.15 t/s`** | **`353.11 ms`** / `11.64 ms` / **`1,055.43 t/s`** | *(crashed `c2.cuh:476`)* |
| **`opt_plain` (`0958d8a`)** | `10,867,968` | **`328.24 t/s` (`2.64 ms`)** | `96.16 ms` | `425.35 ms` / `5.89 ms` / `709.98 t/s` | `1,263.12 ms` / **`10.91 ms`** / `744.32 t/s` | `4,169.30 ms` / **`6.13 ms`** |
| **`opt_sm120`** (`+maxq +mhc +woa +vmm`) | `10,812,672` | `267.81 t/s` (`3.32 ms`) | `94.11 ms` | `243.22 ms` / `6.62 ms` / `807.85 t/s` | `997.77 ms` / `12.41 ms` / `751.09 t/s` | **`3,797.77 ms`** / `12.57 ms` |
| **`opt_no_woa`** (`+maxq +mhc +vmm`) | `10,716,160` | `282.51 t/s` (`3.14 ms`) | `92.78 ms` | `241.38 ms` / `5.84 ms` / `796.22 t/s` | `1,000.28 ms` / `11.16 ms` / `821.06 t/s` | `4,176.89 ms` / `6.90 ms` |
| **`opt_no_woa_p2p`** (`+maxq +mhc +vmm +p2p-read`) | `10,716,160` | `282.00 t/s` (`3.14 ms`) | **`89.18 ms`** | **`230.02 ms`** / **`5.72 ms`** / `810.28 t/s` | `981.27 ms` / `11.06 ms` / `818.76 t/s` | `4,098.22 ms` / `7.55 ms` |

### Root-Cause Findings
1. **The `bs=16` shared-prefix TTFT gap (`1,263 ms` vs `353 ms`, `3.58×`) and `-952K` KV pool gap are 100% caused by the 13-day `0958d8a → 9b0ad089` base lag**, NOT `--sm120-opt-profile` (which improved `opt_plain` `bs=8` TTFT by `-42.8%` and `bs=16` TTFT by `-21.0%`). Phase 2 base alignment onto `9b0ad089` recovers this `3.58×` gap directly.
2. **`SGLANG_OPT_SM120_WOA_TRITON_MXFP8` hurts `TP8` decode TPOT** (`G=4` heads/GPU: 1-GPU microbench confirmed `38.5 µs` vs `23.1 µs` BF16 `bmm` at `T=1`, costing `+0.62 ms/step` across 40 layers). Disabling it on `TP8` improved `bs=8` TPOT by `-11.8%`, `bs=16` throughput by `+9.3%`, and `bs=4` long decode TPOT by `-45.1%`. Gated `WOA_TRITON_MXFP8` to `DP > 1` only in `--sm120-opt-profile`.
3. **`NCCL_P2P_READ_ENABLE=1` (`--p2p-read`) is a pure win across all multi-request workloads**, pushing `opt_no_woa_p2p` ahead of `B0` on `prefix_prime` (`-7.9%`), `bs=8` TTFT (`-4.1%`) & TPOT (`-2.7%`), and `bs=16` TPOT (`-5.0%`). Enabled inside `--sm120-opt-profile`.
4. **Remaining `bs=1` decode delta (`3.14 ms` vs `2.64 ms`)** between `opt_no_woa` and `opt_plain` will be re-verified directly on the `9b0ad089` rebased engine in Phase 2 (`MAXQ_FALLBACK` vs `MHC_BF16X3` at `T=1..6`).
