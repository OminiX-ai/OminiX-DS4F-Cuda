# ADR-0002: Card-Agnostic SM120 Kernels, Engram CUDA VMM & OASP Physical KV Pinning

- **Status**: Tier 0 Verified (1/2/4-GPU & OASP); 4-GPU Dev Validated (`bs=1` +7.30%, large-T prefill regression open); Opt-In via `--sm120-opt-profile`
- **Date**: 2026-12-21
- **Scope**: `sglang-opt/python/sglang/kernels/`, `sglang-opt/python/sglang/srt/`, `src/{sglang.rs,runtime.rs,runtime/remote.rs}`, `scripts/start_ds4f.py`

---

## 1. Context

During the Dec 21 G1 maintenance window, only 7 GPUs (`GPU 0..6`, NUMA 0 `0..3` intact, NUMA 1 `4..6`) were visible. Rather than stalling until GPU 7 returns, we prioritized optimizations that are card-count-agnostic (1-GPU kernels, 2-GPU cross-NUMA comm, 4-GPU intra-NUMA comm & Engram VMM, and 0-GPU OASP physical KV pinning) and wired them cleanly behind `--sm120-opt-profile` so they migrate to 8 GPUs with zero code rewrite.

---

## 2. Architecture & Modules Added

| Layer | Module | Key Mechanism | G1 Tier 0 Measured Result |
| :--- | :--- | :--- | :--- |
| L6 GEMM | `sm120_wo_a_mxfp8.py` | Triton Swap-AB `tl.dot_scaled` MXFP8 + fused `wo_b` 128×4 swizzle | **`1.54×–1.56×`** (`T=8..64`), `1.14×–1.20×` (`T=128..512`), `cos=0.99930`, `-1.28 GiB/GPU`, 50× CG bit-exact |
| L6 LM Head | `logits_processor.py`, `dspark.py` | Shared 1D MXFP8 `lm_head` (`backend="auto"` → `b12x`) | DP full vocab (`129280×4096`): **`1.56×–2.90×`** (`M=8..128`); TP8 sharded vocab stays BF16 for `M<=128` (gated on `--attention-dp > 1`) |
| L6 mHC | `mhc.py`, `deepseek_v4_mhc.py` | BF16×3 packed Sinkhorn/projection (`SGLANG_OPT_SM120_MHC_BF16X3=1`) | `1.04×–1.06×` (`M=1..512`), **`1.69×`** (`M=2048`), `max_abs_err=0.0`, 50× CG bit-exact |
| L6 MoE | `sm120_routed_mxfp8_gather.py`, `moe_transport.py` | Fused MXFP8 pack + unpack/128×4 swizzle + `pad_id=384` | **`-48.06%`** wire bytes, **`2.09×–2.15×`** (`L=16..512`, `~1.85 ms/step`), bit-exact, 50× CG mutated-input bit-exact |
| L6 Config | `fp8_kernel.py` + 7 JSONs, `fp4_indexer.py` | Max-Q → Server Edition `[32, 32]` FP8 GEMM fallback; SM120 `is_sm(12)` | 37/37 PyTorch CPU unit tests green on G1 |
| L6 Comm (2-GPU) | `sm120_p2_comm.py` (`PinnedShmPairWorkspace`) | Cross-NUMA (`GPU 0↔4`) host pinned `/dev/shm` (zero `mbind`, zero cross-UPI P2P) | AG **`1.13×–1.84×`**, RS **`1.12×–1.76×`**, `0.0` error, 50× CG bit-exact |
| L6 Comm (4-GPU) | `sm120_p2_comm.py` (`IntraNumaSparseIpcWorkspace`) | Intra-NUMA (`GPU 0..3`) direct CUDA IPC | **`1.92×–2.72×`** vs 4-rank NCCL, `0.0` error, 50× CG bit-exact |
| L5 Engram | `engram.py`, `engram_config.py` (`per_numa_vmm`) | CUDA Driver VMM `HOST_NUMA` 2 MiB pages + `AF_UNIX SCM_RIGHTS` POSIX FD | `mapped=131072 mapmax=4 N0=131072` (`numa_miss=0`, 1× RAM), **`1.09×–1.14×`** vs cross-NUMA `per_node`; bypasses `shmem_enabled='never'` |
| L4–L3 OASP | `kv_pin_manager.py`, `http_server.py`, `src/sglang.rs`, `src/runtime/remote.rs` | `/internal/kv/{pin_stats,pin,unpin}` + Rust gateway auto-probing | `72/72` Python, `7/7` Rust, `12/12` gateway tests; G1 live `HTTP 200` (`max_pinned_tokens=131048`) |

---

## 3. Open Issues Discovered in 4-GPU End-to-End Integration

Live 4-GPU (`TP4/EP4`) paired testing against `B0` (`9b0ad089`) surfaced two critical issues before 8-GPU promotion:
1. **Large-T Prefill Regression (`T=768/1792/2048`)**: While `bs=1` decode improved by **`+7.30%`** (`310.29` vs `289.17 tok/s`, TPOT `-8.31%`), `opt (TP4)` regressed `2.02×` at `T=768`, `4.17×` at `T=1792`, and `8.41×` TTFT at `bs=16`. Next step once G1 SSH recovers: run 5-minute single-flag ablation (`plain 0958d8a` vs `wo_a` / `per_numa_vmm` / `mhc`) + large-T microbench (`T=768, 1792, 2048`) to isolate and eliminate the bottleneck.
2. **Base Commit Lag (`0958d8a` Dec 3 vs `9b0ad089` Dec 16)**: `sglang-opt`'s older `pool_configurator.py` yields `927,232` KV tokens vs `B0`'s `2,284,032` (`-59.4%`) despite `+0.56 GB/GPU` more free VRAM, causing `opt (DP4)` + `SGLANG_SHARED_EXPERT_TP1=1` to exceed the 4-GPU SWA pool budget (`1.98 GB > 1.51 GB`). Rebase/port `9b0ad089`'s KV pool & prefill updates into `sglang-opt` and gate `SGLANG_SHARED_EXPERT_TP1=1` to 8-GPU mode.
