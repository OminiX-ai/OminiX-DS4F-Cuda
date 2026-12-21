# ADR-0001: SM120 Dual-Socket PCIe Hardware Safety & P0 Correctness Fixes

- **Status**: Accepted & Active
- **Date**: 2026-12-21
- **Scope**: `scripts/start_ds4f.py`, `scripts/sglang_opt/common.py`, `scripts/sglang_opt/microbench/allreduce_bench.py`, `sglang-opt/python/sglang/srt/models/deepseek_v2.py`, `sglang-opt/python/sglang/kernels/ops/attention/dsv4/low_ratio_compress.py`

---

## 1. Context & Problem Statements

1. **Dual-Socket PCIe Hard-Reboot on SM120**: On dual-socket RTX PRO 6000 Blackwell Max-Q servers (NUMA 0: `GPU 0..3`, NUMA 1: `GPU 4..7`, PCIe Gen5, no NVLink), enabling `NCCL_P2P_LEVEL=SYS` causes cross-socket PCIe P2P traffic during `bs=128` CUDA Graph capture that hard-reboots the physical host.
2. **DP8 Shared-Expert CUDA Graph Double Execution (B-repo Bug #1)**: Under Attention DP with CUDA Graphs, shared-expert execution in `deepseek_v2.py` could trigger redundant/double execution across graph replay paths, contributing to DP8 numerical divergence.
3. **Upstream `9b0ad089` `c2.cuh:476` Prefill CUDA Graph Padding Crash**: When live token count `num_tokens` is smaller than the replayed prefill CUDA Graph bucket (such as SGLang's 6-token warmup, DP idle ranks' 1-token dummy batch, or concurrent DP ranks padded to `max_dp_tokens`), `c2_prefill_norm_rope_store()` passed full bucket-sized `positions`, `req`, and `raw_out_loc` tensors to `module.prefill_fusion(...)`, crashing with `InternalError: Tensor match failed ... expected <live> but got <bucket>`.

---

## 2. Decisions

1. **Enforce Safe NCCL Defaults Everywhere**:
   - Set `NCCL_P2P_LEVEL=NODE`, `NCCL_IB_DISABLE=1`, and `unset NCCL_IB_HCA` in `common.py`, `start_ds4f.py`, and `allreduce_bench.py`.
   - Reject `--p2p-level SYS` in `start_ds4f.py` unless `--allow-unsafe-sys-p2p` is explicitly passed.
2. **Port DP Shared-Expert CUDA Graph Fix**:
   - Applied B-repo `578080b6` fix in `sglang-opt/python/sglang/srt/models/deepseek_v2.py` with CPU regression coverage in `tests/test_sm120_card_agnostic.py`.
3. **Fix `c2.cuh:476` Root Cause in `opt` + Exact-Bucket Workaround for Unmodified `B0`**:
   - In `sglang-opt/python/sglang/kernels/ops/attention/dsv4/low_ratio_compress.py:233-239`, slice `positions`, `req`, and `raw_out_loc` to `[:num_tokens]` whenever their leading dimension exceeds `num_tokens`.
   - In `scripts/start_ds4f.py:18`, include `1` in `phase1_shapes()` so unmodified `B0` handles DP idle ranks' 1-token dummy batches cleanly.

---

## 3. Verification & Observed Evidence

- Unit tests: `72/72` passing on Mac (3 Linux-only skipped) and `72/72` passing on C0 (including `test_launch_ds4f.py` validating `--p2p-level SYS` rejection and `test_sm120_card_agnostic.py` validating `c2_prefill_norm_rope_store` slicing).
- Live 4-GPU evidence on G1 (`2026-12-21`):
  - Zero host reboots across all Tier 0 probes and 4-GPU full-model runs under `NCCL_P2P_LEVEL=NODE`.
  - Unmodified `B0 (DP4)` reproduced the exact upstream `c2.cuh:476` crash (`expected 256 but got 512`) during `bs=8` concurrent arrival jitter, confirming why the `low_ratio_compress.py` slice fix is required for production DP serving.
