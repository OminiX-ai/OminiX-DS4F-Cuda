# DeepSeek-V4.1-Flash-1214 CUDA Architecture (`OminiX-ds4f-Cuda`)

This document describes the system architecture, parallelism topology, SM120 (Blackwell Max-Q) kernel & communication stack, CPU Engram VMM memory design, and Rust OASP gateway of **`OminiX-ds4f-Cuda`** — the NVIDIA CUDA counterpart to [OminiX-ds4f-ascend](https://github.com/OminiX-ai/OminiX-ds4f-ascend) (8× Ascend 910B1) and [OminiX-ds4f-cluster](https://github.com/OminiX-ai/OminiX-ds4f-cluster) (Apple Silicon MLX/Metal).

See also:
- [Benchmark & Adaptation Status Report](benchmarks/FINAL_OPTIMIZATION_REPORT.md)
- [ADR-0001: SM120 Hardware Safety & P0 Correctness Fixes](adr/ADR-0001-sm120-hardware-safety-and-p0-fixes.md)
- [ADR-0002: Card-Agnostic SM120 Kernels, Engram VMM & OASP Physical KV Pinning](adr/ADR-0002-card-agnostic-sm120-kernels-engram-vmm-and-oasp-kv-pin.md)
- [SPEC.md](../README.md) (execution contract and Tier 0 / Tier 1 / Tier 2 promotion gates)

---

## 1. High-Level System Architecture

```mermaid
flowchart TB
    subgraph Clients["Clients & Coding Agents (C0)"]
        Agent["OASP WS / UDS Clients & OpenAI HTTP Clients"]
    end

    subgraph Gateway["OminiX OASP Gateway (Native Rust, src/)"]
        WS["OASP 1.0-draft WS (:18193) / UDS (.cache/oasp.sock) & /v1/responses"]
        Ctx["Context Tree, Auth, Idempotency, Reconnect Attach & Cancel"]
        PinClient["OASP Physical KV Pin Auto-Probe (/internal/kv/pin_stats|pin|unpin)"]
    end

    subgraph Engine["SGLang SM120 Engine (sglang-opt/, :31010)"]
        HTTP["FastAPI / ORJSON Server + KvPinManager (kv_pin_manager.py)"]
        Sched["Continuous Batching Scheduler + Unified Radix Cache (FP8 KV + SWA)"]
        Engram["188.83 GiB CPU Engram Host Table (per_numa_vmm 2 MiB CUDA VMM + POSIX FD)"]
        Workers["TP/EP GPU Workers (8x Target Prod / 4x NUMA-0 Dev)"]
    end

    subgraph GPUs["8x NVIDIA RTX PRO 6000 Blackwell Max-Q (SM120, 96 GiB/GPU, Dual-NUMA PCIe Gen5)"]
        NUMA0["NUMA 0: GPU 0..3 (Intra-NUMA PCIe P2P / Sparse IPC)"]
        NUMA1["NUMA 1: GPU 4..7 (Intra-NUMA PCIe P2P / Sparse IPC)"]
        XNUMA["Cross-NUMA Host Pinned SHM / NCCL_P2P_LEVEL=NODE (Zero SYS P2P)"]
    end

    Agent --> WS
    WS --> Ctx
    Ctx --> PinClient
    PinClient --> HTTP
    HTTP --> Sched
    Sched --> Engram
    Sched --> Workers
    Workers --> NUMA0
    Workers --> NUMA1
    NUMA0 <--> XNUMA
    XNUMA <--> NUMA1
```

### Design Principles
- **Two-Host Arena Separation (`C0` + `G1`)**: `C0` hosts the persistent workspace (`/workspace/submission/larry_cx`), client agents, and scoring harness; `G1` hosts the ephemeral scratch workspace (`/scratch/submission/larry_cx`), SGLang SM120 engine, and Rust OASP gateway.
- **Strict Baseline Isolation**: Pure upstream SGLang (`9b0ad089`, `OminiX-ds4f-SGLang-base`) is kept completely unmodified as `B0`. All candidate optimizations live in `sglang-opt/` behind explicit opt-in flags (`--sm120-opt-profile`, `--engram-replication per_numa_vmm`, `SGLANG_ENABLE_OASP_KV_PIN=1`) until passing 8-GPU Tier 2 paired gates.
- **Hardware-Matched Memory Split**: GPU weights (`285.50 GiB` total) and FP8 KV/SWA pools stay in GDDR7 HBM (`96 GiB/GPU`), while the `188.83 GiB` Engram embedding tables (`layer 1`: `96.7 GiB`, `layer 14`: `96.7 GiB`) stay in host DRAM (`1.0 TiB` dual-socket host) via 2 MiB `HOST_NUMA` CUDA VMM pages (`per_numa_vmm`).

---

## 2. Target Model & Multi-GPU Topology (`DeepSeek-V4.1-Flash-1214`)

Locked revision: `1589ebaad349c28fa53ee02584ff0b48c1728522` ([configs/models/1214.json](../configs/models/1214.json)).

### Model Hyperparameters
- `num_hidden_layers = 40`, `hidden_size = 5120`, `vocab_size = 129280`
- `num_attention_heads = 64`, `o_groups = 8`, `o_lora_rank = 1024`, `q_lora_rank = 1280`
- `n_routed_experts = 384`, `num_experts_per_tok = 6`, `moe_intermediate_size = 2304` (FP4 / MXFP4 MoE), `n_shared_experts = 1`
- `hc_mult = 4`, `hc_sinkhorn_iters = 20`, `engram_layer_ids = [1, 14]`
- Speculative decoding: **DSpark** (`block_size = 5`), **Breakable Prefill CUDA Graph + Full Decode CUDA Graph**, **Unified Radix Prefix Cache**, **FP4 Indexer**.

### Parallelism Modes & Memory Footprint

Because `num_attention_heads = 64` and `o_groups = 8` are powers of 2, valid parallel degrees must divide 8 (`4` or `8`; 6-GPU and 7-GPU topologies are algebraically invalid without weight padding).

| Mode | GPUs | Topology | Weights / GPU | KV Headroom (`--static-memory`) | Status |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Submission `TP8`** | `0..7` (Dual-NUMA) | `TP8 / EP8 / DP1` | `~35.7 GiB` | `~50+ GiB` (`0.70` default) | Official `B0` baseline; awaiting GPU 7 return for Tier 2 `opt` acceptance |
| **Submission `DP8`** | `0..7` (Dual-NUMA) | `TP8 / EP8 / DP8 + DP LM Head` | `~35.7 GiB` | `~45+ GiB` (`0.70–0.85`) | Bug #1 (CG double-exec) & `c2.cuh:476` fixed in `opt`; awaiting 8-GPU parity & Tier 2 |
| **Dev `TP4` (`--dev-4gpu`)** | `0..3` (Intact NUMA-0) | `TP4 / EP4 / DP1` | `~71.4 GiB` | `3.51–4.07 GB` (`0.92`) | **End-to-end paired verified** (`bs=1` decode **+7.30%**; large-T prefill regression under diagnosis) |
| **Dev `DP4` (`--dev-4gpu`)** | `0..3` (Intact NUMA-0) | `TP4 / EP4 / DP4 + DP LM Head` | `~71.4 GiB` | Tight at `0.92` | `B0` crashes at `bs=8` (`c2.cuh:476`); `opt` blocked by `0958d8a` SWA cap + `SHARED_EXPERT_TP1` VRAM |

---

## 3. Dual-NUMA PCIe Gen5 Safety & Communication Stack

On dual-socket PCIe-only SM120 nodes (`GPU 0..3` on NUMA 0, `GPU 4..7` on NUMA 1, zero NVLink):
1. **Hard-Reboot Prevention ([ADR-0001](adr/ADR-0001-sm120-hardware-safety-and-p0-fixes.md))**: Setting `NCCL_P2P_LEVEL=SYS` triggers cross-socket PCIe P2P during CUDA Graph capture (`bs=128`) and hard-reboots the physical host. All launchers (`scripts/start_ds4f.py`, `scripts/sglang_opt/common.py`, `scripts/sglang_opt/microbench/allreduce_bench.py`) enforce `NCCL_P2P_LEVEL=NODE`, `NCCL_IB_DISABLE=1`, and `unset NCCL_IB_HCA`.
2. **Intra-NUMA 4-GPU Sparse IPC (`IntraNumaSparseIpcWorkspace`)**: Direct CUDA IPC peer read/write within a 4-GPU PCIe switch (`GPU 0..3`), achieving **`1.92×–2.72×`** vs 4-rank NCCL with bit-exact `0.0` error and 50× CUDA Graph replay stability.
3. **Cross-NUMA 2-GPU Pinned SHM (`PinnedShmPairWorkspace`)**: Replaces cross-UPI P2P with host pinned `/dev/shm` (immediately unlinked, zero `mbind` syscall), achieving **`1.13×–1.84×`** AllGather and **`1.12×–1.76×`** ReduceScatter across `GPU 0↔4`.

---

## 4. SM120 Kernel, Engram VMM & OASP KV Pinning Stack

Implemented in `sglang-opt/` and `src/` (details in [ADR-0002](adr/ADR-0002-card-agnostic-sm120-kernels-engram-vmm-and-oasp-kv-pin.md)):

- **`wo_a` Triton Swap-AB MXFP8 + Fused `wo_b` 128×4 Swizzle** (`sm120_wo_a_mxfp8.py`): Keeps `wo_a` in native `[32, 32]` UE8M0 FP8 (freeing `1.28 GiB/GPU` across 40 layers, `578 MiB/GPU` net observed on 4-GPU TP4 after pool sizing) and fuses `wo_b`'s downstream swizzled MXFP8 quantization into the epilogue.
- **Shared 1D MXFP8 `lm_head` (`backend="auto"` → `b12x`)** (`logits_processor.py`, `dspark.py`, `deepseek_v4.py`): Enabled automatically under `--sm120-opt-profile` **only when `--attention-dp > 1`** (full vocab `129280×4096`: `1.56×–2.90×`; TP8 sharded vocab `16384×4096` stays BF16 for `M<=128`).
- **BF16×3 Packed `mHC`** (`mhc.py`, `deepseek_v4_mhc.py`, `mhc_post_combine_norm_prefill.cuh`): Bit-exact (`max_abs_err=0.0`) packed BF16×3 Sinkhorn/projection path (`1.04×–1.69×`).
- **Routed-MXFP8 Fused Pack & Unpack+Swizzle + `pad_id=384`** (`sm120_routed_mxfp8_gather.py`, `moe_transport.py`): Cuts EP AllGather wire payload by **`-48.06%`** with `2.09×–2.15×` pack+unpack speedup.
- **Max-Q → Server Edition FP8 GEMM Fallback & SM120 FP4 Indexer** (`fp8_kernel.py` + 7 `[32, 32]` JSON configs, `fp4_indexer.py`): Ensures Max-Q SKU resolves tuned RTX PRO 6000 Blackwell Server Edition FP8 GEMM configs instead of falling back to untuned defaults.
- **Engram `per_numa_vmm` (`engram.py`, `engram_config.py`)**: Uses CUDA Driver VMM `CU_MEM_LOCATION_TYPE_HOST_NUMA` (2 MiB granularity) + `AF_UNIX SCM_RIGHTS` POSIX FD sharing across intra-NUMA ranks, completely bypassing container `transparent_hugepage/shmem_enabled='never'` (which forced `0%` huge pages on `B0`).
- **OASP Physical KV Pinning (`kv_pin_manager.py`, `http_server.py`, `src/sglang.rs`, `src/runtime/remote.rs`)**: Exposes `/internal/kv/{pin_stats,pin,unpin}` behind `SGLANG_ENABLE_OASP_KV_PIN=1` with TTL/quota tracking and automatic capability probing from the Rust OASP gateway.
