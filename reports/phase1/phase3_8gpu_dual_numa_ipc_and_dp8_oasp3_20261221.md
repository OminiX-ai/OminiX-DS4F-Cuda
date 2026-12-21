# Phase 3: 8-GPU Dual-NUMA PCIe-IPC AllReduce, DP8 SM120 Operators & OASP #3 Sticky Routing (`DeepSeek-V4.1-Flash-1214`)

- **Date:** 2026-12-21
- **Hardware:** `G1` — 8× NVIDIA RTX PRO 6000 Blackwell Max-Q (`96 GiB/GPU`, `SM120`, dual-socket PCIe Gen5, `NCCL_P2P_LEVEL=NODE`, `NCCL_IB_DISABLE=1`, `unset NCCL_IB_HCA`). All 8 GPUs verified idle (`1 MiB / 0%`) pre-start and post-teardown for every arm.

---

## 1. Key Engineering Changes

1. **8-GPU 4+4 Dual-NUMA PCIe-IPC AllReduce (`SGLANG_ENABLE_PCIE_IPC_ALLREDUCE=1`, FlashInfer `PcieIpcAllReduceWorkspace`)**:
   - Enabled inside `--sm120-opt-profile` for `TP8/EP8` alongside `NCCL_P2P_READ_ENABLE=1`, `SGLANG_ENABLE_MAXQ_SERVER_CONFIG_FALLBACK=1`, `SGLANG_OPT_SM120_MHC_BF16X3=1 (MIN_TOKENS=32)`, and `per_numa_vmm` 2 MiB CUDA VMM Engram.
2. **8-GPU `DP8/EP8` SM120 Compute & MoE Wiring (`dspark.py`, `moe_transport.py`)**:
   - Fixed `dspark.py:_mxfp8_lm_head_matmul` for SM120 (`backend="auto"` instead of SM100-only `"cute-dsl"`, plus `out: Optional[torch.Tensor] = None` for CUDA-Graph capture buffer reuse) and restored missing `envs` import in `moe_transport.py`.
3. **OASP Gap #3 — Sticky `cache_salt` DP Replica Routing & Ascend-Compatible Engine Aliases**:
   - `data_parallel_controller.py`: Deterministic `sha256(cache_salt) % num_dp_ranks` sticky routing when `SGLANG_ENABLE_OASP_KV_PIN=1`.
   - `io_struct.py` / `scheduler.py` / `http_server.py`: `target_dp_rank` targeting for `pin`/`warm`, broadcast `unpin` for 100% leak-free release across all DP replicas, and Ascend-compatible aliases `/v1/oasp/pin`, `/v1/oasp/unpin`, `/v1/oasp/warm`, `/v1/oasp/kv/stats`.

---

## 2. 8-GPU Live Performance Results (`TP8/EP8` & `DP8/EP8`, `chunk=8192`, `--phase1-graphs`, `seed=1214`)

| 8-GPU Workload | `B0` (`9b0ad089`, `TP8`) | `tp8_ipc_p2p` (`--ipc --p2p-read + vmm`) | **`tp8_sm120_ipc` (`--sm120-opt-profile --ipc`)** | `dp8_sm120_oasp3` (`DP8/EP8`) | **`tp8_sm120_ipc` vs `B0`** |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`bs=1` (`256in/128out`) `out t/s`** | `320.44 t/s` | `368.94 t/s` (`+15.1%`) | **`390.46 t/s`** | `158.06 t/s` | **`+21.85%` (`1.22×`)** |
| **`bs=1` TPOT p50 / TTFT p50** | `2.70 / 55.05 ms` | `2.33 / 49.30 ms` | **`2.18 / 48.65 ms`** | `5.33 / 131.43 ms` | **TPOT `-19.3%`, TTFT `-11.6%`** |
| `prefix_prime` (`768` cold) TTFT | `96.78 ms` | `88.16 ms` | **`86.68 ms`** | `301.86 ms` | **`-10.4%` TTFT** |
| **`bs=8` cold (`2048` in) `out t/s`** | `831.15 t/s` | `936.22 t/s` (`+12.6%`) | **`960.92 t/s`** | `654.15 t/s` | **`+15.61%` (`1.16×`)** |
| **`bs=8` TTFT p50 / TPOT p50** | `239.83 / 5.88 ms` | `223.45 / 4.96 ms` | **`219.19 / 4.92 ms`** | `254.31 / 6.72 ms` | **TTFT `-8.6%`, TPOT `-16.3%`** |
| **`bs=16` shared (`66.7%`) `out t/s`** | `1,055.43 t/s` | `1,415.43 t/s` (`+34.1%`) | **`1,502.11 t/s`** | `835.17 t/s` | **`+42.32%` (`1.42×`)** |
| **`bs=16` TTFT p50 / TPOT p50** | `353.11 / 11.64 ms` | `336.28 / 7.84 ms` | **`326.27 / 7.50 ms`** | `707.56 / 11.23 ms` | **TTFT `-7.6%`, TPOT `-35.6%` (`1.55×`)** |
| **`bs=4` long (`4×2048=8192`) TTFT / `out t/s`** | *(crashed `fp4_indexer_rope.cuh`)* | `520.33 ms` / `187.62 t/s` | **`396.49 ms` / `196.50 t/s`** | `1,195.96 ms` / `70.19 t/s` | **`10.5×` vs old `0958d8a` & fixes `B0` crash** |

### OASP #3 DP8 Sticky Routing Proof (`dp8_sm120_oasp3`)
- `cold_replicas_pinned = [[0, 1, 16384]]` — pinned strictly on target DP rank `0` only (`0` pins on the other 7 replicas).
- Resumed turn under `DP8` achieved **`98.8%` cache hit** (vs `8.33%` on non-sticky `bs=16` shared prefix).
- Fixed `unpin` broadcast (`target_dp_rank=None`) after observing 1 residual pin on DP8 so all DP ranks release cleanly to `0`.

### Architectural Verdict (`TP8/EP8` vs `DP8/EP8`)
- **`TP8/EP8 + --sm120-opt-profile` (with `--ipc` 4+4 Dual-NUMA PCIe-IPC AllReduce)** beats `B0` across every single workload (`+15.6%` to `+42.3%` throughput, `-7.6%` to `-35.6%` latency) AND beats `DP8/EP8` by `1.47×–3.02×` across `bs=1..16` and `8192` prefill.
