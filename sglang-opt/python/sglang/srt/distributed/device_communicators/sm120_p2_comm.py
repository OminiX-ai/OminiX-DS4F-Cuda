"""SM120 Phase 2 CUDA C++ JIT Collectives (Zero Cross-UPI GPU P2P, Zero mbind).

Two low-level collectives extracted from our verified SM120 Phase 2 probe:

1. **``PinnedShmPairWorkspace`` (Track 1a — 2-Rank Cross-NUMA Pinned-SHM AG/RS)**:
   - Replaces 2-rank cross-NUMA NCCL NODE SHM on paired twins ``{k, k+4}`` with
     a direct zero-copy host-pinned ``/dev/shm`` CUDA kernel.
   - Local-NUMA page placement via ``os.sched_setaffinity`` first-touch (no
     ``mbind(2)`` syscall — Docker seccomp safe) and ``cudaHostRegisterMapped``
     (strictly ZERO cross-UPI GPU P2P!).
   - After both pair ranks ``mmap`` and register both segments, the creator
     unlinks its ``/dev/shm`` path immediately so POSIX keeps the backing pages
     alive while guaranteeing zero orphan ``/dev/shm`` files even on ``SIGKILL``.
   - Monotonic device-side ``epoch_state`` double-buffered ``st.release.sys`` /
     ``ld.acquire.sys`` protocol (100% CUDA-Graph-safe, fixed block count).

2. **``IntraNumaSparseIpcWorkspace`` (Track 1b — 4-Rank Intra-NUMA Sparse IPC RS)**:
   - Strictly intra-NUMA 4-GPU CUDA IPC ReduceScatter on ``{0,1,2,3}`` and
     ``{4,5,6,7}`` (never opens IPC handles across NUMA sockets).
   - Reads canonical ``[2, 4, L, D]`` directly (0 us transpose, eliminating
     ``reordered.copy_``!) and inspects ``topk_ids [8*L, K]`` on GPU to skip
     pushing ALL exact-zero inactive & pad rows over PCIe (100% bit-exact!).
   - Supports both Flat-Sparse (``variant=0``) and PIX-Staged ``{0,1}/{2,3}``
     Sparse (``variant=1``), plus chunked ``EXTEND`` prefill via
     ``input_rank_stride_rows`` + ``row_offset``.
"""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import logging
import mmap
import os
from pathlib import Path
from typing import Any, List, Optional, Tuple

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_EXT_CACHE: Optional[Any] = None

CUDA_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace sglang_sm120_p2 {

constexpr int kMaxBlocks = 64;
constexpr int kFlagStrideBytes = 128;  // 128B per block flag to avoid false sharing
constexpr int kFlagStrideWords = kFlagStrideBytes / sizeof(uint32_t);  // 32 u32 words

__device__ __forceinline__ uint4 ld_global_nc_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_global_u4(uint4* ptr, uint4 v) {
  asm volatile("st.global.v4.b32 [%4], {%0, %1, %2, %3};"
               :
               : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ptr));
}

__device__ __forceinline__ uint4 ld_relaxed_sys_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_relaxed_sys_u4(uint4* ptr, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.b32 [%4], {%0, %1, %2, %3};"
               :
               : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ptr)
               : "memory");
}

__device__ __forceinline__ uint32_t ld_relaxed_gpu_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void st_relaxed_gpu_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.relaxed.gpu.global.u32 [%1], %0;" : : "r"(v), "l"(ptr) : "memory");
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%1], %0;" : : "r"(v), "l"(ptr) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%1], %0;" : : "r"(v), "l"(ptr) : "memory");
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void st_release_sys_u64(uint64_t* ptr, uint64_t v) {
  asm volatile("st.release.sys.global.u64 [%1], %0;" : : "l"(v), "l"(ptr) : "memory");
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void st_relaxed_sys_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.relaxed.sys.global.u32 [%1], %0;" : : "r"(v), "l"(ptr) : "memory");
}

__device__ __forceinline__ void fence_sys() {
  asm volatile("fence.acq_rel.sys;" ::: "memory");
}

__device__ __forceinline__ bool epoch_pending(uint32_t observed, uint32_t target) {
  return static_cast<int32_t>(observed - target) < 0;
}

__host__ __device__ __forceinline__ int64_t min_i64(int64_t a, int64_t b) {
  return a < b ? a : b;
}

__host__ __device__ __forceinline__ int64_t max_i64(int64_t a, int64_t b) {
  return a > b ? a : b;
}

__device__ __forceinline__ void accum_bf16_u4(float acc[8], uint4 raw) {
  const nv_bfloat16* p = reinterpret_cast<const nv_bfloat16*>(&raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] += __bfloat162float(p[i]);
  }
}

__device__ __forceinline__ uint4 pack_bf16_u4(const float acc[8]) {
  uint4 raw;
  nv_bfloat16* p = reinterpret_cast<nv_bfloat16*>(&raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    p[i] = __float2bfloat16_rn(acc[i]);
  }
  return raw;
}

__device__ __forceinline__ uint4 add_bf16_u4_fp32(uint4 a, uint4 b) {
  const nv_bfloat16* pa = reinterpret_cast<const nv_bfloat16*>(&a);
  const nv_bfloat16* pb = reinterpret_cast<const nv_bfloat16*>(&b);
  uint4 out;
  nv_bfloat16* po = reinterpret_cast<nv_bfloat16*>(&out);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    po[i] = __float2bfloat16_rn(__bfloat162float(pa[i]) + __bfloat162float(pb[i]));
  }
  return out;
}

__device__ __forceinline__ uint32_t enter_epoch(uint32_t* epoch_state) {
  __shared__ uint32_t s_epoch;
  if (threadIdx.x == 0) {
    s_epoch = ld_acquire_gpu_u32(&epoch_state[0]);
  }
  __syncthreads();
  return s_epoch;
}

__device__ __forceinline__ void retire_epoch(uint32_t* epoch_state, uint32_t epoch) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    uint32_t arrived = atomicAdd(&epoch_state[1], 1U) + 1U;
    if (arrived == gridDim.x) {
      st_relaxed_gpu_u32(&epoch_state[1], 0U);
      st_release_gpu_u32(&epoch_state[0], epoch + 1U);
    }
  }
}

// ============================================================================
// 1. 2-Rank Cross-NUMA Zero-Copy Host-Pinned SHM AllGather & ReduceScatter
// ============================================================================
struct ShmPairParams {
  uint64_t tx_base;
  uint64_t rx_base;
  uint64_t data_offset;
  uint64_t slot_bytes;
  uint32_t* epoch_state;
  const uint4* input;
  uint4* output;
  int64_t shard_packs;
  int island_idx;
};

__global__ void shm_pair_all_gather_kernel(ShmPairParams p) {
  const uint32_t epoch = enter_epoch(p.epoch_state);
  const uint32_t slot = epoch & 1U;

  const int64_t packs_per_cta = (p.shard_packs + gridDim.x - 1) / gridDim.x;
  const int64_t begin = static_cast<int64_t>(blockIdx.x) * packs_per_cta;
  const int64_t end = min(p.shard_packs, begin + packs_per_cta);

  uint4* tx_data = reinterpret_cast<uint4*>(p.tx_base + p.data_offset + slot * p.slot_bytes);
  const uint4* rx_data = reinterpret_cast<const uint4*>(p.rx_base + p.data_offset + slot * p.slot_bytes);
  uint4* out_self = p.output + static_cast<int64_t>(p.island_idx) * p.shard_packs;
  uint4* out_peer = p.output + static_cast<int64_t>(1 - p.island_idx) * p.shard_packs;

  for (int64_t idx = begin + threadIdx.x; idx < end; idx += blockDim.x) {
    uint4 v = ld_global_nc_u4(p.input + idx);
    st_relaxed_sys_u4(tx_data + idx, v);
    st_global_u4(out_self + idx, v);
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    fence_sys();
    uint32_t* tx_flag = reinterpret_cast<uint32_t*>(p.tx_base) +
                        (slot * kMaxBlocks + blockIdx.x) * kFlagStrideWords;
    const uint32_t* rx_flag = reinterpret_cast<const uint32_t*>(p.rx_base) +
                              (slot * kMaxBlocks + blockIdx.x) * kFlagStrideWords;
    st_release_sys_u32(tx_flag, epoch);
    while (epoch_pending(ld_acquire_sys_u32(rx_flag), epoch)) {
    }
  }
  __syncthreads();

  for (int64_t idx = begin + threadIdx.x; idx < end; idx += blockDim.x) {
    uint4 v = ld_relaxed_sys_u4(rx_data + idx);
    st_global_u4(out_peer + idx, v);
  }

  retire_epoch(p.epoch_state, epoch);
}

__global__ void shm_pair_reduce_scatter_kernel(ShmPairParams p) {
  const uint32_t epoch = enter_epoch(p.epoch_state);
  const uint32_t slot = epoch & 1U;

  const int64_t packs_per_cta = (p.shard_packs + gridDim.x - 1) / gridDim.x;
  const int64_t begin = static_cast<int64_t>(blockIdx.x) * packs_per_cta;
  const int64_t end = min(p.shard_packs, begin + packs_per_cta);

  uint4* tx_data = reinterpret_cast<uint4*>(p.tx_base + p.data_offset + slot * p.slot_bytes);
  const uint4* rx_data = reinterpret_cast<const uint4*>(p.rx_base + p.data_offset + slot * p.slot_bytes);
  const uint4* in_self = p.input + static_cast<int64_t>(p.island_idx) * p.shard_packs;
  const uint4* in_peer = p.input + static_cast<int64_t>(1 - p.island_idx) * p.shard_packs;

  for (int64_t idx = begin + threadIdx.x; idx < end; idx += blockDim.x) {
    uint4 v = ld_global_nc_u4(in_peer + idx);
    st_relaxed_sys_u4(tx_data + idx, v);
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    fence_sys();
    uint32_t* tx_flag = reinterpret_cast<uint32_t*>(p.tx_base) +
                        (slot * kMaxBlocks + blockIdx.x) * kFlagStrideWords;
    const uint32_t* rx_flag = reinterpret_cast<const uint32_t*>(p.rx_base) +
                              (slot * kMaxBlocks + blockIdx.x) * kFlagStrideWords;
    st_release_sys_u32(tx_flag, epoch);
    while (epoch_pending(ld_acquire_sys_u32(rx_flag), epoch)) {
    }
  }
  __syncthreads();

  for (int64_t idx = begin + threadIdx.x; idx < end; idx += blockDim.x) {
    uint4 a = ld_global_nc_u4(in_self + idx);
    uint4 b = ld_relaxed_sys_u4(rx_data + idx);
    st_global_u4(p.output + idx, add_bf16_u4_fp32(a, b));
  }

  retire_epoch(p.epoch_state, epoch);
}

// ============================================================================
// 2. 4-Rank Intra-NUMA Bit-Exact Sparse Active-Row PCIe-IPC ReduceScatter
// ============================================================================
struct SparseIpcRsParams {
  uint64_t peer_base[4];
  uint64_t mask_offset;
  uint64_t mask_slot_bytes;
  uint64_t mask_source_stride;
  uint64_t data_offset;
  uint64_t data_slot_bytes;
  uint64_t data_source_stride_packs;
  uint32_t* epoch_state;
  const uint4* input;
  const int32_t* topk_ids;
  uint4* output;
  int64_t rows_per_rank;
  int64_t input_rank_stride_rows;
  int64_t row_offset;
  int64_t row_packs;
  int top_k;
  int ep_start;
  int ep_end;
  int local_rank;
};

__device__ __forceinline__ int peer_slot_idx(int dst, int src, int compact_slots) {
  return compact_slots ? ((src < dst) ? src : (src - 1)) : src;
}

__device__ __forceinline__ uint32_t* ipc_flag_ptr(
    const SparseIpcRsParams& p, int target_rank, uint32_t slot, int phase, int block, int sender) {
  size_t idx = ((((static_cast<size_t>(slot) * 2 + phase) * kMaxBlocks + block) * 4) + sender) *
               kFlagStrideWords;
  return reinterpret_cast<uint32_t*>(p.peer_base[target_rank]) + idx;
}

__device__ __forceinline__ uint32_t* ipc_mask_ptr(
    const SparseIpcRsParams& p, int target_rank, uint32_t slot, int source_slot) {
  return reinterpret_cast<uint32_t*>(p.peer_base[target_rank] + p.mask_offset +
                                     slot * p.mask_slot_bytes + source_slot * p.mask_source_stride);
}

__device__ __forceinline__ uint4* ipc_data_ptr(
    const SparseIpcRsParams& p, int target_rank, uint32_t slot, int source_slot) {
  return reinterpret_cast<uint4*>(p.peer_base[target_rank] + p.data_offset +
                                  slot * p.data_slot_bytes) +
         static_cast<int64_t>(source_slot) * p.data_source_stride_packs;
}

__device__ __forceinline__ uint32_t row_is_active(
    const int32_t* topk_ids, int64_t g_row, int top_k, int ep_start, int ep_end) {
  const int32_t* row_ids = topk_ids + g_row * top_k;
  for (int k = 0; k < top_k; ++k) {
    int eid = __ldg(row_ids + k);
    if (eid >= ep_start && eid < ep_end) {
      return 1U;
    }
  }
  return 0U;
}

__device__ __forceinline__ int64_t canonical_g_row(
    int dst, int64_t r_out, int64_t chunk_L, int64_t rank_stride, int64_t row_offset) {
  int64_t isl = r_out >= chunk_L ? 1 : 0;
  int64_t r_loc = r_out >= chunk_L ? (r_out - chunk_L) : r_out;
  return (isl * 4 + dst) * rank_stride + row_offset + r_loc;
}

__device__ __forceinline__ void ipc_barrier_mask(
    const SparseIpcRsParams& p, uint32_t slot, int phase, uint32_t epoch, uint32_t peer_mask) {
  __syncthreads();
  if (threadIdx.x == 0) {
    // Single CTA-ordered system fence, then emit ALL peer release signals before
    // spinning on ANY peer acquire flag (zero warp divergence, impossible for a
    // spin-wait to precede a peer signal under heavy PCIe bursts).
    fence_sys();
#pragma unroll
    for (int peer = 0; peer < 4; ++peer) {
      if (peer != p.local_rank && ((peer_mask & (1U << peer)) != 0U)) {
        st_release_sys_u32(ipc_flag_ptr(p, peer, slot, phase, blockIdx.x, p.local_rank), epoch);
      }
    }
#pragma unroll
    for (int peer = 0; peer < 4; ++peer) {
      if (peer != p.local_rank && ((peer_mask & (1U << peer)) != 0U)) {
        const uint32_t* self_f = ipc_flag_ptr(p, p.local_rank, slot, phase, blockIdx.x, peer);
        while (epoch_pending(ld_acquire_sys_u32(self_f), epoch)) {
        }
      }
    }
  }
  __syncthreads();
}

__global__ void flat_sparse_pcie_ipc_rs_kernel(SparseIpcRsParams p) {
  const uint32_t epoch = enter_epoch(p.epoch_state);
  const uint32_t slot = epoch & 1U;
  const int64_t total_out_rows = 2 * p.rows_per_rank;
  const int64_t rows_per_cta = (total_out_rows + gridDim.x - 1) / gridDim.x;
  const int64_t r_begin = static_cast<int64_t>(blockIdx.x) * rows_per_cta;
  const int64_t r_end = min(total_out_rows, r_begin + rows_per_cta);

  __shared__ uint32_t s_flag;

#pragma unroll 1
  for (int pass = 1; pass < 4; ++pass) {
    const int dst = (p.local_rank + pass) & 3;
    uint32_t* dst_mask = ipc_mask_ptr(p, dst, slot, p.local_rank);
    uint4* dst_data = ipc_data_ptr(p, dst, slot, p.local_rank);
    for (int64_t r_out = r_begin; r_out < r_end; ++r_out) {
      const int64_t g_row = canonical_g_row(
          dst, r_out, p.rows_per_rank, p.input_rank_stride_rows, p.row_offset);
      if (threadIdx.x == 0) {
        uint32_t act = row_is_active(p.topk_ids, g_row, p.top_k, p.ep_start, p.ep_end);
        st_relaxed_sys_u32(dst_mask + r_out, act);
        s_flag = act;
      }
      __syncthreads();
      const uint32_t act_row = s_flag;
      __syncthreads();
      if (act_row == 0U) {
        continue;
      }
      const uint4* src_row = p.input + g_row * p.row_packs;
      uint4* dst_row = dst_data + r_out * p.row_packs;
      for (int64_t k = threadIdx.x; k < p.row_packs; k += blockDim.x) {
        st_relaxed_sys_u4(dst_row + k, ld_global_nc_u4(src_row + k));
      }
    }
  }

  ipc_barrier_mask(p, slot, 0, epoch, 0xFU);

  const uint4* peer_data[4];
  const uint32_t* peer_mask_arr[4];
#pragma unroll
  for (int src = 0; src < 4; ++src) {
    peer_data[src] = ipc_data_ptr(p, p.local_rank, slot, src);
    peer_mask_arr[src] = ipc_mask_ptr(p, p.local_rank, slot, src);
  }

  for (int64_t r_out = r_begin; r_out < r_end; ++r_out) {
    const int64_t g_row = canonical_g_row(
        p.local_rank, r_out, p.rows_per_rank, p.input_rank_stride_rows, p.row_offset);
    if (threadIdx.x == 0) {
      uint32_t m = 0U;
#pragma unroll
      for (int src = 0; src < 4; ++src) {
        uint32_t act = (src == p.local_rank)
                           ? row_is_active(p.topk_ids, g_row, p.top_k, p.ep_start, p.ep_end)
                           : ld_relaxed_sys_u32(peer_mask_arr[src] + r_out);
        if (act) m |= (1U << src);
      }
      s_flag = m;
    }
    __syncthreads();
    const uint32_t active_mask = s_flag;
    __syncthreads();
    uint4* out_row = p.output + r_out * p.row_packs;

    if (active_mask == 0U) {
      const uint4 z = make_uint4(0U, 0U, 0U, 0U);
      for (int64_t k = threadIdx.x; k < p.row_packs; k += blockDim.x) {
        st_global_u4(out_row + k, z);
      }
    } else if (__popc(active_mask) == 1) {
      const int src = __ffs(active_mask) - 1;
      const uint4* src_row = (src == p.local_rank)
                                 ? (p.input + g_row * p.row_packs)
                                 : (peer_data[src] + r_out * p.row_packs);
      for (int64_t k = threadIdx.x; k < p.row_packs; k += blockDim.x) {
        uint4 v = (src == p.local_rank) ? ld_global_nc_u4(src_row + k) : ld_relaxed_sys_u4(src_row + k);
        st_global_u4(out_row + k, v);
      }
    } else {
      const uint4* self_row = p.input + g_row * p.row_packs;
      for (int64_t k = threadIdx.x; k < p.row_packs; k += blockDim.x) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int src = 0; src < 4; ++src) {
          if (active_mask & (1U << src)) {
            uint4 v = (src == p.local_rank)
                          ? ld_global_nc_u4(self_row + k)
                          : ld_relaxed_sys_u4(peer_data[src] + r_out * p.row_packs + k);
            accum_bf16_u4(acc, v);
          }
        }
        st_global_u4(out_row + k, pack_bf16_u4(acc));
      }
    }
  }

  retire_epoch(p.epoch_state, epoch);
}

__global__ void pix_sparse_pcie_ipc_rs_kernel(SparseIpcRsParams p) {
  const uint32_t epoch = enter_epoch(p.epoch_state);
  const uint32_t slot = epoch & 1U;
  const int64_t total_out_rows = 2 * p.rows_per_rank;
  const int64_t rows_per_cta = (total_out_rows + gridDim.x - 1) / gridDim.x;
  const int64_t r_begin = static_cast<int64_t>(blockIdx.x) * rows_per_cta;
  const int64_t r_end = min(total_out_rows, r_begin + rows_per_cta);

  const int self = p.local_rank;
  const int pix_peer = self ^ 1;
  const int node_peer = self ^ 2;
  const int diag_peer = self ^ 3;

  __shared__ uint32_t s_flag;

  uint32_t* pix_mask_own = ipc_mask_ptr(p, pix_peer, slot, 0);
  uint4* pix_data_own = ipc_data_ptr(p, pix_peer, slot, 0);
  uint32_t* pix_mask_fwd = ipc_mask_ptr(p, pix_peer, slot, 1);
  uint4* pix_data_fwd = ipc_data_ptr(p, pix_peer, slot, 1);

  for (int64_t r_out = r_begin; r_out < r_end; ++r_out) {
    {
      const int64_t g_row = canonical_g_row(
          pix_peer, r_out, p.rows_per_rank, p.input_rank_stride_rows, p.row_offset);
      if (threadIdx.x == 0) {
        uint32_t act = row_is_active(p.topk_ids, g_row, p.top_k, p.ep_start, p.ep_end);
        st_relaxed_sys_u32(pix_mask_own + r_out, act);
        s_flag = act;
      }
      __syncthreads();
      const uint32_t act_own = s_flag;
      __syncthreads();
      if (act_own) {
        const uint4* src_row = p.input + g_row * p.row_packs;
        uint4* dst_row = pix_data_own + r_out * p.row_packs;
        for (int64_t k = threadIdx.x; k < p.row_packs; k += blockDim.x) {
          st_relaxed_sys_u4(dst_row + k, ld_global_nc_u4(src_row + k));
        }
      }
    }
    {
      const int64_t g_row = canonical_g_row(
          diag_peer, r_out, p.rows_per_rank, p.input_rank_stride_rows, p.row_offset);
      if (threadIdx.x == 0) {
        uint32_t act = row_is_active(p.topk_ids, g_row, p.top_k, p.ep_start, p.ep_end);
        st_relaxed_sys_u32(pix_mask_fwd + r_out, act);
        s_flag = act;
      }
      __syncthreads();
      const uint32_t act_fwd = s_flag;
      __syncthreads();
      if (act_fwd) {
        const uint4* src_row = p.input + g_row * p.row_packs;
        uint4* dst_row = pix_data_fwd + r_out * p.row_packs;
        for (int64_t k = threadIdx.x; k < p.row_packs; k += blockDim.x) {
          st_relaxed_sys_u4(dst_row + k, ld_global_nc_u4(src_row + k));
        }
      }
    }
  }

  ipc_barrier_mask(p, slot, 0, epoch, (1U << self) | (1U << pix_peer));

  const uint32_t* recv_fwd_mask = ipc_mask_ptr(p, self, slot, 1);
  const uint4* recv_fwd_data = ipc_data_ptr(p, self, slot, 1);
  uint32_t* node_dst_mask = ipc_mask_ptr(p, node_peer, slot, 4);
  uint4* node_dst_data = ipc_data_ptr(p, node_peer, slot, 4);

  for (int64_t r_out = r_begin; r_out < r_end; ++r_out) {
    const int64_t g_row = canonical_g_row(
        node_peer, r_out, p.rows_per_rank, p.input_rank_stride_rows, p.row_offset);
    if (threadIdx.x == 0) {
      uint32_t a_self = row_is_active(p.topk_ids, g_row, p.top_k, p.ep_start, p.ep_end);
      uint32_t a_pix = ld_relaxed_sys_u32(recv_fwd_mask + r_out);
      uint32_t comb = (a_self | a_pix) ? 1U : 0U;
      st_relaxed_sys_u32(node_dst_mask + r_out, comb);
      s_flag = a_self | (a_pix << 1);
    }
    __syncthreads();
    const uint32_t m = s_flag;
    __syncthreads();
    if (m == 0U) {
      continue;
    }
    const uint4* self_row = p.input + g_row * p.row_packs;
    const uint4* pix_row = recv_fwd_data + r_out * p.row_packs;
    uint4* dst_row = node_dst_data + r_out * p.row_packs;
    if (m == 1U) {
      for (int64_t k = threadIdx.x; k < p.row_packs; k += blockDim.x) {
        st_relaxed_sys_u4(dst_row + k, ld_global_nc_u4(self_row + k));
      }
    } else if (m == 2U) {
      for (int64_t k = threadIdx.x; k < p.row_packs; k += blockDim.x) {
        st_relaxed_sys_u4(dst_row + k, ld_relaxed_sys_u4(pix_row + k));
      }
    } else {
      for (int64_t k = threadIdx.x; k < p.row_packs; k += blockDim.x) {
        st_relaxed_sys_u4(dst_row + k,
                          add_bf16_u4_fp32(ld_global_nc_u4(self_row + k), ld_relaxed_sys_u4(pix_row + k)));
      }
    }
  }

  ipc_barrier_mask(p, slot, 1, epoch, (1U << self) | (1U << node_peer));

  const uint32_t* recv_own_mask = ipc_mask_ptr(p, self, slot, 0);
  const uint4* recv_own_data = ipc_data_ptr(p, self, slot, 0);
  const uint32_t* recv_node_mask = ipc_mask_ptr(p, self, slot, 4);
  const uint4* recv_node_data = ipc_data_ptr(p, self, slot, 4);

  for (int64_t r_out = r_begin; r_out < r_end; ++r_out) {
    const int64_t g_row = canonical_g_row(
        self, r_out, p.rows_per_rank, p.input_rank_stride_rows, p.row_offset);
    if (threadIdx.x == 0) {
      uint32_t m = 0U;
      if (row_is_active(p.topk_ids, g_row, p.top_k, p.ep_start, p.ep_end)) m |= 1U;
      if (ld_relaxed_sys_u32(recv_own_mask + r_out)) m |= 2U;
      if (ld_relaxed_sys_u32(recv_node_mask + r_out)) m |= 4U;
      s_flag = m;
    }
    __syncthreads();
    const uint32_t m = s_flag;
    __syncthreads();
    uint4* out_row = p.output + r_out * p.row_packs;
    if (m == 0U) {
      const uint4 z = make_uint4(0U, 0U, 0U, 0U);
      for (int64_t k = threadIdx.x; k < p.row_packs; k += blockDim.x) {
        st_global_u4(out_row + k, z);
      }
    } else if (__popc(m) == 1) {
      const uint4* src_row = (m == 1U) ? (p.input + g_row * p.row_packs)
                                       : ((m == 2U) ? (recv_own_data + r_out * p.row_packs)
                                                    : (recv_node_data + r_out * p.row_packs));
      for (int64_t k = threadIdx.x; k < p.row_packs; k += blockDim.x) {
        uint4 v = (m == 1U) ? ld_global_nc_u4(src_row + k) : ld_relaxed_sys_u4(src_row + k);
        st_global_u4(out_row + k, v);
      }
    } else {
      const uint4* self_row = p.input + g_row * p.row_packs;
      const uint4* pix_row = recv_own_data + r_out * p.row_packs;
      const uint4* node_row = recv_node_data + r_out * p.row_packs;
      for (int64_t k = threadIdx.x; k < p.row_packs; k += blockDim.x) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (m & 1U) accum_bf16_u4(acc, ld_global_nc_u4(self_row + k));
        if (m & 2U) accum_bf16_u4(acc, ld_relaxed_sys_u4(pix_row + k));
        if (m & 4U) accum_bf16_u4(acc, ld_relaxed_sys_u4(node_row + k));
        st_global_u4(out_row + k, pack_bf16_u4(acc));
      }
    }
  }

  retire_epoch(p.epoch_state, epoch);
}

static void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
  }
}

int64_t register_host_shm(int64_t host_ptr, int64_t nbytes) {
  void* ptr = reinterpret_cast<void*>(host_ptr);
  check_cuda(cudaHostRegister(ptr, static_cast<size_t>(nbytes), cudaHostRegisterMapped),
             "cudaHostRegister(Mapped)");
  void* dev_ptr = nullptr;
  check_cuda(cudaHostGetDevicePointer(&dev_ptr, ptr, 0), "cudaHostGetDevicePointer");
  return reinterpret_cast<int64_t>(dev_ptr);
}

void unregister_host_shm(int64_t host_ptr) {
  void* ptr = reinterpret_cast<void*>(host_ptr);
  cudaHostUnregister(ptr);
}

std::vector<int64_t> alloc_ipc_buffer(int64_t nbytes) {
  void* ptr = nullptr;
  check_cuda(cudaMalloc(&ptr, static_cast<size_t>(nbytes)), "cudaMalloc(ipc)");
  check_cuda(cudaMemset(ptr, 0, static_cast<size_t>(nbytes)), "cudaMemset(ipc)");
  cudaIpcMemHandle_t handle{};
  check_cuda(cudaIpcGetMemHandle(&handle, ptr), "cudaIpcGetMemHandle");
  std::vector<int64_t> out(1 + sizeof(cudaIpcMemHandle_t));
  out[0] = reinterpret_cast<int64_t>(ptr);
  const uint8_t* raw = reinterpret_cast<const uint8_t*>(&handle);
  for (size_t i = 0; i < sizeof(cudaIpcMemHandle_t); ++i) {
    out[1 + i] = static_cast<int64_t>(raw[i]);
  }
  return out;
}

int64_t open_ipc_handle(const std::vector<int64_t>& handle_bytes) {
  if (handle_bytes.size() != sizeof(cudaIpcMemHandle_t)) {
    throw std::runtime_error("Invalid cudaIpcMemHandle_t byte length");
  }
  cudaIpcMemHandle_t handle{};
  uint8_t* raw = reinterpret_cast<uint8_t*>(&handle);
  for (size_t i = 0; i < sizeof(cudaIpcMemHandle_t); ++i) {
    raw[i] = static_cast<uint8_t>(handle_bytes[i]);
  }
  void* ptr = nullptr;
  check_cuda(cudaIpcOpenMemHandle(&ptr, handle, cudaIpcMemLazyEnablePeerAccess),
             "cudaIpcOpenMemHandle");
  return reinterpret_cast<int64_t>(ptr);
}

void close_ipc_handle(int64_t dev_ptr) {
  cudaIpcCloseMemHandle(reinterpret_cast<void*>(dev_ptr));
}

void free_ipc_buffer(int64_t dev_ptr) {
  cudaFree(reinterpret_cast<void*>(dev_ptr));
}

void launch_shm_pair_ag(
    int64_t tx_dev, int64_t rx_dev, int64_t data_offset, int64_t slot_bytes,
    torch::Tensor epoch_state, torch::Tensor inp, torch::Tensor out,
    int island_idx, int blocks, int threads) {
  TORCH_CHECK(inp.is_cuda() && out.is_cuda() && inp.is_contiguous() && out.is_contiguous(),
              "SHM AG requires contiguous CUDA tensors");
  int64_t shard_bytes = inp.numel() * inp.element_size();
  int64_t out_bytes = out.numel() * out.element_size();
  TORCH_CHECK(out_bytes == 2 * shard_bytes, "SHM AG output must be 2x shard_bytes");
  TORCH_CHECK(island_idx == 0 || island_idx == 1, "island_idx must be 0 or 1");
  TORCH_CHECK(blocks >= 1 && blocks <= kMaxBlocks, "blocks out of [1, kMaxBlocks]");
  TORCH_CHECK(shard_bytes % 16 == 0, "shard_bytes must be 16B aligned");
  TORCH_CHECK(shard_bytes <= slot_bytes, "shard_bytes exceeds SHM slot_bytes");
  ShmPairParams p{};
  p.tx_base = static_cast<uint64_t>(tx_dev);
  p.rx_base = static_cast<uint64_t>(rx_dev);
  p.data_offset = static_cast<uint64_t>(data_offset);
  p.slot_bytes = static_cast<uint64_t>(slot_bytes);
  p.epoch_state = reinterpret_cast<uint32_t*>(epoch_state.data_ptr());
  p.input = reinterpret_cast<const uint4*>(inp.data_ptr());
  p.output = reinterpret_cast<uint4*>(out.data_ptr());
  p.shard_packs = shard_bytes / 16;
  p.island_idx = island_idx;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  shm_pair_all_gather_kernel<<<blocks, threads, 0, stream>>>(p);
  check_cuda(cudaGetLastError(), "shm_pair_all_gather_kernel");
}

void launch_shm_pair_rs(
    int64_t tx_dev, int64_t rx_dev, int64_t data_offset, int64_t slot_bytes,
    torch::Tensor epoch_state, torch::Tensor inp, torch::Tensor out,
    int island_idx, int blocks, int threads) {
  TORCH_CHECK(inp.is_cuda() && out.is_cuda() && inp.is_contiguous() && out.is_contiguous(),
              "SHM RS requires contiguous CUDA tensors");
  TORCH_CHECK(inp.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16,
              "SHM RS requires bfloat16 tensors");
  int64_t shard_bytes = out.numel() * out.element_size();
  int64_t in_bytes = inp.numel() * inp.element_size();
  TORCH_CHECK(in_bytes == 2 * shard_bytes, "SHM RS input must be 2x shard_bytes");
  TORCH_CHECK(island_idx == 0 || island_idx == 1, "island_idx must be 0 or 1");
  TORCH_CHECK(blocks >= 1 && blocks <= kMaxBlocks, "blocks out of [1, kMaxBlocks]");
  TORCH_CHECK(shard_bytes % 16 == 0, "shard_bytes must be 16B aligned");
  TORCH_CHECK(shard_bytes <= slot_bytes, "shard_bytes exceeds SHM slot_bytes");
  ShmPairParams p{};
  p.tx_base = static_cast<uint64_t>(tx_dev);
  p.rx_base = static_cast<uint64_t>(rx_dev);
  p.data_offset = static_cast<uint64_t>(data_offset);
  p.slot_bytes = static_cast<uint64_t>(slot_bytes);
  p.epoch_state = reinterpret_cast<uint32_t*>(epoch_state.data_ptr());
  p.input = reinterpret_cast<const uint4*>(inp.data_ptr());
  p.output = reinterpret_cast<uint4*>(out.data_ptr());
  p.shard_packs = shard_bytes / 16;
  p.island_idx = island_idx;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  shm_pair_reduce_scatter_kernel<<<blocks, threads, 0, stream>>>(p);
  check_cuda(cudaGetLastError(), "shm_pair_reduce_scatter_kernel");
}

void launch_sparse_ipc_rs(
    const std::vector<int64_t>& peer_bases,
    int64_t mask_offset, int64_t mask_slot_bytes, int64_t mask_source_stride,
    int64_t data_offset, int64_t data_slot_bytes, int64_t data_source_stride_packs,
    torch::Tensor epoch_state, torch::Tensor inp, torch::Tensor topk_ids, torch::Tensor out,
    int64_t rows_per_rank, int64_t input_rank_stride_rows, int64_t row_offset,
    int64_t hidden_bf16, int top_k,
    int ep_start, int ep_end, int local_rank, int variant, int blocks, int threads) {
  TORCH_CHECK(peer_bases.size() == 4, "Exactly 4 intra-NUMA peers required");
  TORCH_CHECK(local_rank >= 0 && local_rank < 4, "local_rank out of [0, 4)");
  TORCH_CHECK(inp.is_cuda() && out.is_cuda() && topk_ids.is_cuda(),
              "Sparse IPC RS requires CUDA tensors");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() && topk_ids.is_contiguous(),
              "Sparse IPC RS requires contiguous tensors");
  TORCH_CHECK(inp.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16,
              "Sparse IPC RS requires bfloat16 inp/out");
  TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32 && topk_ids.dim() == 2,
              "Sparse IPC RS requires 2D int32 topk_ids");
  TORCH_CHECK(blocks >= 1 && blocks <= kMaxBlocks, "blocks out of [1, kMaxBlocks]");
  TORCH_CHECK((hidden_bf16 * 2) % 16 == 0, "Row bytes must be 16B aligned");
  TORCH_CHECK(rows_per_rank > 0 && row_offset >= 0 &&
                  row_offset + rows_per_rank <= input_rank_stride_rows,
              "Invalid chunk row bounds for sparse IPC RS");
  TORCH_CHECK(inp.size(0) >= 8 * input_rank_stride_rows &&
                  topk_ids.size(0) >= 8 * input_rank_stride_rows,
              "inp/topk_ids rows smaller than 8 * input_rank_stride_rows");
  TORCH_CHECK(out.size(0) == 2 * rows_per_rank && out.size(1) == hidden_bf16,
              "out shape mismatch for sparse IPC RS");
  int64_t row_packs = (hidden_bf16 * 2) / 16;
  TORCH_CHECK(2 * rows_per_rank * static_cast<int64_t>(sizeof(uint32_t)) <= mask_source_stride,
              "2*rows_per_rank exceeds IPC mask_source_stride");
  TORCH_CHECK(2 * rows_per_rank * row_packs <= data_source_stride_packs,
              "2*rows_per_rank*row_packs exceeds IPC data_source_stride_packs");
  SparseIpcRsParams p{};
  for (int i = 0; i < 4; ++i) p.peer_base[i] = static_cast<uint64_t>(peer_bases[i]);
  p.mask_offset = static_cast<uint64_t>(mask_offset);
  p.mask_slot_bytes = static_cast<uint64_t>(mask_slot_bytes);
  p.mask_source_stride = static_cast<uint64_t>(mask_source_stride);
  p.data_offset = static_cast<uint64_t>(data_offset);
  p.data_slot_bytes = static_cast<uint64_t>(data_slot_bytes);
  p.data_source_stride_packs = static_cast<uint64_t>(data_source_stride_packs);
  p.epoch_state = reinterpret_cast<uint32_t*>(epoch_state.data_ptr());
  p.input = reinterpret_cast<const uint4*>(inp.data_ptr());
  p.topk_ids = topk_ids.data_ptr<int32_t>();
  p.output = reinterpret_cast<uint4*>(out.data_ptr());
  p.rows_per_rank = rows_per_rank;
  p.input_rank_stride_rows = input_rank_stride_rows;
  p.row_offset = row_offset;
  p.row_packs = row_packs;
  p.top_k = top_k;
  p.ep_start = ep_start;
  p.ep_end = ep_end;
  p.local_rank = local_rank;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  if (variant == 0) {
    flat_sparse_pcie_ipc_rs_kernel<<<blocks, threads, 0, stream>>>(p);
    check_cuda(cudaGetLastError(), "flat_sparse_pcie_ipc_rs_kernel");
  } else {
    pix_sparse_pcie_ipc_rs_kernel<<<blocks, threads, 0, stream>>>(p);
    check_cuda(cudaGetLastError(), "pix_sparse_pcie_ipc_rs_kernel");
  }
}

// ============================================================================
// 3. SM120 Phase 3 (100% Bit-Exact): Zero-Contention n_real SHM AG,
//    Hardware Copy Engine DMA AG/RS, Warp-Per-Row 128B-Aligned Sparse IPC AG,
//    and Varlen/Uniform Warp-Per-Row Sparse IPC RS!
// ============================================================================
__device__ __forceinline__ uint32_t row_is_active_ids_ptr(
    const int32_t* row_ids, int top_k, int ep_start, int ep_end) {
  for (int k = 0; k < top_k; ++k) {
    int eid = __ldg(row_ids + k);
    if (eid >= ep_start && eid < ep_end) {
      return 1U;
    }
  }
  return 0U;
}

__global__ void shm_pair_dma_barrier_kernel(
    uint64_t tx_base, uint64_t rx_base, uint32_t* epoch_state) {
  const uint32_t epoch = enter_epoch(epoch_state);
  const uint32_t slot = epoch & 1U;
  if (threadIdx.x == 0) {
    fence_sys();
    uint32_t* tx_flag =
        reinterpret_cast<uint32_t*>(tx_base) + (slot * kMaxBlocks) * kFlagStrideWords;
    const uint32_t* rx_flag =
        reinterpret_cast<const uint32_t*>(rx_base) + (slot * kMaxBlocks) * kFlagStrideWords;
    st_release_sys_u32(tx_flag, epoch);
    while (epoch_pending(ld_acquire_sys_u32(rx_flag), epoch)) {
    }
  }
  retire_epoch(epoch_state, epoch);
}

__global__ void bf16_add_u4_kernel(
    const uint4* a, const uint4* b, uint4* out, int64_t n_packs) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (; idx < n_packs; idx += stride) {
    st_global_u4(out + idx, add_bf16_u4_fp32(ld_global_nc_u4(a + idx), ld_global_nc_u4(b + idx)));
  }
}

struct ShmNrealAgParams {
  uint64_t tx_base;
  uint64_t rx_base;
  uint64_t data_offset;
  uint64_t slot_bytes;
  uint32_t* epoch_state;
  const uint4* input;
  uint4* output;  // peer-only [rows_peer_max, row_packs]
  const int32_t* n_real_ptr;
  int32_t* peer_n_real_out;  // optional 1-elem device slot recording peer's n_real
  int64_t rows_self_max;
  int64_t rows_peer_max;
  int64_t row_packs;
  int64_t id_byte_off;
  int top_k;
  int pad_expert_id;
};

__global__ void shm_pair_nreal_ag_kernel(ShmNrealAgParams p) {
  const uint32_t epoch = enter_epoch(p.epoch_state);
  const uint32_t slot = epoch & 1U;

  __shared__ int64_t s_ns;
  __shared__ int64_t s_np;
  if (threadIdx.x == 0) {
    int64_t ns = p.rows_self_max;
    if (p.n_real_ptr != nullptr) {
      int64_t dev_n = static_cast<int64_t>(__ldg(p.n_real_ptr));
      if (dev_n < ns) ns = dev_n;
      if (dev_n < 0) ns = 0;
    }
    s_ns = ns;
  }
  __syncthreads();

  const int64_t ns = s_ns;
  const int64_t self_packs = ns * p.row_packs;
  const int64_t ppc = (self_packs + gridDim.x - 1) / gridDim.x;
  const int64_t begin = static_cast<int64_t>(blockIdx.x) * ppc;
  const int64_t end = min(self_packs, begin + ppc);

  uint4* tx_data = reinterpret_cast<uint4*>(p.tx_base + p.data_offset + slot * p.slot_bytes);
  const uint4* rx_data = reinterpret_cast<const uint4*>(p.rx_base + p.data_offset + slot * p.slot_bytes);
  for (int64_t idx = begin + threadIdx.x; idx < end; idx += blockDim.x) {
    st_relaxed_sys_u4(tx_data + idx, ld_global_nc_u4(p.input + idx));
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    uint64_t* tx_flag64 = reinterpret_cast<uint64_t*>(
        reinterpret_cast<uint32_t*>(p.tx_base) +
        (slot * kMaxBlocks + blockIdx.x) * kFlagStrideWords);
    const uint64_t* rx_flag64 = reinterpret_cast<const uint64_t*>(
        reinterpret_cast<const uint32_t*>(p.rx_base) +
        (slot * kMaxBlocks + blockIdx.x) * kFlagStrideWords);
    // Pack (epoch in low 32b, ns in high 32b) into 1 atomic 64b transaction (binary-compatible
    // with 32b epoch flags at offset +0; eliminates 2nd uncached cross-UPI read!).
    const uint64_t tx_pkt =
        static_cast<uint64_t>(epoch) | (static_cast<uint64_t>(static_cast<uint32_t>(ns)) << 32);
    fence_sys();
    st_release_sys_u64(tx_flag64, tx_pkt);
    uint64_t rx_pkt = 0ULL;
    while (true) {
      rx_pkt = ld_acquire_sys_u64(rx_flag64);
      if (!epoch_pending(static_cast<uint32_t>(rx_pkt & 0xFFFFFFFFULL), epoch)) {
        break;
      }
    }
    int64_t np_obs = static_cast<int64_t>(static_cast<uint32_t>(rx_pkt >> 32));
    s_np = np_obs;
    if (blockIdx.x == 0 && p.peer_n_real_out != nullptr) {
      int64_t np_clamped = min_i64(p.rows_peer_max, max_i64(0, np_obs));
      *p.peer_n_real_out = static_cast<int32_t>(np_clamped);
    }
  }
  __syncthreads();

  const int64_t np = min_i64(p.rows_peer_max, max_i64(0, s_np));
  const int64_t peer_packs = np * p.row_packs;
  const int64_t p_ppc = (peer_packs + gridDim.x - 1) / gridDim.x;
  const int64_t p_begin = static_cast<int64_t>(blockIdx.x) * p_ppc;
  const int64_t p_end = min(peer_packs, p_begin + p_ppc);
  for (int64_t idx = p_begin + threadIdx.x; idx < p_end; idx += blockDim.x) {
    st_global_u4(p.output + idx, ld_relaxed_sys_u4(rx_data + idx));
  }
  // Stamp pad_expert_id + zero topk_weights into peer's skipped pad rows [np, rows_peer_max)
  for (int64_t r = np + blockIdx.x; r < p.rows_peer_max; r += gridDim.x) {
    if (threadIdx.x < p.top_k) {
      uint8_t* tail_base =
          reinterpret_cast<uint8_t*>(p.output + r * p.row_packs) + p.id_byte_off;
      int32_t* dst_ids = reinterpret_cast<int32_t*>(tail_base);
      float* dst_weights = reinterpret_cast<float*>(
          tail_base + static_cast<size_t>(p.top_k) * sizeof(int32_t));
      dst_ids[threadIdx.x] = p.pad_expert_id;
      dst_weights[threadIdx.x] = 0.0f;
    }
  }
  retire_epoch(p.epoch_state, epoch);
}

// Phase 4: 2-shard [2, rows, row_packs] SHM Pair AG with n_real pad-skip + peer_n_real recording
struct ShmPairAgNrealFullParams {
  uint64_t tx_base;
  uint64_t rx_base;
  uint64_t data_offset;
  uint64_t slot_bytes;
  uint32_t* epoch_state;
  const uint4* input;
  uint4* output;  // [2, rows, row_packs]
  const int32_t* n_real_ptr;
  int32_t* peer_n_real_out;
  int64_t rows;
  int64_t row_packs;
  int64_t id_byte_off;
  int top_k;
  int pad_expert_id;
  int island_idx;
};

__global__ void shm_pair_ag_nreal_full_kernel(ShmPairAgNrealFullParams p) {
  const uint32_t epoch = enter_epoch(p.epoch_state);
  const uint32_t slot = epoch & 1U;

  __shared__ int64_t s_ns;
  __shared__ int64_t s_np;
  if (threadIdx.x == 0) {
    int64_t ns = p.rows;
    if (p.n_real_ptr != nullptr) {
      int64_t dev_n = static_cast<int64_t>(__ldg(p.n_real_ptr));
      if (dev_n < ns) ns = dev_n;
      if (dev_n < 0) ns = 0;
    }
    s_ns = ns;
  }
  __syncthreads();

  const int64_t ns = s_ns;
  const int64_t shard_packs = p.rows * p.row_packs;
  const int64_t self_tx_packs = ns * p.row_packs;
  uint4* tx_data = reinterpret_cast<uint4*>(p.tx_base + p.data_offset + slot * p.slot_bytes);
  const uint4* rx_data = reinterpret_cast<const uint4*>(p.rx_base + p.data_offset + slot * p.slot_bytes);
  uint4* out_self = p.output + static_cast<int64_t>(p.island_idx) * shard_packs;
  uint4* out_peer = p.output + static_cast<int64_t>(1 - p.island_idx) * shard_packs;

  // Send only [0, ns) rows over UPI SHM and copy [0, ns) locally into out_self.
  // Pad rows [ns, rows) are stamped AFTER barrier (48B/row vs 5328B/row, 0 pre-barrier stall).
  const int64_t tx_ppc = (self_tx_packs + gridDim.x - 1) / gridDim.x;
  const int64_t tx_b = static_cast<int64_t>(blockIdx.x) * tx_ppc;
  const int64_t tx_e = min(self_tx_packs, tx_b + tx_ppc);
  for (int64_t idx = tx_b + threadIdx.x; idx < tx_e; idx += blockDim.x) {
    uint4 v = ld_global_nc_u4(p.input + idx);
    st_relaxed_sys_u4(tx_data + idx, v);
    st_global_u4(out_self + idx, v);
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    uint64_t* tx_flag64 = reinterpret_cast<uint64_t*>(
        reinterpret_cast<uint32_t*>(p.tx_base) +
        (slot * kMaxBlocks + blockIdx.x) * kFlagStrideWords);
    const uint64_t* rx_flag64 = reinterpret_cast<const uint64_t*>(
        reinterpret_cast<const uint32_t*>(p.rx_base) +
        (slot * kMaxBlocks + blockIdx.x) * kFlagStrideWords);
    // Single 64-bit release/acquire transaction carries both epoch (low 32b) and ns (high 32b).
    const uint64_t tx_pkt =
        static_cast<uint64_t>(epoch) | (static_cast<uint64_t>(static_cast<uint32_t>(ns)) << 32);
    fence_sys();
    st_release_sys_u64(tx_flag64, tx_pkt);
    uint64_t rx_pkt = 0ULL;
    while (true) {
      rx_pkt = ld_acquire_sys_u64(rx_flag64);
      if (!epoch_pending(static_cast<uint32_t>(rx_pkt & 0xFFFFFFFFULL), epoch)) {
        break;
      }
    }
    int64_t np_obs = static_cast<int64_t>(static_cast<uint32_t>(rx_pkt >> 32));
    s_np = np_obs;
    if (blockIdx.x == 0 && p.peer_n_real_out != nullptr) {
      int64_t np_clamped = min_i64(p.rows, max_i64(0, np_obs));
      *p.peer_n_real_out = static_cast<int32_t>(np_clamped);
    }
  }
  __syncthreads();

  const int64_t np = min_i64(p.rows, max_i64(0, s_np));
  const int64_t peer_rx_packs = np * p.row_packs;
  const int64_t rx_ppc = (peer_rx_packs + gridDim.x - 1) / gridDim.x;
  const int64_t rx_b = static_cast<int64_t>(blockIdx.x) * rx_ppc;
  const int64_t rx_e = min(peer_rx_packs, rx_b + rx_ppc);
  for (int64_t idx = rx_b + threadIdx.x; idx < rx_e; idx += blockDim.x) {
    st_global_u4(out_peer + idx, ld_relaxed_sys_u4(rx_data + idx));
  }
  if (static_cast<int>(threadIdx.x) < p.top_k) {
    for (int64_t r = ns + blockIdx.x; r < p.rows; r += gridDim.x) {
      uint8_t* tail_base =
          reinterpret_cast<uint8_t*>(out_self + r * p.row_packs) + p.id_byte_off;
      int32_t* dst_ids = reinterpret_cast<int32_t*>(tail_base);
      float* dst_weights = reinterpret_cast<float*>(
          tail_base + static_cast<size_t>(p.top_k) * sizeof(int32_t));
      dst_ids[threadIdx.x] = p.pad_expert_id;
      dst_weights[threadIdx.x] = 0.0f;
    }
    for (int64_t r = np + blockIdx.x; r < p.rows; r += gridDim.x) {
      uint8_t* tail_base =
          reinterpret_cast<uint8_t*>(out_peer + r * p.row_packs) + p.id_byte_off;
      int32_t* dst_ids = reinterpret_cast<int32_t*>(tail_base);
      float* dst_weights = reinterpret_cast<float*>(
          tail_base + static_cast<size_t>(p.top_k) * sizeof(int32_t));
      dst_ids[threadIdx.x] = p.pad_expert_id;
      dst_weights[threadIdx.x] = 0.0f;
    }
  }
  retire_epoch(p.epoch_state, epoch);
}

// Phase 4: SHM Pair RS (full & exchange-only) with n_real_self / n_real_peer pad-skip
struct ShmPairRsNrealParams {
  uint64_t tx_base;
  uint64_t rx_base;
  uint64_t data_offset;
  uint64_t slot_bytes;
  uint32_t* epoch_state;
  const uint4* input;
  uint4* output;
  const int32_t* n_real_self_ptr;
  const int32_t* n_real_peer_ptr;
  int64_t rows;
  int64_t row_packs;
  int island_idx;
};

__global__ void shm_pair_rs_nreal_kernel(ShmPairRsNrealParams p) {
  const uint32_t epoch = enter_epoch(p.epoch_state);
  const uint32_t slot = epoch & 1U;

  __shared__ int64_t s_ns;
  __shared__ int64_t s_np;
  if (threadIdx.x == 0) {
    int64_t ns = p.rows;
    if (p.n_real_self_ptr != nullptr) {
      int64_t v = static_cast<int64_t>(__ldg(p.n_real_self_ptr));
      ns = min_i64(p.rows, max_i64(0, v));
    }
    int64_t np = p.rows;
    if (p.n_real_peer_ptr != nullptr) {
      int64_t v = static_cast<int64_t>(__ldg(p.n_real_peer_ptr));
      np = min_i64(p.rows, max_i64(0, v));
    }
    s_ns = ns;
    s_np = np;
  }
  __syncthreads();

  const int64_t ns = s_ns;
  const int64_t np = s_np;
  const int64_t shard_packs = p.rows * p.row_packs;
  uint4* tx_data = reinterpret_cast<uint4*>(p.tx_base + p.data_offset + slot * p.slot_bytes);
  const uint4* rx_data = reinterpret_cast<const uint4*>(p.rx_base + p.data_offset + slot * p.slot_bytes);
  const uint4* in_self = p.input + static_cast<int64_t>(p.island_idx) * shard_packs;
  const uint4* in_peer = p.input + static_cast<int64_t>(1 - p.island_idx) * shard_packs;

  const int64_t tx_packs = np * p.row_packs;
  const int64_t tx_ppc = (tx_packs + gridDim.x - 1) / gridDim.x;
  const int64_t tx_b = static_cast<int64_t>(blockIdx.x) * tx_ppc;
  const int64_t tx_e = min(tx_packs, tx_b + tx_ppc);
  for (int64_t idx = tx_b + threadIdx.x; idx < tx_e; idx += blockDim.x) {
    st_relaxed_sys_u4(tx_data + idx, ld_global_nc_u4(in_peer + idx));
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    fence_sys();
    uint32_t* tx_flag = reinterpret_cast<uint32_t*>(p.tx_base) +
                        (slot * kMaxBlocks + blockIdx.x) * kFlagStrideWords;
    const uint32_t* rx_flag = reinterpret_cast<const uint32_t*>(p.rx_base) +
                              (slot * kMaxBlocks + blockIdx.x) * kFlagStrideWords;
    st_release_sys_u32(tx_flag, epoch);
    while (epoch_pending(ld_acquire_sys_u32(rx_flag), epoch)) {
    }
  }
  __syncthreads();

  const int64_t rx_packs = ns * p.row_packs;
  const int64_t rx_ppc = (rx_packs + gridDim.x - 1) / gridDim.x;
  const int64_t rx_b = static_cast<int64_t>(blockIdx.x) * rx_ppc;
  const int64_t rx_e = min(rx_packs, rx_b + rx_ppc);
  for (int64_t idx = rx_b + threadIdx.x; idx < rx_e; idx += blockDim.x) {
    uint4 a = ld_global_nc_u4(in_self + idx);
    uint4 b = ld_relaxed_sys_u4(rx_data + idx);
    st_global_u4(p.output + idx, add_bf16_u4_fp32(a, b));
  }
  const int64_t z_packs = shard_packs - rx_packs;
  if (z_packs > 0) {
    const uint4 z = make_uint4(0U, 0U, 0U, 0U);
    const int64_t z_ppc = (z_packs + gridDim.x - 1) / gridDim.x;
    const int64_t z_b = rx_packs + static_cast<int64_t>(blockIdx.x) * z_ppc;
    const int64_t z_e = min(shard_packs, z_b + z_ppc);
    for (int64_t idx = z_b + threadIdx.x; idx < z_e; idx += blockDim.x) {
      st_global_u4(p.output + idx, z);
    }
  }
  retire_epoch(p.epoch_state, epoch);
}

// Exchange-only SHM Pair RS (input = peer_island partial [rows, row_packs], output = rx_scratch [rows, row_packs])
__global__ void shm_pair_rs_exchange_nreal_kernel(ShmPairRsNrealParams p) {
  const uint32_t epoch = enter_epoch(p.epoch_state);
  const uint32_t slot = epoch & 1U;

  __shared__ int64_t s_ns;
  __shared__ int64_t s_np;
  if (threadIdx.x == 0) {
    int64_t ns = p.rows;
    if (p.n_real_self_ptr != nullptr) {
      int64_t v = static_cast<int64_t>(__ldg(p.n_real_self_ptr));
      ns = min_i64(p.rows, max_i64(0, v));
    }
    int64_t np = p.rows;
    if (p.n_real_peer_ptr != nullptr) {
      int64_t v = static_cast<int64_t>(__ldg(p.n_real_peer_ptr));
      np = min_i64(p.rows, max_i64(0, v));
    }
    s_ns = ns;
    s_np = np;
  }
  __syncthreads();

  const int64_t ns = s_ns;
  const int64_t np = s_np;
  const int64_t shard_packs = p.rows * p.row_packs;
  uint4* tx_data = reinterpret_cast<uint4*>(p.tx_base + p.data_offset + slot * p.slot_bytes);
  const uint4* rx_data = reinterpret_cast<const uint4*>(p.rx_base + p.data_offset + slot * p.slot_bytes);

  const int64_t tx_packs = np * p.row_packs;
  const int64_t tx_ppc = (tx_packs + gridDim.x - 1) / gridDim.x;
  const int64_t tx_b = static_cast<int64_t>(blockIdx.x) * tx_ppc;
  const int64_t tx_e = min(tx_packs, tx_b + tx_ppc);
  for (int64_t idx = tx_b + threadIdx.x; idx < tx_e; idx += blockDim.x) {
    st_relaxed_sys_u4(tx_data + idx, ld_global_nc_u4(p.input + idx));
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    fence_sys();
    uint32_t* tx_flag = reinterpret_cast<uint32_t*>(p.tx_base) +
                        (slot * kMaxBlocks + blockIdx.x) * kFlagStrideWords;
    const uint32_t* rx_flag = reinterpret_cast<const uint32_t*>(p.rx_base) +
                              (slot * kMaxBlocks + blockIdx.x) * kFlagStrideWords;
    st_release_sys_u32(tx_flag, epoch);
    while (epoch_pending(ld_acquire_sys_u32(rx_flag), epoch)) {
    }
  }
  __syncthreads();

  const int64_t rx_packs = ns * p.row_packs;
  const int64_t rx_ppc = (rx_packs + gridDim.x - 1) / gridDim.x;
  const int64_t rx_b = static_cast<int64_t>(blockIdx.x) * rx_ppc;
  const int64_t rx_e = min(rx_packs, rx_b + rx_ppc);
  for (int64_t idx = rx_b + threadIdx.x; idx < rx_e; idx += blockDim.x) {
    st_global_u4(p.output + idx, ld_relaxed_sys_u4(rx_data + idx));
  }
  const int64_t z_packs = shard_packs - rx_packs;
  if (z_packs > 0) {
    const uint4 z = make_uint4(0U, 0U, 0U, 0U);
    const int64_t z_ppc = (z_packs + gridDim.x - 1) / gridDim.x;
    const int64_t z_b = rx_packs + static_cast<int64_t>(blockIdx.x) * z_ppc;
    const int64_t z_e = min(shard_packs, z_b + z_ppc);
    for (int64_t idx = z_b + threadIdx.x; idx < z_e; idx += blockDim.x) {
      st_global_u4(p.output + idx, z);
    }
  }
  retire_epoch(p.epoch_state, epoch);
}

struct SparseIpcAgParams {
  uint64_t peer_base[4];
  uint64_t mask_offset;
  uint64_t mask_slot_bytes;
  uint64_t mask_source_stride;
  uint64_t data_offset;
  uint64_t data_slot_bytes;
  uint64_t data_source_stride_packs;
  uint32_t* epoch_state;
  const uint4* input;
  uint4* output;
  int64_t src_rows[4];
  int64_t dst_row_off[4];
  int64_t row_packs;
  int64_t stage_row_packs;
  int64_t id_byte_off;
  int top_k;
  int island_ep_base;
  int ep_per_rank;
  int pad_expert_id;
  int local_rank;
  int compact_slots;
};

__device__ __forceinline__ uint32_t* ag_ipc_flag_ptr(
    const SparseIpcAgParams& p, int target_rank, uint32_t slot, int block, int sender) {
  size_t idx = (((static_cast<size_t>(slot) * kMaxBlocks + block) * 4) + sender) * kFlagStrideWords;
  return reinterpret_cast<uint32_t*>(p.peer_base[target_rank]) + idx;
}

__device__ __forceinline__ uint32_t* ag_ipc_mask_ptr(
    const SparseIpcAgParams& p, int target_rank, uint32_t slot, int source_slot) {
  return reinterpret_cast<uint32_t*>(p.peer_base[target_rank] + p.mask_offset +
                                     slot * p.mask_slot_bytes + source_slot * p.mask_source_stride);
}

__device__ __forceinline__ uint4* ag_ipc_data_ptr(
    const SparseIpcAgParams& p, int target_rank, uint32_t slot, int source_slot) {
  return reinterpret_cast<uint4*>(p.peer_base[target_rank] + p.data_offset +
                                  slot * p.data_slot_bytes) +
         static_cast<int64_t>(source_slot) * p.data_source_stride_packs;
}

__global__ void warp_sparse_pcie_ipc_ag_half_kernel(SparseIpcAgParams p) {
  const uint32_t epoch = enter_epoch(p.epoch_state);
  const uint32_t slot = epoch & 1U;
  const int wid = threadIdx.x >> 5;
  const int lid = threadIdx.x & 31;
  const int nw = blockDim.x >> 5;
  const int64_t row_packs = p.row_packs;
  const int64_t stage_stride = p.stage_row_packs;

  const int64_t my_rows = p.src_rows[p.local_rank];
  const int64_t rows_per_cta = (my_rows + gridDim.x - 1) / gridDim.x;
  const int64_t r_begin = static_cast<int64_t>(blockIdx.x) * rows_per_cta;
  const int64_t r_end = min(my_rows, r_begin + rows_per_cta);
  const int64_t cta_words = (rows_per_cta + 31) >> 5;
  __shared__ uint32_t s_ag_word;

#pragma unroll 1
  for (int pass = 1; pass < 4; ++pass) {
    const int dst = (p.local_rank + pass) & 3;
    const int dst_ep_start = p.island_ep_base + dst * p.ep_per_rank;
    const int dst_ep_end = dst_ep_start + p.ep_per_rank;
    const int dst_slot = peer_slot_idx(dst, p.local_rank, p.compact_slots);
    uint32_t* dst_mask = ag_ipc_mask_ptr(p, dst, slot, dst_slot) + static_cast<int64_t>(blockIdx.x) * cta_words;
    uint4* dst_data = ag_ipc_data_ptr(p, dst, slot, dst_slot);
    for (int64_t t = 0; t < cta_words; ++t) {
      const int64_t r_tile = r_begin + t * 32;
      const int64_t tile_n = max_i64(0, min_i64(32, r_end - r_tile));
      if (wid == 0) {
        uint32_t act = 0U;
        if (lid < tile_n) {
          const uint4* src_row = p.input + (r_tile + lid) * row_packs;
          const int32_t* ids = reinterpret_cast<const int32_t*>(
              reinterpret_cast<const uint8_t*>(src_row) + p.id_byte_off);
          act = row_is_active_ids_ptr(ids, p.top_k, dst_ep_start, dst_ep_end);
        }
        uint32_t word = __ballot_sync(0xFFFFFFFFU, act != 0U);
        if (lid == 0) {
          st_relaxed_sys_u32(dst_mask + t, word);
          s_ag_word = word;
        }
      }
      __syncthreads();
      const uint32_t word = s_ag_word;
      for (int64_t j = wid; j < tile_n; j += nw) {
        if (((word >> j) & 1U) == 0U) continue;
        const int64_t r = r_tile + j;
        const uint4* src_row = p.input + r * row_packs;
        uint4* dst_row = dst_data + r * stage_stride;
        for (int64_t k = lid; k < row_packs; k += 32) {
          st_relaxed_sys_u4(dst_row + k, ld_global_nc_u4(src_row + k));
        }
      }
      if (t + 1 < cta_words) {
        __syncthreads();
      }
    }
    if (pass < 3 && cta_words > 0) {
      __syncthreads();
    }
  }

  if (r_begin < r_end) {
    uint4* self_out = p.output + p.dst_row_off[p.local_rank] * row_packs;
    for (int64_t r = r_begin + wid; r < r_end; r += nw) {
      const uint4* src_row = p.input + r * row_packs;
      uint4* out_row = self_out + r * row_packs;
      for (int64_t k = lid; k < row_packs; k += 32) {
        st_global_u4(out_row + k, ld_global_nc_u4(src_row + k));
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    fence_sys();
#pragma unroll
    for (int peer = 0; peer < 4; ++peer) {
      if (peer != p.local_rank) {
        st_release_sys_u32(ag_ipc_flag_ptr(p, peer, slot, blockIdx.x, p.local_rank), epoch);
      }
    }
#pragma unroll
    for (int peer = 0; peer < 4; ++peer) {
      if (peer != p.local_rank) {
        const uint32_t* sf = ag_ipc_flag_ptr(p, p.local_rank, slot, blockIdx.x, peer);
        while (epoch_pending(ld_acquire_sys_u32(sf), epoch)) {
        }
      }
    }
  }
  __syncthreads();

#pragma unroll
  for (int src = 0; src < 4; ++src) {
    if (src == p.local_rank) continue;
    const int64_t n_rows = p.src_rows[src];
    if (n_rows <= 0) continue;
    const int64_t rpc = (n_rows + gridDim.x - 1) / gridDim.x;
    const int64_t rb = static_cast<int64_t>(blockIdx.x) * rpc;
    const int64_t re = min(n_rows, rb + rpc);
    const int64_t rx_cta_words = (rpc + 31) >> 5;
    const int rx_slot = peer_slot_idx(p.local_rank, src, p.compact_slots);
    const uint32_t* pm = ag_ipc_mask_ptr(p, p.local_rank, slot, rx_slot) + static_cast<int64_t>(blockIdx.x) * rx_cta_words;
    const uint4* pd = ag_ipc_data_ptr(p, p.local_rank, slot, rx_slot);
    uint4* out_base = p.output + p.dst_row_off[src] * row_packs;
    for (int64_t t = 0; t < rx_cta_words; ++t) {
      const int64_t r_tile = rb + t * 32;
      const int64_t tile_n = max_i64(0, min_i64(32, re - r_tile));
      if (tile_n <= 0) break;
      uint32_t word = 0U;
      if (lid == 0) word = ld_relaxed_sys_u32(pm + t);
      word = __shfl_sync(0xFFFFFFFFU, word, 0);
      for (int64_t j = wid; j < tile_n; j += nw) {
        const int64_t r = r_tile + j;
        uint4* out_row = out_base + r * row_packs;
        if ((word >> j) & 1U) {
          const uint4* in_row = pd + r * stage_stride;
          for (int64_t k = lid; k < row_packs; k += 32) {
            st_global_u4(out_row + k, ld_relaxed_sys_u4(in_row + k));
          }
        } else if (lid < p.top_k) {
          uint8_t* tail_base = reinterpret_cast<uint8_t*>(out_row) + p.id_byte_off;
          int32_t* dst_ids = reinterpret_cast<int32_t*>(tail_base);
          float* dst_weights = reinterpret_cast<float*>(
              tail_base + static_cast<size_t>(p.top_k) * sizeof(int32_t));
          dst_ids[lid] = p.pad_expert_id;
          dst_weights[lid] = 0.0f;
        }
      }
    }
  }
  retire_epoch(p.epoch_state, epoch);
}

struct SparseIpcRsV3Params {
  uint64_t peer_base[4];
  uint64_t mask_offset;
  uint64_t mask_slot_bytes;
  uint64_t mask_source_stride;
  uint64_t data_offset;
  uint64_t data_slot_bytes;
  uint64_t data_source_stride_packs;
  uint32_t* epoch_state;
  const uint4* input;
  const int32_t* topk_ids;
  uint4* output;
  int64_t rank_base_row[8];
  int64_t rank_chunk_rows[8];
  int64_t row_packs;
  int top_k;
  int ep_start;
  int ep_end;
  int island_ep_base;
  int ep_per_rank;
  int local_rank;
  int local_mask_mode;
  int compact_slots;
};

__device__ __forceinline__ uint32_t* rsv3_flag_ptr(
    const SparseIpcRsV3Params& p, int target_rank, uint32_t slot, int block, int sender) {
  // Use phase=0 of the existing SparseIpcRsWorkspace flag layout!
  size_t idx = ((((static_cast<size_t>(slot) * 2 + 0) * kMaxBlocks + block) * 4) + sender) *
               kFlagStrideWords;
  return reinterpret_cast<uint32_t*>(p.peer_base[target_rank]) + idx;
}

__device__ __forceinline__ uint32_t* rsv3_mask_ptr(
    const SparseIpcRsV3Params& p, int target_rank, uint32_t slot, int source_slot) {
  return reinterpret_cast<uint32_t*>(p.peer_base[target_rank] + p.mask_offset +
                                     slot * p.mask_slot_bytes + source_slot * p.mask_source_stride);
}

__device__ __forceinline__ uint4* rsv3_data_ptr(
    const SparseIpcRsV3Params& p, int target_rank, uint32_t slot, int source_slot) {
  return reinterpret_cast<uint4*>(p.peer_base[target_rank] + p.data_offset +
                                  slot * p.data_slot_bytes) +
         static_cast<int64_t>(source_slot) * p.data_source_stride_packs;
}

__device__ __forceinline__ uint8_t local_island_active_mask(
    const int32_t* row_ids, int top_k, int island_ep_base, int ep_per_rank) {
  const int isl_end = island_ep_base + 4 * ep_per_rank;
  uint8_t m = 0U;
  for (int k = 0; k < top_k; ++k) {
    int eid = __ldg(row_ids + k);
    if (eid >= island_ep_base && eid < isl_end) {
      int owner = (eid - island_ep_base) / ep_per_rank;
      m |= static_cast<uint8_t>(1U << owner);
    }
  }
  return m;
}

__global__ void warp_sparse_pcie_ipc_rsv3_kernel(SparseIpcRsV3Params p) {
  const uint32_t epoch = enter_epoch(p.epoch_state);
  const uint32_t slot = epoch & 1U;
  const int wid = threadIdx.x >> 5;
  const int lid = threadIdx.x & 31;
  const int nw = blockDim.x >> 5;
  __shared__ uint32_t s_send_word;

#pragma unroll 1
  for (int pass = 1; pass < 4; ++pass) {
    const int dst = (p.local_rank + pass) & 3;
    const int64_t c0 = p.rank_chunk_rows[dst];
    const int64_t c1 = p.rank_chunk_rows[dst + 4];
    const int64_t tot = c0 + c1;
    if (tot <= 0) continue;
    const int64_t rpc = (tot + gridDim.x - 1) / gridDim.x;
    const int64_t rb = static_cast<int64_t>(blockIdx.x) * rpc;
    const int64_t re = min(tot, rb + rpc);
    const int64_t cta_words = (rpc + 31) >> 5;
    const int dst_slot = peer_slot_idx(dst, p.local_rank, p.compact_slots);
    uint32_t* dst_mask = rsv3_mask_ptr(p, dst, slot, dst_slot) + static_cast<int64_t>(blockIdx.x) * cta_words;
    uint4* dst_data = rsv3_data_ptr(p, dst, slot, dst_slot);
    for (int64_t t = 0; t < cta_words; ++t) {
      const int64_t r_tile = rb + t * 32;
      const int64_t tile_n = max_i64(0, min_i64(32, re - r_tile));
      if (wid == 0) {
        uint32_t act = 0U;
        if (lid < tile_n) {
          const int64_t r_out = r_tile + lid;
          const int64_t g_row = (r_out < c0)
                                    ? (p.rank_base_row[dst] + r_out)
                                    : (p.rank_base_row[dst + 4] + (r_out - c0));
          act = row_is_active_ids_ptr(p.topk_ids + g_row * p.top_k, p.top_k, p.ep_start, p.ep_end);
        }
        uint32_t word = __ballot_sync(0xFFFFFFFFU, act != 0U);
        if (lid == 0) {
          if (!p.local_mask_mode) {
            st_relaxed_sys_u32(dst_mask + t, word);
          }
          s_send_word = word;
        }
      }
      __syncthreads();
      const uint32_t word = s_send_word;
      for (int64_t j = wid; j < tile_n; j += nw) {
        if (((word >> j) & 1U) == 0U) continue;
        const int64_t r_out = r_tile + j;
        const int64_t g_row = (r_out < c0)
                                  ? (p.rank_base_row[dst] + r_out)
                                  : (p.rank_base_row[dst + 4] + (r_out - c0));
        const uint4* src_row = p.input + g_row * p.row_packs;
        uint4* dst_row = dst_data + r_out * p.row_packs;
        for (int64_t k = lid; k < p.row_packs; k += 32) {
          st_relaxed_sys_u4(dst_row + k, ld_global_nc_u4(src_row + k));
        }
      }
      if (t + 1 < cta_words) {
        __syncthreads();
      }
    }
    if (pass < 3 && cta_words > 0) {
      __syncthreads();
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    fence_sys();
#pragma unroll
    for (int peer = 0; peer < 4; ++peer) {
      if (peer != p.local_rank) {
        st_release_sys_u32(rsv3_flag_ptr(p, peer, slot, blockIdx.x, p.local_rank), epoch);
      }
    }
#pragma unroll
    for (int peer = 0; peer < 4; ++peer) {
      if (peer != p.local_rank) {
        const uint32_t* sf = rsv3_flag_ptr(p, p.local_rank, slot, blockIdx.x, peer);
        while (epoch_pending(ld_acquire_sys_u32(sf), epoch)) {
        }
      }
    }
  }
  __syncthreads();

  const int64_t my_c0 = p.rank_chunk_rows[p.local_rank];
  const int64_t my_c1 = p.rank_chunk_rows[p.local_rank + 4];
  const int64_t my_tot = my_c0 + my_c1;
  if (my_tot > 0) {
    const int64_t rpc = (my_tot + gridDim.x - 1) / gridDim.x;
    const int64_t rb = static_cast<int64_t>(blockIdx.x) * rpc;
    const int64_t re = min(my_tot, rb + rpc);
    const int64_t cta_words = (rpc + 31) >> 5;
    const uint4* peer_data[4];
    const uint32_t* peer_mask_arr[4];
#pragma unroll
    for (int src = 0; src < 4; ++src) {
      if (src == p.local_rank) {
        peer_data[src] = nullptr;
        peer_mask_arr[src] = nullptr;
      } else {
        int rx_slot = peer_slot_idx(p.local_rank, src, p.compact_slots);
        peer_data[src] = rsv3_data_ptr(p, p.local_rank, slot, rx_slot);
        peer_mask_arr[src] = rsv3_mask_ptr(p, p.local_rank, slot, rx_slot) + static_cast<int64_t>(blockIdx.x) * cta_words;
      }
    }
    for (int64_t t = 0; t < cta_words; ++t) {
      const int64_t r_tile = rb + t * 32;
      const int64_t tile_n = max_i64(0, min_i64(32, re - r_tile));
      if (tile_n <= 0) break;
      uint32_t peer_words[4] = {0U, 0U, 0U, 0U};
      if (!p.local_mask_mode) {
        uint32_t loaded = 0U;
        if (lid < 4 && lid != p.local_rank) {
          loaded = ld_relaxed_sys_u32(peer_mask_arr[lid] + t);
        }
#pragma unroll
        for (int src = 0; src < 4; ++src) {
          peer_words[src] = __shfl_sync(0xFFFFFFFFU, loaded, src);
        }
      }
      for (int64_t j = wid; j < tile_n; j += nw) {
        const int64_t r_out = r_tile + j;
        const int64_t g_row = (r_out < my_c0)
                                  ? (p.rank_base_row[p.local_rank] + r_out)
                                  : (p.rank_base_row[p.local_rank + 4] + (r_out - my_c0));
        uint32_t active_mask = 0U;
        if (lid == 0) {
          if (p.local_mask_mode) {
            active_mask = local_island_active_mask(
                p.topk_ids + g_row * p.top_k, p.top_k, p.island_ep_base, p.ep_per_rank);
          } else {
            if (row_is_active_ids_ptr(p.topk_ids + g_row * p.top_k, p.top_k, p.ep_start, p.ep_end)) {
              active_mask |= (1U << p.local_rank);
            }
#pragma unroll
            for (int src = 0; src < 4; ++src) {
              if (src != p.local_rank && ((peer_words[src] >> j) & 1U)) {
                active_mask |= (1U << src);
              }
            }
          }
        }
        active_mask = __shfl_sync(0xFFFFFFFFU, active_mask, 0);
        uint4* out_row = p.output + r_out * p.row_packs;
        if (active_mask == 0U) {
          const uint4 z = make_uint4(0U, 0U, 0U, 0U);
          for (int64_t k = lid; k < p.row_packs; k += 32) {
            st_global_u4(out_row + k, z);
          }
        } else if (__popc(active_mask) == 1) {
          const int src = __ffs(active_mask) - 1;
          const uint4* src_row = (src == p.local_rank)
                                     ? (p.input + g_row * p.row_packs)
                                     : (peer_data[src] + r_out * p.row_packs);
          for (int64_t k = lid; k < p.row_packs; k += 32) {
            uint4 v = (src == p.local_rank) ? ld_global_nc_u4(src_row + k) : ld_relaxed_sys_u4(src_row + k);
            st_global_u4(out_row + k, v);
          }
        } else {
          const uint4* self_row = p.input + g_row * p.row_packs;
          for (int64_t k = lid; k < p.row_packs; k += 32) {
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int src = 0; src < 4; ++src) {
              if (active_mask & (1U << src)) {
                uint4 v = (src == p.local_rank)
                              ? ld_global_nc_u4(self_row + k)
                              : ld_relaxed_sys_u4(peer_data[src] + r_out * p.row_packs + k);
                accum_bf16_u4(acc, v);
              }
            }
            st_global_u4(out_row + k, pack_bf16_u4(acc));
          }
        }
      }
    }
  }
  retire_epoch(p.epoch_state, epoch);
}

// ============================================================================
// 4. SM120 Phase 4:
//    - flat_sparse_pcie_ipc_rs_v4_kernel (island_mode, local_mask_mode 0-TLP,
//      32-row __ballot_sync bitpacking, 64x fewer CTA barriers, compact 3-slot IPC)
//    - intra_island_scatter_bf16_kernel (Stage 3 of 4-Way Striped Varlen Sparse RS)
//    - intra_island_gather_stripe_u8_kernel (Step A of 4-Way Striped Varlen AG)
//    - Split Dual-CE DMA SHM + CG-safe Decode DMA SHM Exchange launchers
// ============================================================================
struct SparseIpcRsV4Params {
  uint64_t peer_base[4];
  uint64_t mask_offset;
  uint64_t mask_slot_bytes;
  uint64_t mask_source_stride;
  uint64_t data_offset;
  uint64_t data_slot_bytes;
  uint64_t data_source_stride_packs;
  uint32_t* epoch_state;
  const uint4* input;
  const int32_t* topk_ids;
  uint4* output;
  int64_t rows_per_rank;
  int64_t input_rank_stride_rows;
  int64_t row_offset;
  int64_t row_packs;
  int top_k;
  int ep_start;
  int ep_end;
  int island_ep_base;
  int ep_per_rank;
  int local_rank;
  int island_mode;      // 0: both [0, 2*L), 1: isl0 only [0, L), 2: isl1 only [0, L)
  int local_mask_mode;  // 1: infer all 4 peers from local topk_ids (0 PCIe mask TLPs!)
  int compact_slots;    // 1: 3 remote peer slots; 0: 5-slot legacy layout
};

__device__ __forceinline__ int64_t v4_g_row(
    const SparseIpcRsV4Params& p, int dst, int64_t r_out) {
  if (p.island_mode == 1) {
    return static_cast<int64_t>(dst) * p.input_rank_stride_rows + p.row_offset + r_out;
  }
  if (p.island_mode == 2) {
    return static_cast<int64_t>(4 + dst) * p.input_rank_stride_rows + p.row_offset + r_out;
  }
  return canonical_g_row(dst, r_out, p.rows_per_rank, p.input_rank_stride_rows, p.row_offset);
}

__device__ __forceinline__ uint32_t* v4_flag_ptr(
    const SparseIpcRsV4Params& p, int target_rank, uint32_t slot, int block, int sender) {
  size_t idx = ((((static_cast<size_t>(slot) * 2 + 0) * kMaxBlocks + block) * 4) + sender) *
               kFlagStrideWords;
  return reinterpret_cast<uint32_t*>(p.peer_base[target_rank]) + idx;
}

__device__ __forceinline__ uint32_t* v4_mask_ptr(
    const SparseIpcRsV4Params& p, int target_rank, uint32_t slot, int source_slot) {
  return reinterpret_cast<uint32_t*>(p.peer_base[target_rank] + p.mask_offset +
                                     slot * p.mask_slot_bytes + source_slot * p.mask_source_stride);
}

__device__ __forceinline__ uint4* v4_data_ptr(
    const SparseIpcRsV4Params& p, int target_rank, uint32_t slot, int source_slot) {
  return reinterpret_cast<uint4*>(p.peer_base[target_rank] + p.data_offset +
                                  slot * p.data_slot_bytes) +
         static_cast<int64_t>(source_slot) * p.data_source_stride_packs;
}

__global__ void flat_sparse_pcie_ipc_rs_v4_kernel(SparseIpcRsV4Params p) {
  const uint32_t epoch = enter_epoch(p.epoch_state);
  const uint32_t slot = epoch & 1U;
  const int64_t total_out_rows = (p.island_mode == 0) ? (2 * p.rows_per_rank) : p.rows_per_rank;
  const int64_t rows_per_cta = (total_out_rows + gridDim.x - 1) / gridDim.x;
  const int64_t r_begin = static_cast<int64_t>(blockIdx.x) * rows_per_cta;
  const int64_t r_end = min(total_out_rows, r_begin + rows_per_cta);
  const int64_t cta_words = (rows_per_cta + 31) >> 5;

  __shared__ uint32_t s_send_word;
  __shared__ uint8_t s_reduce_mask[32];

#pragma unroll 1
  for (int pass = 1; pass < 4; ++pass) {
    const int dst = (p.local_rank + pass) & 3;
    const int dst_slot = peer_slot_idx(dst, p.local_rank, p.compact_slots);
    uint32_t* dst_mask = v4_mask_ptr(p, dst, slot, dst_slot) + static_cast<int64_t>(blockIdx.x) * cta_words;
    uint4* dst_data = v4_data_ptr(p, dst, slot, dst_slot);
    for (int64_t t = 0; t < cta_words; ++t) {
      const int64_t r_tile = r_begin + t * 32;
      const int64_t tile_n = max_i64(0, min_i64(32, r_end - r_tile));
      if (threadIdx.x < 32) {
        uint32_t act = 0U;
        if (threadIdx.x < tile_n) {
          const int64_t g_row = v4_g_row(p, dst, r_tile + threadIdx.x);
          act = row_is_active(p.topk_ids, g_row, p.top_k, p.ep_start, p.ep_end);
        }
        uint32_t word = __ballot_sync(0xFFFFFFFFU, act != 0U);
        if (threadIdx.x == 0) {
          if (!p.local_mask_mode) {
            st_relaxed_sys_u32(dst_mask + t, word);
          }
          s_send_word = word;
        }
      }
      __syncthreads();
      uint32_t rem = s_send_word;
      while (rem != 0U) {
        const int bit = __ffs(rem) - 1;
        rem &= (rem - 1U);
        const int64_t r_out = r_tile + bit;
        const int64_t g_row = v4_g_row(p, dst, r_out);
        const uint4* src_row = p.input + g_row * p.row_packs;
        uint4* dst_row = dst_data + r_out * p.row_packs;
        for (int64_t k = threadIdx.x; k < p.row_packs; k += blockDim.x) {
          st_relaxed_sys_u4(dst_row + k, ld_global_nc_u4(src_row + k));
        }
      }
      if (t + 1 < cta_words) {
        __syncthreads();
      }
    }
    if (pass < 3 && cta_words > 0) {
      __syncthreads();
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    fence_sys();
#pragma unroll
    for (int peer = 0; peer < 4; ++peer) {
      if (peer != p.local_rank) {
        st_release_sys_u32(v4_flag_ptr(p, peer, slot, blockIdx.x, p.local_rank), epoch);
      }
    }
#pragma unroll
    for (int peer = 0; peer < 4; ++peer) {
      if (peer != p.local_rank) {
        const uint32_t* sf = v4_flag_ptr(p, p.local_rank, slot, blockIdx.x, peer);
        while (epoch_pending(ld_acquire_sys_u32(sf), epoch)) {
        }
      }
    }
  }
  __syncthreads();

  const uint4* peer_data[4];
  const uint32_t* peer_mask_arr[4];
#pragma unroll
  for (int src = 0; src < 4; ++src) {
    if (src == p.local_rank) {
      peer_data[src] = nullptr;
      peer_mask_arr[src] = nullptr;
    } else {
      int rx_slot = peer_slot_idx(p.local_rank, src, p.compact_slots);
      peer_data[src] = v4_data_ptr(p, p.local_rank, slot, rx_slot);
      peer_mask_arr[src] = v4_mask_ptr(p, p.local_rank, slot, rx_slot) + static_cast<int64_t>(blockIdx.x) * cta_words;
    }
  }

  for (int64_t t = 0; t < cta_words; ++t) {
    const int64_t r_tile = r_begin + t * 32;
    const int64_t tile_n = max_i64(0, min_i64(32, r_end - r_tile));
    if (tile_n <= 0) break;
    if (threadIdx.x < 32) {
      if (p.local_mask_mode) {
        if (threadIdx.x < tile_n) {
          const int64_t g_row = v4_g_row(p, p.local_rank, r_tile + threadIdx.x);
          s_reduce_mask[threadIdx.x] = local_island_active_mask(
              p.topk_ids + g_row * p.top_k, p.top_k, p.island_ep_base, p.ep_per_rank);
        }
      } else {
        uint32_t loaded = 0U;
        if (threadIdx.x < 4 && static_cast<int>(threadIdx.x) != p.local_rank) {
          loaded = ld_relaxed_sys_u32(peer_mask_arr[threadIdx.x] + t);
        }
        uint32_t pw0 = __shfl_sync(0xFFFFFFFFU, loaded, 0);
        uint32_t pw1 = __shfl_sync(0xFFFFFFFFU, loaded, 1);
        uint32_t pw2 = __shfl_sync(0xFFFFFFFFU, loaded, 2);
        uint32_t pw3 = __shfl_sync(0xFFFFFFFFU, loaded, 3);
        if (threadIdx.x < tile_n) {
          const int64_t g_row = v4_g_row(p, p.local_rank, r_tile + threadIdx.x);
          uint8_t m = 0U;
          if (row_is_active(p.topk_ids, g_row, p.top_k, p.ep_start, p.ep_end)) {
            m |= static_cast<uint8_t>(1U << p.local_rank);
          }
          if (p.local_rank != 0 && ((pw0 >> threadIdx.x) & 1U)) m |= 1U;
          if (p.local_rank != 1 && ((pw1 >> threadIdx.x) & 1U)) m |= 2U;
          if (p.local_rank != 2 && ((pw2 >> threadIdx.x) & 1U)) m |= 4U;
          if (p.local_rank != 3 && ((pw3 >> threadIdx.x) & 1U)) m |= 8U;
          s_reduce_mask[threadIdx.x] = m;
        }
      }
    }
    __syncthreads();

    for (int j = 0; j < tile_n; ++j) {
      const int64_t r_out = r_tile + j;
      const int64_t g_row = v4_g_row(p, p.local_rank, r_out);
      const uint32_t active_mask = static_cast<uint32_t>(s_reduce_mask[j]);
      uint4* out_row = p.output + r_out * p.row_packs;
      if (active_mask == 0U) {
        const uint4 z = make_uint4(0U, 0U, 0U, 0U);
        for (int64_t k = threadIdx.x; k < p.row_packs; k += blockDim.x) {
          st_global_u4(out_row + k, z);
        }
      } else if (__popc(active_mask) == 1) {
        const int src = __ffs(active_mask) - 1;
        const uint4* src_row = (src == p.local_rank)
                                   ? (p.input + g_row * p.row_packs)
                                   : (peer_data[src] + r_out * p.row_packs);
        for (int64_t k = threadIdx.x; k < p.row_packs; k += blockDim.x) {
          uint4 v = (src == p.local_rank) ? ld_global_nc_u4(src_row + k) : ld_relaxed_sys_u4(src_row + k);
          st_global_u4(out_row + k, v);
        }
      } else {
        const uint4* self_row = p.input + g_row * p.row_packs;
        for (int64_t k = threadIdx.x; k < p.row_packs; k += blockDim.x) {
          float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int src = 0; src < 4; ++src) {
            if (active_mask & (1U << src)) {
              uint4 v = (src == p.local_rank)
                            ? ld_global_nc_u4(self_row + k)
                            : ld_relaxed_sys_u4(peer_data[src] + r_out * p.row_packs + k);
              accum_bf16_u4(acc, v);
            }
          }
          st_global_u4(out_row + k, pack_bf16_u4(acc));
        }
      }
    }
    if (t + 1 < cta_words) {
      __syncthreads();
    }
  }

  retire_epoch(p.epoch_state, epoch);
}

// Stage 3 of 4-Way Striped Varlen Sparse RS: redistribute final stripes to owning ranks on island.
// Reuses IntraNumaSparseIpcWorkspace IPC memory & epoch_state (0 B extra VRAM!).
struct IntraIslandStripeRedistParams {
  uint64_t peer_base[4];
  uint64_t data_offset;
  uint64_t data_slot_bytes;
  uint64_t data_source_stride_packs;
  uint32_t* epoch_state;
  const uint4* input;
  const uint4* peer_add_input;  // optional fused BF16 add source (rx_sc) for scatter
  uint4* output;
  int64_t stripe_base[4];
  int64_t stripe_rows[4];
  int64_t isl_rank_off[5];
  int64_t row_packs;
  int64_t stage_row_packs;
  int local_rank;
  int compact_slots;
  int flag_phase_stride;  // 2 for RS workspace (has 2 phases/slot), 1 for AG workspace
};

__device__ __forceinline__ uint32_t* redist_flag_ptr(
    const IntraIslandStripeRedistParams& p, int target_rank, uint32_t slot, int block, int sender) {
  size_t idx = ((((static_cast<size_t>(slot) * p.flag_phase_stride + 0) * kMaxBlocks + block) * 4) + sender) *
               kFlagStrideWords;
  return reinterpret_cast<uint32_t*>(p.peer_base[target_rank]) + idx;
}

__device__ __forceinline__ uint4* redist_data_ptr(
    const IntraIslandStripeRedistParams& p, int target_rank, uint32_t slot, int source_slot) {
  return reinterpret_cast<uint4*>(p.peer_base[target_rank] + p.data_offset +
                                  slot * p.data_slot_bytes) +
         static_cast<int64_t>(source_slot) * p.data_source_stride_packs;
}

__global__ void intra_island_scatter_bf16_kernel(IntraIslandStripeRedistParams p) {
  const uint32_t epoch = enter_epoch(p.epoch_state);
  const uint32_t slot = epoch & 1U;
  const int wid = threadIdx.x >> 5;
  const int lid = threadIdx.x & 31;
  const int nw = blockDim.x >> 5;
  const int self = p.local_rank;
  const int64_t my_base = p.stripe_base[self];
  const int64_t my_rows = p.stripe_rows[self];

  // Push stripe rows owned by remote island peers into their IPC staging buffers; copy own rows directly.
#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int dst = (self + pass) & 3;
    const int64_t ov_lo = max_i64(my_base, p.isl_rank_off[dst]);
    const int64_t ov_hi = min_i64(my_base + my_rows, p.isl_rank_off[dst + 1]);
    const int64_t ov_len = ov_hi - ov_lo;
    if (ov_len <= 0) continue;
    const int64_t rpc = (ov_len + gridDim.x - 1) / gridDim.x;
    const int64_t rb = static_cast<int64_t>(blockIdx.x) * rpc;
    const int64_t re = min_i64(ov_len, rb + rpc);
    if (dst == self) {
      if (p.peer_add_input != nullptr) {
        for (int64_t idx = rb + wid; idx < re; idx += nw) {
          const int64_t isl_row = ov_lo + idx;
          const int64_t in_k = isl_row - my_base;
          const uint4* src_row = p.input + in_k * p.row_packs;
          const uint4* add_row = p.peer_add_input + in_k * p.row_packs;
          uint4* out_row = p.output + (isl_row - p.isl_rank_off[self]) * p.row_packs;
          for (int64_t k = lid; k < p.row_packs; k += 32) {
            st_global_u4(out_row + k, add_bf16_u4_fp32(ld_global_nc_u4(src_row + k), ld_global_nc_u4(add_row + k)));
          }
        }
      } else {
        for (int64_t idx = rb + wid; idx < re; idx += nw) {
          const int64_t isl_row = ov_lo + idx;
          const uint4* src_row = p.input + (isl_row - my_base) * p.row_packs;
          uint4* out_row = p.output + (isl_row - p.isl_rank_off[self]) * p.row_packs;
          for (int64_t k = lid; k < p.row_packs; k += 32) {
            st_global_u4(out_row + k, ld_global_nc_u4(src_row + k));
          }
        }
      }
    } else {
      uint4* dst_data = redist_data_ptr(p, dst, slot, peer_slot_idx(dst, self, p.compact_slots));
      if (p.peer_add_input != nullptr) {
        for (int64_t idx = rb + wid; idx < re; idx += nw) {
          const int64_t isl_row = ov_lo + idx;
          const int64_t in_k = isl_row - my_base;
          const uint4* src_row = p.input + in_k * p.row_packs;
          const uint4* add_row = p.peer_add_input + in_k * p.row_packs;
          uint4* dst_row = dst_data + in_k * p.stage_row_packs;
          for (int64_t k = lid; k < p.row_packs; k += 32) {
            st_relaxed_sys_u4(dst_row + k, add_bf16_u4_fp32(ld_global_nc_u4(src_row + k), ld_global_nc_u4(add_row + k)));
          }
        }
      } else {
        for (int64_t idx = rb + wid; idx < re; idx += nw) {
          const int64_t isl_row = ov_lo + idx;
          const int64_t in_k = isl_row - my_base;
          const uint4* src_row = p.input + in_k * p.row_packs;
          uint4* dst_row = dst_data + in_k * p.stage_row_packs;
          for (int64_t k = lid; k < p.row_packs; k += 32) {
            st_relaxed_sys_u4(dst_row + k, ld_global_nc_u4(src_row + k));
          }
        }
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    fence_sys();
#pragma unroll
    for (int peer = 0; peer < 4; ++peer) {
      if (peer != self) {
        st_release_sys_u32(redist_flag_ptr(p, peer, slot, blockIdx.x, self), epoch);
      }
    }
#pragma unroll
    for (int peer = 0; peer < 4; ++peer) {
      if (peer != self) {
        const uint32_t* sf = redist_flag_ptr(p, self, slot, blockIdx.x, peer);
        while (epoch_pending(ld_acquire_sys_u32(sf), epoch)) {
        }
      }
    }
  }
  __syncthreads();

  // Pull stripes from remote peers matching exact same CTA (ov_lo, ov_hi) partition.
#pragma unroll
  for (int src = 0; src < 4; ++src) {
    if (src == self) continue;
    const int64_t ov_lo = max_i64(p.stripe_base[src], p.isl_rank_off[self]);
    const int64_t ov_hi = min_i64(p.stripe_base[src] + p.stripe_rows[src], p.isl_rank_off[self + 1]);
    const int64_t ov_len = ov_hi - ov_lo;
    if (ov_len <= 0) continue;
    const int64_t rpc = (ov_len + gridDim.x - 1) / gridDim.x;
    const int64_t rb = static_cast<int64_t>(blockIdx.x) * rpc;
    const int64_t re = min_i64(ov_len, rb + rpc);
    const uint4* src_data = redist_data_ptr(p, self, slot, peer_slot_idx(self, src, p.compact_slots));
    for (int64_t idx = rb + wid; idx < re; idx += nw) {
      const int64_t isl_row = ov_lo + idx;
      const int64_t in_k = isl_row - p.stripe_base[src];
      const uint4* in_row = src_data + in_k * p.stage_row_packs;
      uint4* out_row = p.output + (isl_row - p.isl_rank_off[self]) * p.row_packs;
      for (int64_t k = lid; k < p.row_packs; k += 32) {
        st_global_u4(out_row + k, ld_relaxed_sys_u4(in_row + k));
      }
    }
  }
  retire_epoch(p.epoch_state, epoch);
}

// Step A of 4-Way Striped Varlen AG: gather each rank's input rows into equal stripe owners on island.
// Reuses IntraNumaSparseIpcAgWorkspace IPC memory & epoch_state (0 B extra VRAM!).
__global__ void intra_island_gather_stripe_u8_kernel(IntraIslandStripeRedistParams p) {
  const uint32_t epoch = enter_epoch(p.epoch_state);
  const uint32_t slot = epoch & 1U;
  const int wid = threadIdx.x >> 5;
  const int lid = threadIdx.x & 31;
  const int nw = blockDim.x >> 5;
  const int self = p.local_rank;
  const int64_t my_lo = p.isl_rank_off[self];
  const int64_t my_hi = p.isl_rank_off[self + 1];

#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int dst = (self + pass) & 3;
    const int64_t ov_lo = max_i64(my_lo, p.stripe_base[dst]);
    const int64_t ov_hi = min_i64(my_hi, p.stripe_base[dst] + p.stripe_rows[dst]);
    const int64_t ov_len = ov_hi - ov_lo;
    if (ov_len <= 0) continue;
    const int64_t rpc = (ov_len + gridDim.x - 1) / gridDim.x;
    const int64_t rb = static_cast<int64_t>(blockIdx.x) * rpc;
    const int64_t re = min_i64(ov_len, rb + rpc);
    if (dst == self) {
      for (int64_t idx = rb + wid; idx < re; idx += nw) {
        const int64_t isl_row = ov_lo + idx;
        const uint4* src_row = p.input + (isl_row - my_lo) * p.row_packs;
        uint4* out_row = p.output + (isl_row - p.stripe_base[self]) * p.row_packs;
        for (int64_t k = lid; k < p.row_packs; k += 32) {
          st_global_u4(out_row + k, ld_global_nc_u4(src_row + k));
        }
      }
    } else {
      uint4* dst_data = redist_data_ptr(p, dst, slot, peer_slot_idx(dst, self, p.compact_slots));
      for (int64_t idx = rb + wid; idx < re; idx += nw) {
        const int64_t isl_row = ov_lo + idx;
        const int64_t out_k = isl_row - p.stripe_base[dst];
        const uint4* src_row = p.input + (isl_row - my_lo) * p.row_packs;
        uint4* dst_row = dst_data + out_k * p.stage_row_packs;
        for (int64_t k = lid; k < p.row_packs; k += 32) {
          st_relaxed_sys_u4(dst_row + k, ld_global_nc_u4(src_row + k));
        }
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    fence_sys();
#pragma unroll
    for (int peer = 0; peer < 4; ++peer) {
      if (peer != self) {
        st_release_sys_u32(redist_flag_ptr(p, peer, slot, blockIdx.x, self), epoch);
      }
    }
#pragma unroll
    for (int peer = 0; peer < 4; ++peer) {
      if (peer != self) {
        const uint32_t* sf = redist_flag_ptr(p, self, slot, blockIdx.x, peer);
        while (epoch_pending(ld_acquire_sys_u32(sf), epoch)) {
        }
      }
    }
  }
  __syncthreads();

#pragma unroll
  for (int src = 0; src < 4; ++src) {
    if (src == self) continue;
    const int64_t ov_lo = max_i64(p.isl_rank_off[src], p.stripe_base[self]);
    const int64_t ov_hi = min_i64(p.isl_rank_off[src + 1], p.stripe_base[self] + p.stripe_rows[self]);
    const int64_t ov_len = ov_hi - ov_lo;
    if (ov_len <= 0) continue;
    const int64_t rpc = (ov_len + gridDim.x - 1) / gridDim.x;
    const int64_t rb = static_cast<int64_t>(blockIdx.x) * rpc;
    const int64_t re = min_i64(ov_len, rb + rpc);
    const uint4* src_data = redist_data_ptr(p, self, slot, peer_slot_idx(self, src, p.compact_slots));
    for (int64_t idx = rb + wid; idx < re; idx += nw) {
      const int64_t isl_row = ov_lo + idx;
      const int64_t out_k = isl_row - p.stripe_base[self];
      const uint4* in_row = src_data + out_k * p.stage_row_packs;
      uint4* out_row = p.output + out_k * p.row_packs;
      for (int64_t k = lid; k < p.row_packs; k += 32) {
        st_global_u4(out_row + k, ld_relaxed_sys_u4(in_row + k));
      }
    }
  }
  retire_epoch(p.epoch_state, epoch);
}

void launch_shm_nreal_ag(
    int64_t tx_dev, int64_t rx_dev, int64_t data_offset, int64_t slot_bytes,
    torch::Tensor epoch_state, torch::Tensor inp, torch::Tensor peer_out,
    c10::optional<torch::Tensor> n_real_ptr,
    c10::optional<torch::Tensor> peer_n_real_out,
    int64_t rows_self_max, int64_t rows_peer_max, int64_t row_bytes,
    int64_t id_byte_off, int top_k, int pad_expert_id, int blocks, int threads) {
  TORCH_CHECK(inp.is_cuda() && peer_out.is_cuda() && inp.is_contiguous() && peer_out.is_contiguous(),
              "SHM n_real AG requires contiguous CUDA tensors");
  TORCH_CHECK(row_bytes % 16 == 0, "row_bytes must be 16B aligned");
  TORCH_CHECK(top_k >= 0 && id_byte_off >= 0 && id_byte_off + static_cast<int64_t>(top_k) * 8 <= row_bytes,
              "SHM n_real AG topk_ids/weights tail exceeds row_bytes");
  TORCH_CHECK(blocks >= 1 && blocks <= kMaxBlocks, "blocks out of range");
  TORCH_CHECK(rows_self_max * row_bytes <= slot_bytes && rows_peer_max * row_bytes <= slot_bytes,
              "SHM n_real AG exceeds slot_bytes");
  ShmNrealAgParams p{};
  p.tx_base = static_cast<uint64_t>(tx_dev);
  p.rx_base = static_cast<uint64_t>(rx_dev);
  p.data_offset = static_cast<uint64_t>(data_offset);
  p.slot_bytes = static_cast<uint64_t>(slot_bytes);
  p.epoch_state = reinterpret_cast<uint32_t*>(epoch_state.data_ptr());
  p.input = reinterpret_cast<const uint4*>(inp.data_ptr());
  p.output = reinterpret_cast<uint4*>(peer_out.data_ptr());
  p.n_real_ptr = n_real_ptr.has_value() ? n_real_ptr->data_ptr<int32_t>() : nullptr;
  p.peer_n_real_out = peer_n_real_out.has_value() ? peer_n_real_out->data_ptr<int32_t>() : nullptr;
  p.rows_self_max = rows_self_max;
  p.rows_peer_max = rows_peer_max;
  p.row_packs = row_bytes / 16;
  p.id_byte_off = id_byte_off;
  p.top_k = top_k;
  p.pad_expert_id = pad_expert_id;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  shm_pair_nreal_ag_kernel<<<blocks, threads, 0, stream>>>(p);
  check_cuda(cudaGetLastError(), "shm_pair_nreal_ag_kernel");
}

void launch_shm_pair_ag_nreal(
    int64_t tx_dev, int64_t rx_dev, int64_t data_offset, int64_t slot_bytes,
    torch::Tensor epoch_state, torch::Tensor inp, torch::Tensor out,
    c10::optional<torch::Tensor> n_real_ptr,
    c10::optional<torch::Tensor> peer_n_real_out,
    int64_t rows, int64_t row_bytes, int64_t id_byte_off, int top_k, int pad_expert_id,
    int island_idx, int blocks, int threads) {
  TORCH_CHECK(inp.is_cuda() && out.is_cuda() && inp.is_contiguous() && out.is_contiguous(),
              "SHM pair AG n_real requires contiguous CUDA tensors");
  TORCH_CHECK(row_bytes % 16 == 0, "row_bytes must be 16B aligned");
  TORCH_CHECK(top_k >= 0 && id_byte_off >= 0 && id_byte_off + static_cast<int64_t>(top_k) * 8 <= row_bytes,
              "SHM pair AG n_real topk_ids/weights tail exceeds row_bytes");
  TORCH_CHECK(island_idx == 0 || island_idx == 1, "island_idx must be 0 or 1");
  TORCH_CHECK(blocks >= 1 && blocks <= kMaxBlocks, "blocks out of range");
  TORCH_CHECK(rows * row_bytes <= slot_bytes, "SHM pair AG n_real exceeds slot_bytes");
  TORCH_CHECK(inp.numel() * inp.element_size() == rows * row_bytes &&
                  out.numel() * out.element_size() == 2 * rows * row_bytes,
              "SHM pair AG n_real shape mismatch");
  ShmPairAgNrealFullParams p{};
  p.tx_base = static_cast<uint64_t>(tx_dev);
  p.rx_base = static_cast<uint64_t>(rx_dev);
  p.data_offset = static_cast<uint64_t>(data_offset);
  p.slot_bytes = static_cast<uint64_t>(slot_bytes);
  p.epoch_state = reinterpret_cast<uint32_t*>(epoch_state.data_ptr());
  p.input = reinterpret_cast<const uint4*>(inp.data_ptr());
  p.output = reinterpret_cast<uint4*>(out.data_ptr());
  p.n_real_ptr = n_real_ptr.has_value() ? n_real_ptr->data_ptr<int32_t>() : nullptr;
  p.peer_n_real_out = peer_n_real_out.has_value() ? peer_n_real_out->data_ptr<int32_t>() : nullptr;
  p.rows = rows;
  p.row_packs = row_bytes / 16;
  p.id_byte_off = id_byte_off;
  p.top_k = top_k;
  p.pad_expert_id = pad_expert_id;
  p.island_idx = island_idx;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  shm_pair_ag_nreal_full_kernel<<<blocks, threads, 0, stream>>>(p);
  check_cuda(cudaGetLastError(), "shm_pair_ag_nreal_full_kernel");
}

void launch_shm_pair_rs_nreal(
    int64_t tx_dev, int64_t rx_dev, int64_t data_offset, int64_t slot_bytes,
    torch::Tensor epoch_state, torch::Tensor inp, torch::Tensor out,
    c10::optional<torch::Tensor> n_real_self_ptr,
    c10::optional<torch::Tensor> n_real_peer_ptr,
    int64_t rows, int64_t row_bytes, int island_idx, int exchange_only, int blocks, int threads) {
  TORCH_CHECK(inp.is_cuda() && out.is_cuda() && inp.is_contiguous() && out.is_contiguous(),
              "SHM pair RS n_real requires contiguous CUDA tensors");
  TORCH_CHECK(inp.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16,
              "SHM pair RS n_real requires bfloat16 tensors");
  TORCH_CHECK(row_bytes % 16 == 0, "row_bytes must be 16B aligned");
  TORCH_CHECK(island_idx == 0 || island_idx == 1, "island_idx must be 0 or 1");
  TORCH_CHECK(blocks >= 1 && blocks <= kMaxBlocks, "blocks out of range");
  TORCH_CHECK(rows * row_bytes <= slot_bytes, "SHM pair RS n_real exceeds slot_bytes");
  TORCH_CHECK(out.numel() * out.element_size() == rows * row_bytes, "SHM pair RS n_real output mismatch");
  TORCH_CHECK(inp.numel() * inp.element_size() == (exchange_only ? 1 : 2) * rows * row_bytes,
              "SHM pair RS n_real input mismatch");
  ShmPairRsNrealParams p{};
  p.tx_base = static_cast<uint64_t>(tx_dev);
  p.rx_base = static_cast<uint64_t>(rx_dev);
  p.data_offset = static_cast<uint64_t>(data_offset);
  p.slot_bytes = static_cast<uint64_t>(slot_bytes);
  p.epoch_state = reinterpret_cast<uint32_t*>(epoch_state.data_ptr());
  p.input = reinterpret_cast<const uint4*>(inp.data_ptr());
  p.output = reinterpret_cast<uint4*>(out.data_ptr());
  p.n_real_self_ptr = n_real_self_ptr.has_value() ? n_real_self_ptr->data_ptr<int32_t>() : nullptr;
  p.n_real_peer_ptr = n_real_peer_ptr.has_value() ? n_real_peer_ptr->data_ptr<int32_t>() : nullptr;
  p.rows = rows;
  p.row_packs = row_bytes / 16;
  p.island_idx = island_idx;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  if (exchange_only) {
    shm_pair_rs_exchange_nreal_kernel<<<blocks, threads, 0, stream>>>(p);
    check_cuda(cudaGetLastError(), "shm_pair_rs_exchange_nreal_kernel");
  } else {
    shm_pair_rs_nreal_kernel<<<blocks, threads, 0, stream>>>(p);
    check_cuda(cudaGetLastError(), "shm_pair_rs_nreal_kernel");
  }
}

void launch_shm_dma_d2h(
    int64_t tx_host, int64_t data_offset, int64_t slot_bytes,
    torch::Tensor src, int64_t src_byte_offset, int64_t nbytes, int slot) {
  TORCH_CHECK(nbytes >= 0 && nbytes <= slot_bytes, "DMA D2H exceeds slot_bytes");
  if (nbytes <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  void* tx_h = reinterpret_cast<void*>(tx_host + data_offset + slot * slot_bytes);
  const uint8_t* src_b = reinterpret_cast<const uint8_t*>(src.data_ptr()) + src_byte_offset;
  check_cuda(cudaMemcpyAsync(tx_h, src_b, static_cast<size_t>(nbytes),
                             cudaMemcpyDeviceToHost, stream), "SHM DMA D2H");
}

void launch_shm_dma_barrier(
    int64_t tx_dev, int64_t rx_dev, torch::Tensor epoch_state) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  shm_pair_dma_barrier_kernel<<<1, 32, 0, stream>>>(
      static_cast<uint64_t>(tx_dev), static_cast<uint64_t>(rx_dev),
      reinterpret_cast<uint32_t*>(epoch_state.data_ptr()));
  check_cuda(cudaGetLastError(), "shm_pair_dma_barrier_kernel");
}

void launch_shm_dma_h2d(
    int64_t rx_host, int64_t data_offset, int64_t slot_bytes,
    torch::Tensor dst, int64_t nbytes, int slot) {
  TORCH_CHECK(nbytes >= 0 && nbytes <= slot_bytes, "DMA H2D exceeds slot_bytes");
  if (nbytes <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const void* rx_h = reinterpret_cast<const void*>(rx_host + data_offset + slot * slot_bytes);
  check_cuda(cudaMemcpyAsync(dst.data_ptr(), rx_h, static_cast<size_t>(nbytes),
                             cudaMemcpyHostToDevice, stream), "SHM DMA H2D");
}

void launch_shm_dma_h2d_add_bf16(
    int64_t rx_host, int64_t data_offset, int64_t slot_bytes,
    torch::Tensor in_self, int64_t self_byte_offset,
    torch::Tensor rx_scratch, torch::Tensor out, int64_t nbytes, int slot) {
  TORCH_CHECK(nbytes >= 0 && nbytes <= slot_bytes && nbytes % 16 == 0,
              "DMA H2D add invalid nbytes");
  if (nbytes <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const void* rx_h = reinterpret_cast<const void*>(rx_host + data_offset + slot * slot_bytes);
  check_cuda(cudaMemcpyAsync(rx_scratch.data_ptr(), rx_h, static_cast<size_t>(nbytes),
                             cudaMemcpyHostToDevice, stream), "SHM DMA RS H2D");
  const uint8_t* self_b = reinterpret_cast<const uint8_t*>(in_self.data_ptr()) + self_byte_offset;
  int64_t n_packs = nbytes / 16;
  int add_blocks = static_cast<int>(min_i64(64, max_i64(8, (n_packs + 255) / 256)));
  bf16_add_u4_kernel<<<add_blocks, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(self_b),
      reinterpret_cast<const uint4*>(rx_scratch.data_ptr()),
      reinterpret_cast<uint4*>(out.data_ptr()),
      n_packs);
  check_cuda(cudaGetLastError(), "bf16_add_u4_kernel");
}

void launch_shm_cg_dma_rs_exchange(
    int64_t tx_host, int64_t rx_host, int64_t tx_dev, int64_t rx_dev,
    int64_t data_offset, int64_t slot_bytes,
    torch::Tensor epoch_state, torch::Tensor peer_in, torch::Tensor rx_scratch,
    int64_t nbytes) {
  TORCH_CHECK(nbytes >= 0 && nbytes <= slot_bytes, "CG DMA RS exceeds slot_bytes");
  if (nbytes <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  // Fixed slot=0 with pre-H2D and post-H2D device-epoch barriers -> 100% CUDA-Graph replay-safe
  // across any number of layers (even or odd) with zero host-side slot desync!
  void* tx_h = reinterpret_cast<void*>(tx_host + data_offset);
  const void* rx_h = reinterpret_cast<const void*>(rx_host + data_offset);
  check_cuda(cudaMemcpyAsync(tx_h, peer_in.data_ptr(), static_cast<size_t>(nbytes),
                             cudaMemcpyDeviceToHost, stream), "CG DMA RS D2H");
  shm_pair_dma_barrier_kernel<<<1, 32, 0, stream>>>(
      static_cast<uint64_t>(tx_dev), static_cast<uint64_t>(rx_dev),
      reinterpret_cast<uint32_t*>(epoch_state.data_ptr()));
  check_cuda(cudaGetLastError(), "shm_pair_dma_barrier_kernel(CG-RS-1)");
  check_cuda(cudaMemcpyAsync(rx_scratch.data_ptr(), rx_h, static_cast<size_t>(nbytes),
                             cudaMemcpyHostToDevice, stream), "CG DMA RS H2D");
  shm_pair_dma_barrier_kernel<<<1, 32, 0, stream>>>(
      static_cast<uint64_t>(tx_dev), static_cast<uint64_t>(rx_dev),
      reinterpret_cast<uint32_t*>(epoch_state.data_ptr()));
  check_cuda(cudaGetLastError(), "shm_pair_dma_barrier_kernel(CG-RS-ack)");
}

void launch_bf16_add_u4(
    torch::Tensor a, torch::Tensor b, torch::Tensor out, int64_t nbytes) {
  TORCH_CHECK(nbytes >= 0 && nbytes % 16 == 0, "bf16_add_u4 nbytes must be 16B aligned");
  if (nbytes <= 0) return;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  int64_t n_packs = nbytes / 16;
  int add_blocks = static_cast<int>(min_i64(64, max_i64(8, (n_packs + 255) / 256)));
  bf16_add_u4_kernel<<<add_blocks, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(a.data_ptr()),
      reinterpret_cast<const uint4*>(b.data_ptr()),
      reinterpret_cast<uint4*>(out.data_ptr()),
      n_packs);
  check_cuda(cudaGetLastError(), "bf16_add_u4_kernel");
}

void launch_shm_dma_ag_varlen(
    int64_t tx_host, int64_t rx_host, int64_t tx_dev, int64_t rx_dev,
    int64_t data_offset, int64_t slot_bytes,
    torch::Tensor epoch_state, torch::Tensor inp, torch::Tensor peer_out,
    int64_t bytes_self, int64_t bytes_peer, int slot) {
  TORCH_CHECK(bytes_self <= slot_bytes && bytes_peer <= slot_bytes, "DMA AG exceeds slot_bytes");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  void* tx_h = reinterpret_cast<void*>(tx_host + data_offset + slot * slot_bytes);
  const void* rx_h = reinterpret_cast<const void*>(rx_host + data_offset + slot * slot_bytes);
  if (bytes_self > 0) {
    check_cuda(cudaMemcpyAsync(tx_h, inp.data_ptr(), static_cast<size_t>(bytes_self),
                               cudaMemcpyDeviceToHost, stream), "SHM DMA AG D2H");
  }
  shm_pair_dma_barrier_kernel<<<1, 32, 0, stream>>>(
      static_cast<uint64_t>(tx_dev), static_cast<uint64_t>(rx_dev),
      reinterpret_cast<uint32_t*>(epoch_state.data_ptr()));
  check_cuda(cudaGetLastError(), "shm_pair_dma_barrier_kernel(AG)");
  if (bytes_peer > 0) {
    check_cuda(cudaMemcpyAsync(peer_out.data_ptr(), rx_h, static_cast<size_t>(bytes_peer),
                               cudaMemcpyHostToDevice, stream), "SHM DMA AG H2D");
  }
}

void launch_shm_dma_rs_varlen(
    int64_t tx_host, int64_t rx_host, int64_t tx_dev, int64_t rx_dev,
    int64_t data_offset, int64_t slot_bytes,
    torch::Tensor epoch_state, torch::Tensor pair_in, torch::Tensor out,
    torch::Tensor rx_scratch,
    int64_t rows_self, int64_t rows_peer, int64_t row_bytes, int island_idx, int slot) {
  TORCH_CHECK(rows_self * row_bytes <= slot_bytes && rows_peer * row_bytes <= slot_bytes,
              "DMA RS exceeds slot_bytes");
  TORCH_CHECK(row_bytes % 16 == 0, "DMA RS row_bytes must be 16B aligned");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const int64_t rows_isl0 = (island_idx == 0) ? rows_self : rows_peer;
  const int64_t self_byte_off = (island_idx == 0) ? 0 : (rows_isl0 * row_bytes);
  const int64_t peer_byte_off = (island_idx == 0) ? (rows_isl0 * row_bytes) : 0;
  const uint8_t* in_b = reinterpret_cast<const uint8_t*>(pair_in.data_ptr());
  void* tx_h = reinterpret_cast<void*>(tx_host + data_offset + slot * slot_bytes);
  const void* rx_h = reinterpret_cast<const void*>(rx_host + data_offset + slot * slot_bytes);
  if (rows_peer > 0) {
    check_cuda(cudaMemcpyAsync(tx_h, in_b + peer_byte_off, static_cast<size_t>(rows_peer * row_bytes),
                               cudaMemcpyDeviceToHost, stream), "SHM DMA RS D2H");
  }
  shm_pair_dma_barrier_kernel<<<1, 32, 0, stream>>>(
      static_cast<uint64_t>(tx_dev), static_cast<uint64_t>(rx_dev),
      reinterpret_cast<uint32_t*>(epoch_state.data_ptr()));
  check_cuda(cudaGetLastError(), "shm_pair_dma_barrier_kernel(RS)");
  if (rows_self > 0) {
    check_cuda(cudaMemcpyAsync(rx_scratch.data_ptr(), rx_h, static_cast<size_t>(rows_self * row_bytes),
                               cudaMemcpyHostToDevice, stream), "SHM DMA RS H2D");
    int64_t n_packs = (rows_self * row_bytes) / 16;
    bf16_add_u4_kernel<<<32, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(in_b + self_byte_off),
        reinterpret_cast<const uint4*>(rx_scratch.data_ptr()),
        reinterpret_cast<uint4*>(out.data_ptr()),
        n_packs);
    check_cuda(cudaGetLastError(), "bf16_add_u4_kernel");
  }
}

void launch_warp_sparse_ipc_ag_half(
    const std::vector<int64_t>& peer_bases,
    int64_t mask_offset, int64_t mask_slot_bytes, int64_t mask_source_stride,
    int64_t data_offset, int64_t data_slot_bytes, int64_t data_source_stride_packs,
    torch::Tensor epoch_state, torch::Tensor inp, torch::Tensor out,
    const std::vector<int64_t>& src_rows, const std::vector<int64_t>& dst_row_off,
    int64_t row_bytes, int64_t stage_row_packs, int64_t id_byte_off, int top_k,
    int island_ep_base, int ep_per_rank, int pad_expert_id,
    int local_rank, int compact_slots, int blocks, int threads) {
  TORCH_CHECK(peer_bases.size() == 4 && src_rows.size() == 4 && dst_row_off.size() == 4,
              "Exactly 4 intra-NUMA peers required for sparse IPC AG");
  TORCH_CHECK(row_bytes % 16 == 0 && (row_bytes / 16) <= stage_row_packs, "Invalid row_bytes/stage_row_packs");
  TORCH_CHECK(top_k >= 0 && id_byte_off >= 0 && id_byte_off + static_cast<int64_t>(top_k) * 8 <= row_bytes,
              "Sparse IPC AG topk_ids/weights tail exceeds row_bytes");
  TORCH_CHECK(blocks >= 1 && blocks <= kMaxBlocks, "blocks out of range");
  SparseIpcAgParams p{};
  for (int i = 0; i < 4; ++i) {
    p.peer_base[i] = static_cast<uint64_t>(peer_bases[i]);
    p.src_rows[i] = src_rows[i];
    p.dst_row_off[i] = dst_row_off[i];
  }
  p.mask_offset = static_cast<uint64_t>(mask_offset);
  p.mask_slot_bytes = static_cast<uint64_t>(mask_slot_bytes);
  p.mask_source_stride = static_cast<uint64_t>(mask_source_stride);
  p.data_offset = static_cast<uint64_t>(data_offset);
  p.data_slot_bytes = static_cast<uint64_t>(data_slot_bytes);
  p.data_source_stride_packs = static_cast<uint64_t>(data_source_stride_packs);
  p.epoch_state = reinterpret_cast<uint32_t*>(epoch_state.data_ptr());
  p.input = reinterpret_cast<const uint4*>(inp.data_ptr());
  p.output = reinterpret_cast<uint4*>(out.data_ptr());
  p.row_packs = row_bytes / 16;
  p.stage_row_packs = stage_row_packs;
  p.id_byte_off = id_byte_off;
  p.top_k = top_k;
  p.island_ep_base = island_ep_base;
  p.ep_per_rank = ep_per_rank;
  p.pad_expert_id = pad_expert_id;
  p.local_rank = local_rank;
  p.compact_slots = compact_slots;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  warp_sparse_pcie_ipc_ag_half_kernel<<<blocks, threads, 0, stream>>>(p);
  check_cuda(cudaGetLastError(), "warp_sparse_pcie_ipc_ag_half_kernel");
}

void launch_warp_sparse_ipc_rsv3(
    const std::vector<int64_t>& peer_bases,
    int64_t mask_offset, int64_t mask_slot_bytes, int64_t mask_source_stride,
    int64_t data_offset, int64_t data_slot_bytes, int64_t data_source_stride_packs,
    torch::Tensor epoch_state, torch::Tensor inp, torch::Tensor topk_ids, torch::Tensor out,
    const std::vector<int64_t>& rank_base_row, const std::vector<int64_t>& rank_chunk_rows,
    int64_t hidden_bf16, int top_k, int ep_start, int ep_end,
    int island_ep_base, int ep_per_rank,
    int local_rank, int local_mask_mode, int compact_slots, int blocks, int threads) {
  TORCH_CHECK(peer_bases.size() == 4 && rank_base_row.size() == 8 && rank_chunk_rows.size() == 8,
              "Invalid peer/rank arrays for warp sparse IPC RS");
  TORCH_CHECK(blocks >= 1 && blocks <= kMaxBlocks && (hidden_bf16 * 2) % 16 == 0, "Invalid RS launch args");
  SparseIpcRsV3Params p{};
  for (int i = 0; i < 4; ++i) p.peer_base[i] = static_cast<uint64_t>(peer_bases[i]);
  for (int i = 0; i < 8; ++i) {
    p.rank_base_row[i] = rank_base_row[i];
    p.rank_chunk_rows[i] = rank_chunk_rows[i];
  }
  p.mask_offset = static_cast<uint64_t>(mask_offset);
  p.mask_slot_bytes = static_cast<uint64_t>(mask_slot_bytes);
  p.mask_source_stride = static_cast<uint64_t>(mask_source_stride);
  p.data_offset = static_cast<uint64_t>(data_offset);
  p.data_slot_bytes = static_cast<uint64_t>(data_slot_bytes);
  p.data_source_stride_packs = static_cast<uint64_t>(data_source_stride_packs);
  p.epoch_state = reinterpret_cast<uint32_t*>(epoch_state.data_ptr());
  p.input = reinterpret_cast<const uint4*>(inp.data_ptr());
  p.topk_ids = topk_ids.data_ptr<int32_t>();
  p.output = reinterpret_cast<uint4*>(out.data_ptr());
  p.row_packs = (hidden_bf16 * 2) / 16;
  p.top_k = top_k;
  p.ep_start = ep_start;
  p.ep_end = ep_end;
  p.island_ep_base = island_ep_base;
  p.ep_per_rank = ep_per_rank;
  p.local_rank = local_rank;
  p.local_mask_mode = local_mask_mode;
  p.compact_slots = compact_slots;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  warp_sparse_pcie_ipc_rsv3_kernel<<<blocks, threads, 0, stream>>>(p);
  check_cuda(cudaGetLastError(), "warp_sparse_pcie_ipc_rsv3_kernel");
}

void launch_sparse_ipc_rs_v4(
    const std::vector<int64_t>& peer_bases,
    int64_t mask_offset, int64_t mask_slot_bytes, int64_t mask_source_stride,
    int64_t data_offset, int64_t data_slot_bytes, int64_t data_source_stride_packs,
    torch::Tensor epoch_state, torch::Tensor inp, torch::Tensor topk_ids, torch::Tensor out,
    int64_t rows_per_rank, int64_t input_rank_stride_rows, int64_t row_offset,
    int64_t hidden_bf16, int top_k,
    int ep_start, int ep_end, int island_ep_base, int ep_per_rank,
    int local_rank, int island_mode, int local_mask_mode, int compact_slots,
    int blocks, int threads) {
  TORCH_CHECK(peer_bases.size() == 4, "Exactly 4 intra-NUMA peers required");
  TORCH_CHECK(local_rank >= 0 && local_rank < 4, "local_rank out of [0, 4)");
  TORCH_CHECK(island_mode >= 0 && island_mode <= 2, "island_mode must be 0, 1, or 2");
  TORCH_CHECK(inp.is_cuda() && out.is_cuda() && topk_ids.is_cuda(),
              "Sparse IPC RS v4 requires CUDA tensors");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() && topk_ids.is_contiguous(),
              "Sparse IPC RS v4 requires contiguous tensors");
  TORCH_CHECK(inp.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16,
              "Sparse IPC RS v4 requires bfloat16 inp/out");
  TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32 && topk_ids.dim() == 2,
              "Sparse IPC RS v4 requires 2D int32 topk_ids");
  TORCH_CHECK(blocks >= 1 && blocks <= kMaxBlocks, "blocks out of [1, kMaxBlocks]");
  TORCH_CHECK((hidden_bf16 * 2) % 16 == 0, "Row bytes must be 16B aligned");
  TORCH_CHECK(rows_per_rank > 0 && row_offset >= 0 &&
                  row_offset + rows_per_rank <= input_rank_stride_rows,
              "Invalid chunk row bounds for sparse IPC RS v4");
  TORCH_CHECK(inp.size(0) >= 8 * input_rank_stride_rows &&
                  topk_ids.size(0) >= 8 * input_rank_stride_rows,
              "inp/topk_ids rows smaller than 8 * input_rank_stride_rows");
  int64_t expected_out_rows = (island_mode == 0) ? (2 * rows_per_rank) : rows_per_rank;
  TORCH_CHECK(out.size(0) == expected_out_rows && out.size(1) == hidden_bf16,
              "out shape mismatch for sparse IPC RS v4");
  int64_t row_packs = (hidden_bf16 * 2) / 16;
  int64_t rpc = (expected_out_rows + blocks - 1) / blocks;
  int64_t cta_words = (rpc + 31) >> 5;
  TORCH_CHECK(local_mask_mode != 0 ||
                  static_cast<int64_t>(blocks) * cta_words * static_cast<int64_t>(sizeof(uint32_t)) <= mask_source_stride,
              "bitpacked mask exceeds IPC mask_source_stride");
  TORCH_CHECK(expected_out_rows * row_packs <= data_source_stride_packs,
              "expected_out_rows*row_packs exceeds IPC data_source_stride_packs");
  SparseIpcRsV4Params p{};
  for (int i = 0; i < 4; ++i) p.peer_base[i] = static_cast<uint64_t>(peer_bases[i]);
  p.mask_offset = static_cast<uint64_t>(mask_offset);
  p.mask_slot_bytes = static_cast<uint64_t>(mask_slot_bytes);
  p.mask_source_stride = static_cast<uint64_t>(mask_source_stride);
  p.data_offset = static_cast<uint64_t>(data_offset);
  p.data_slot_bytes = static_cast<uint64_t>(data_slot_bytes);
  p.data_source_stride_packs = static_cast<uint64_t>(data_source_stride_packs);
  p.epoch_state = reinterpret_cast<uint32_t*>(epoch_state.data_ptr());
  p.input = reinterpret_cast<const uint4*>(inp.data_ptr());
  p.topk_ids = topk_ids.data_ptr<int32_t>();
  p.output = reinterpret_cast<uint4*>(out.data_ptr());
  p.rows_per_rank = rows_per_rank;
  p.input_rank_stride_rows = input_rank_stride_rows;
  p.row_offset = row_offset;
  p.row_packs = row_packs;
  p.top_k = top_k;
  p.ep_start = ep_start;
  p.ep_end = ep_end;
  p.island_ep_base = island_ep_base;
  p.ep_per_rank = ep_per_rank;
  p.local_rank = local_rank;
  p.island_mode = island_mode;
  p.local_mask_mode = local_mask_mode;
  p.compact_slots = compact_slots;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  flat_sparse_pcie_ipc_rs_v4_kernel<<<blocks, threads, 0, stream>>>(p);
  check_cuda(cudaGetLastError(), "flat_sparse_pcie_ipc_rs_v4_kernel");
}

void launch_intra_island_stripe_redist(
    const std::vector<int64_t>& peer_bases,
    int64_t data_offset, int64_t data_slot_bytes, int64_t data_source_stride_packs,
    torch::Tensor epoch_state, torch::Tensor inp, c10::optional<torch::Tensor> peer_add_inp,
    torch::Tensor out,
    const std::vector<int64_t>& stripe_base, const std::vector<int64_t>& stripe_rows,
    const std::vector<int64_t>& isl_rank_off,
    int64_t row_bytes, int64_t stage_row_packs,
    int local_rank, int compact_slots, int flag_phase_stride, int is_gather,
    int blocks, int threads) {
  TORCH_CHECK(peer_bases.size() == 4 && stripe_base.size() == 4 &&
                  stripe_rows.size() == 4 && isl_rank_off.size() == 5,
              "Invalid arrays for intra_island_stripe_redist");
  TORCH_CHECK(row_bytes % 16 == 0 && (row_bytes / 16) <= stage_row_packs,
              "Invalid row_bytes/stage_row_packs for stripe_redist");
  TORCH_CHECK(blocks >= 1 && blocks <= kMaxBlocks, "blocks out of range");
  IntraIslandStripeRedistParams p{};
  for (int i = 0; i < 4; ++i) {
    p.peer_base[i] = static_cast<uint64_t>(peer_bases[i]);
    p.stripe_base[i] = stripe_base[i];
    p.stripe_rows[i] = stripe_rows[i];
  }
  for (int i = 0; i < 5; ++i) p.isl_rank_off[i] = isl_rank_off[i];
  p.data_offset = static_cast<uint64_t>(data_offset);
  p.data_slot_bytes = static_cast<uint64_t>(data_slot_bytes);
  p.data_source_stride_packs = static_cast<uint64_t>(data_source_stride_packs);
  p.epoch_state = reinterpret_cast<uint32_t*>(epoch_state.data_ptr());
  p.input = reinterpret_cast<const uint4*>(inp.data_ptr());
  p.peer_add_input = peer_add_inp.has_value()
                         ? reinterpret_cast<const uint4*>(peer_add_inp->data_ptr())
                         : nullptr;
  p.output = reinterpret_cast<uint4*>(out.data_ptr());
  p.row_packs = row_bytes / 16;
  p.stage_row_packs = stage_row_packs;
  p.local_rank = local_rank;
  p.compact_slots = compact_slots;
  p.flag_phase_stride = flag_phase_stride;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  if (is_gather) {
    intra_island_gather_stripe_u8_kernel<<<blocks, threads, 0, stream>>>(p);
    check_cuda(cudaGetLastError(), "intra_island_gather_stripe_u8_kernel");
  } else {
    intra_island_scatter_bf16_kernel<<<blocks, threads, 0, stream>>>(p);
    check_cuda(cudaGetLastError(), "intra_island_scatter_bf16_kernel");
  }
}

}  // namespace sglang_sm120_p2

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("register_host_shm", &sglang_sm120_p2::register_host_shm);
  m.def("unregister_host_shm", &sglang_sm120_p2::unregister_host_shm);
  m.def("alloc_ipc_buffer", &sglang_sm120_p2::alloc_ipc_buffer);
  m.def("open_ipc_handle", &sglang_sm120_p2::open_ipc_handle);
  m.def("close_ipc_handle", &sglang_sm120_p2::close_ipc_handle);
  m.def("free_ipc_buffer", &sglang_sm120_p2::free_ipc_buffer);
  m.def("launch_shm_pair_ag", &sglang_sm120_p2::launch_shm_pair_ag);
  m.def("launch_shm_pair_rs", &sglang_sm120_p2::launch_shm_pair_rs);
  m.def("launch_sparse_ipc_rs", &sglang_sm120_p2::launch_sparse_ipc_rs);
  m.def("launch_shm_nreal_ag", &sglang_sm120_p2::launch_shm_nreal_ag);
  m.def("launch_shm_pair_ag_nreal", &sglang_sm120_p2::launch_shm_pair_ag_nreal);
  m.def("launch_shm_pair_rs_nreal", &sglang_sm120_p2::launch_shm_pair_rs_nreal);
  m.def("launch_shm_dma_d2h", &sglang_sm120_p2::launch_shm_dma_d2h);
  m.def("launch_shm_dma_barrier", &sglang_sm120_p2::launch_shm_dma_barrier);
  m.def("launch_shm_dma_h2d", &sglang_sm120_p2::launch_shm_dma_h2d);
  m.def("launch_shm_dma_h2d_add_bf16", &sglang_sm120_p2::launch_shm_dma_h2d_add_bf16);
  m.def("launch_shm_cg_dma_rs_exchange", &sglang_sm120_p2::launch_shm_cg_dma_rs_exchange);
  m.def("launch_bf16_add_u4", &sglang_sm120_p2::launch_bf16_add_u4);
  m.def("launch_shm_dma_ag_varlen", &sglang_sm120_p2::launch_shm_dma_ag_varlen);
  m.def("launch_shm_dma_rs_varlen", &sglang_sm120_p2::launch_shm_dma_rs_varlen);
  m.def("launch_warp_sparse_ipc_ag_half", &sglang_sm120_p2::launch_warp_sparse_ipc_ag_half);
  m.def("launch_warp_sparse_ipc_rsv3", &sglang_sm120_p2::launch_warp_sparse_ipc_rsv3);
  m.def("launch_sparse_ipc_rs_v4", &sglang_sm120_p2::launch_sparse_ipc_rs_v4);
  m.def("launch_intra_island_stripe_redist", &sglang_sm120_p2::launch_intra_island_stripe_redist);
}
"""


def align_up(v: int, a: int) -> int:
    return ((v + a - 1) // a) * a


def parse_cpulist(path: str) -> set[int]:
    cpus: set[int] = set()
    try:
        txt = Path(path).read_text().strip()
        for part in txt.split(","):
            if "-" in part:
                a, b = part.split("-", 1)
                cpus.update(range(int(a), int(b) + 1))
            elif part:
                cpus.add(int(part))
    except OSError:
        pass
    return cpus


def load_sm120_p2_comm_ext(rank_in_group: int = 0, sync_group: Any = None) -> Any:
    """Compile/load the SM120 Phase 2 CUDA C++ JIT extension without build races."""
    global _EXT_CACHE
    if _EXT_CACHE is not None:
        return _EXT_CACHE

    from torch.utils.cpp_extension import load_inline

    src_hash = hashlib.sha256(CUDA_SRC.encode("utf-8")).hexdigest()[:12]
    base_dir = Path(
        os.environ.get("TORCH_EXTENSIONS_DIR") or "/tmp/sglang_sm120_p2_comm_jit"
    )
    build_dir = base_dir / f"sm120_p2_comm_{src_hash}"

    def _compile():
        return load_inline(
            name=f"sglang_sm120_p2_comm_{src_hash}",
            cpp_sources="",
            cuda_sources=CUDA_SRC,
            extra_cuda_cflags=["-O3", "-std=c++20"],
            build_directory=str(build_dir),
            with_cuda=True,
            verbose=False,
        )

    if sync_group is None:
        build_dir.mkdir(parents=True, exist_ok=True)
        ext = _compile()
        _EXT_CACHE = ext
        return ext

    world = dist.get_world_size(group=sync_group)
    ext = None
    r0_err: Optional[str] = None
    if rank_in_group == 0:
        try:
            build_dir.mkdir(parents=True, exist_ok=True)
            ext = _compile()
        except Exception as e:
            r0_err = f"{type(e).__name__}: {e}"
    # Exchange rank-0 compile status so ranks 1..N-1 never hang if rank 0 fails.
    r0_errs: List[Optional[str]] = [None] * world
    dist.all_gather_object(r0_errs, r0_err, group=sync_group)
    if r0_errs[0] is not None:
        raise RuntimeError(
            f"Rank 0 SM120 Phase 2 CUDA JIT compile failed: {r0_errs[0]}"
        )

    load_err: Optional[str] = None
    if rank_in_group != 0:
        try:
            ext = _compile()
        except Exception as e:
            load_err = f"{type(e).__name__}: {e}"
    # Confirm every rank loaded the extension uniformly before returning.
    all_errs: List[Optional[str]] = [None] * world
    dist.all_gather_object(all_errs, load_err, group=sync_group)
    first_err = next((e for e in all_errs if e is not None), None)
    if first_err is not None:
        raise RuntimeError(f"SM120 Phase 2 CUDA JIT load failed: {first_err}")

    _EXT_CACHE = ext
    return ext


class PinnedShmPairWorkspace:
    """2-rank cross-NUMA zero-copy host-pinned ``/dev/shm`` AG/RS workspace.

    Uses CPU-affinity first-touch (zero ``mbind(2)`` syscalls) and
    ``cudaHostRegister(cudaHostRegisterMapped)`` (zero cross-UPI GPU P2P).
    """

    def __init__(
        self,
        ext: Any,
        pair_group: Any,
        *,
        island_idx: int,
        pair_id: int,
        numa_node: int,
        device: torch.device,
        max_shard_bytes: int,
        blocks: int = 32,
        threads: int = 256,
    ) -> None:
        assert island_idx in (0, 1), f"island_idx must be 0 or 1, got {island_idx}"
        self.ext = ext
        self._pair_group = pair_group
        self.island_idx = int(island_idx)
        self.pair_id = int(pair_id)
        self.numa_node = int(numa_node)
        self.blocks = int(blocks)
        self.threads = int(threads)
        self._destroyed = False

        flag_bytes = align_up(2 * 64 * 128, 256)
        self.data_offset = flag_bytes
        self.slot_bytes = align_up(max(256, int(max_shard_bytes)), 256)
        self.total_bytes = self.data_offset + 2 * self.slot_bytes

        # Exchange a shared unique tag inside the 2-rank pair (no global src rank needed).
        my_tag = f"{os.getpid()}_{os.urandom(4).hex()}"
        tags: List[Optional[str]] = [None, None]
        dist.all_gather_object(tags, my_tag, group=pair_group)
        tag = tags[0] or my_tag

        self.paths = [
            f"/dev/shm/sglang_sm120_shm_{tag}_p{self.pair_id}_i0",
            f"/dev/shm/sglang_sm120_shm_{tag}_p{self.pair_id}_i1",
        ]
        self._fds: List[int] = []
        self._mmaps: List[mmap.mmap] = []
        self._ctypes_refs: List[Any] = []
        self._host_ptrs: List[int] = []
        self._dev_ptrs: List[int] = []
        # Match epoch_state[0]=1 (slot = epoch & 1); disallow mixing DMA and
        # kernel-epoch calls on the same workspace so _dma_slot never desyncs.
        self._dma_slot: int = 1
        self._ws_mode: Optional[str] = None
        self.epoch_state = torch.tensor([1, 0], dtype=torch.int32, device=device)

        # Phase 1: Create & first-touch own NUMA-local /dev/shm segment under local CPU affinity.
        my_path = self.paths[self.island_idx]
        orig_aff = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
        numa_cpus = parse_cpulist(
            f"/sys/devices/system/node/node{self.numa_node}/cpulist"
        )
        phase1_err: Optional[str] = None
        try:
            if orig_aff is not None and numa_cpus:
                os.sched_setaffinity(0, (numa_cpus & orig_aff) or numa_cpus)
            fd = os.open(my_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            try:
                os.ftruncate(fd, self.total_bytes)
                mm = mmap.mmap(
                    fd, self.total_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE
                )
                try:
                    zero_chunk = b"\x00" * (1024 * 1024)
                    pos = 0
                    while pos < self.total_bytes:
                        n = min(len(zero_chunk), self.total_bytes - pos)
                        mm[pos : pos + n] = zero_chunk[:n]
                        pos += n
                finally:
                    mm.close()
            finally:
                os.close(fd)
        except Exception as e:
            phase1_err = f"{type(e).__name__}: {e}"
        finally:
            if orig_aff is not None:
                os.sched_setaffinity(0, orig_aff)

        p1_errs: List[Optional[str]] = [None, None]
        dist.all_gather_object(p1_errs, phase1_err, group=pair_group)
        first_p1_err = next((e for e in p1_errs if e is not None), None)
        if first_p1_err is not None:
            self.destroy()
            raise RuntimeError(f"PinnedShmPairWorkspace phase-1 failed: {first_p1_err}")

        # Phase 2: Open, mmap, and cudaHostRegisterMapped both segments.
        phase2_err: Optional[str] = None
        try:
            for path in self.paths:
                fd = os.open(path, os.O_RDWR)
                self._fds.append(fd)
                mm = mmap.mmap(
                    fd, self.total_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE
                )
                self._mmaps.append(mm)
                buf = (ctypes.c_char * self.total_bytes).from_buffer(mm)
                self._ctypes_refs.append(buf)
                host_ptr = ctypes.addressof(buf)
                dev_ptr = ext.register_host_shm(host_ptr, self.total_bytes)
                self._host_ptrs.append(host_ptr)
                self._dev_ptrs.append(dev_ptr)
        except Exception as e:
            phase2_err = f"{type(e).__name__}: {e}"

        p2_errs: List[Optional[str]] = [None, None]
        dist.all_gather_object(p2_errs, phase2_err, group=pair_group)
        # Unlink immediately after both ranks have completed phase 2 (whether ok or
        # failing) so POSIX keeps active pages alive while leaving ZERO /dev/shm orphans.
        try:
            os.unlink(my_path)
        except OSError:
            pass
        first_p2_err = next((e for e in p2_errs if e is not None), None)
        if first_p2_err is not None:
            self.destroy()
            raise RuntimeError(f"PinnedShmPairWorkspace phase-2 failed: {first_p2_err}")

        atexit.register(self.destroy)

    def _tx_rx(self, write_remote: bool) -> Tuple[int, int]:
        if write_remote:
            return self._dev_ptrs[1 - self.island_idx], self._dev_ptrs[self.island_idx]
        return self._dev_ptrs[self.island_idx], self._dev_ptrs[1 - self.island_idx]

    def _tx_rx_host(self, write_remote: bool) -> Tuple[int, int]:
        if write_remote:
            return self._host_ptrs[1 - self.island_idx], self._host_ptrs[self.island_idx]
        return self._host_ptrs[self.island_idx], self._host_ptrs[1 - self.island_idx]

    def _assert_ws_mode(self, mode: str) -> None:
        if self._ws_mode is None:
            self._ws_mode = mode
        elif self._ws_mode != mode:
            raise RuntimeError(
                f"PinnedShmPairWorkspace cannot mix {mode!r} with {self._ws_mode!r} "
                "(would desync _dma_slot from epoch_state)."
            )

    def all_gather(
        self, out: torch.Tensor, inp: torch.Tensor, *, write_remote: bool = True
    ) -> None:
        self._assert_ws_mode("kernel")
        tx, rx = self._tx_rx(write_remote)
        self.ext.launch_shm_pair_ag(
            tx,
            rx,
            self.data_offset,
            self.slot_bytes,
            self.epoch_state,
            inp,
            out,
            self.island_idx,
            self.blocks,
            self.threads,
        )

    def nreal_all_gather(
        self,
        peer_out: torch.Tensor,
        inp: torch.Tensor,
        *,
        n_real_ptr: Optional[torch.Tensor],
        peer_n_real_out: Optional[torch.Tensor] = None,
        rows_self_max: int,
        rows_peer_max: int,
        row_bytes: int,
        id_byte_off: int,
        top_k: int,
        pad_expert_id: int,
        write_remote: bool = False,
        blocks: int = 16,
    ) -> None:
        self._assert_ws_mode("kernel")
        tx, rx = self._tx_rx(write_remote)
        nr = (
            n_real_ptr
            if (
                n_real_ptr is not None
                and n_real_ptr.is_cuda
                and n_real_ptr.dtype == torch.int32
            )
            else None
        )
        pnr = (
            peer_n_real_out
            if (
                peer_n_real_out is not None
                and peer_n_real_out.is_cuda
                and peer_n_real_out.dtype == torch.int32
            )
            else None
        )
        self.ext.launch_shm_nreal_ag(
            tx,
            rx,
            self.data_offset,
            self.slot_bytes,
            self.epoch_state,
            inp,
            peer_out,
            nr,
            pnr,
            int(rows_self_max),
            int(rows_peer_max),
            int(row_bytes),
            int(id_byte_off),
            int(top_k),
            int(pad_expert_id),
            int(blocks),
            self.threads,
        )

    def all_gather_nreal(
        self,
        out: torch.Tensor,
        inp: torch.Tensor,
        *,
        n_real_ptr: Optional[torch.Tensor],
        peer_n_real_out: Optional[torch.Tensor] = None,
        rows: int,
        row_bytes: int,
        id_byte_off: int,
        top_k: int,
        pad_expert_id: int,
        write_remote: bool = False,
        blocks: Optional[int] = None,
    ) -> None:
        self._assert_ws_mode("kernel")
        tx, rx = self._tx_rx(write_remote)
        nr = (
            n_real_ptr
            if (
                n_real_ptr is not None
                and n_real_ptr.is_cuda
                and n_real_ptr.dtype == torch.int32
            )
            else None
        )
        pnr = (
            peer_n_real_out
            if (
                peer_n_real_out is not None
                and peer_n_real_out.is_cuda
                and peer_n_real_out.dtype == torch.int32
            )
            else None
        )
        self.ext.launch_shm_pair_ag_nreal(
            tx,
            rx,
            self.data_offset,
            self.slot_bytes,
            self.epoch_state,
            inp,
            out,
            nr,
            pnr,
            int(rows),
            int(row_bytes),
            int(id_byte_off),
            int(top_k),
            int(pad_expert_id),
            self.island_idx,
            int(self.blocks if blocks is None else blocks),
            self.threads,
        )

    def reduce_scatter_nreal(
        self,
        out: torch.Tensor,
        inp: torch.Tensor,
        *,
        n_real_self_ptr: Optional[torch.Tensor],
        n_real_peer_ptr: Optional[torch.Tensor],
        rows: int,
        row_bytes: int,
        write_remote: bool = False,
        exchange_only: bool = False,
        blocks: Optional[int] = None,
    ) -> None:
        self._assert_ws_mode("kernel")
        tx, rx = self._tx_rx(write_remote)
        nrs = (
            n_real_self_ptr
            if (
                n_real_self_ptr is not None
                and n_real_self_ptr.is_cuda
                and n_real_self_ptr.dtype == torch.int32
            )
            else None
        )
        nrp = (
            n_real_peer_ptr
            if (
                n_real_peer_ptr is not None
                and n_real_peer_ptr.is_cuda
                and n_real_peer_ptr.dtype == torch.int32
            )
            else None
        )
        self.ext.launch_shm_pair_rs_nreal(
            tx,
            rx,
            self.data_offset,
            self.slot_bytes,
            self.epoch_state,
            inp,
            out,
            nrs,
            nrp,
            int(rows),
            int(row_bytes),
            self.island_idx,
            1 if exchange_only else 0,
            int(self.blocks if blocks is None else blocks),
            self.threads,
        )

    def dma_next_slot(self) -> int:
        self._assert_ws_mode("dma")
        slot = self._dma_slot & 1
        self._dma_slot ^= 1
        return slot

    def dma_d2h(
        self,
        src: torch.Tensor,
        *,
        src_byte_offset: int = 0,
        nbytes: int,
        slot: int,
        write_remote: bool = False,
    ) -> None:
        self._assert_ws_mode("dma")
        tx_h, _ = self._tx_rx_host(write_remote)
        self.ext.launch_shm_dma_d2h(
            tx_h,
            self.data_offset,
            self.slot_bytes,
            src,
            int(src_byte_offset),
            int(nbytes),
            int(slot),
        )

    def dma_barrier(self, *, write_remote: bool = False) -> None:
        self._assert_ws_mode("dma")
        tx_d, rx_d = self._tx_rx(write_remote)
        self.ext.launch_shm_dma_barrier(tx_d, rx_d, self.epoch_state)

    def dma_h2d(
        self,
        dst: torch.Tensor,
        *,
        nbytes: int,
        slot: int,
        write_remote: bool = False,
    ) -> None:
        self._assert_ws_mode("dma")
        _, rx_h = self._tx_rx_host(write_remote)
        self.ext.launch_shm_dma_h2d(
            rx_h,
            self.data_offset,
            self.slot_bytes,
            dst,
            int(nbytes),
            int(slot),
        )

    def dma_h2d_add_bf16(
        self,
        in_self: torch.Tensor,
        rx_scratch: torch.Tensor,
        out: torch.Tensor,
        *,
        self_byte_offset: int = 0,
        nbytes: int,
        slot: int,
        write_remote: bool = False,
    ) -> None:
        self._assert_ws_mode("dma")
        _, rx_h = self._tx_rx_host(write_remote)
        self.ext.launch_shm_dma_h2d_add_bf16(
            rx_h,
            self.data_offset,
            self.slot_bytes,
            in_self,
            int(self_byte_offset),
            rx_scratch,
            out,
            int(nbytes),
            int(slot),
        )

    def cg_dma_rs_exchange(
        self,
        peer_in: torch.Tensor,
        rx_scratch: torch.Tensor,
        *,
        nbytes: int,
        write_remote: bool = False,
    ) -> None:
        self._assert_ws_mode("cg_dma")
        tx_h, rx_h = self._tx_rx_host(write_remote)
        tx_d, rx_d = self._tx_rx(write_remote)
        self.ext.launch_shm_cg_dma_rs_exchange(
            tx_h,
            rx_h,
            tx_d,
            rx_d,
            self.data_offset,
            self.slot_bytes,
            self.epoch_state,
            peer_in,
            rx_scratch,
            int(nbytes),
        )

    def bf16_add_u4(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        out: torch.Tensor,
        *,
        nbytes: int,
    ) -> None:
        self.ext.launch_bf16_add_u4(a, b, out, int(nbytes))

    def dma_all_gather_varlen(
        self,
        peer_out: torch.Tensor,
        inp: torch.Tensor,
        *,
        bytes_self: int,
        bytes_peer: int,
        write_remote: bool = False,
    ) -> None:
        self._assert_ws_mode("dma")
        tx_h, rx_h = self._tx_rx_host(write_remote)
        tx_d, rx_d = self._tx_rx(write_remote)
        slot = self._dma_slot & 1
        self._dma_slot ^= 1
        self.ext.launch_shm_dma_ag_varlen(
            tx_h,
            rx_h,
            tx_d,
            rx_d,
            self.data_offset,
            self.slot_bytes,
            self.epoch_state,
            inp,
            peer_out,
            int(bytes_self),
            int(bytes_peer),
            slot,
        )

    def reduce_scatter(
        self, out: torch.Tensor, inp: torch.Tensor, *, write_remote: bool = True
    ) -> None:
        self._assert_ws_mode("kernel")
        tx, rx = self._tx_rx(write_remote)
        self.ext.launch_shm_pair_rs(
            tx,
            rx,
            self.data_offset,
            self.slot_bytes,
            self.epoch_state,
            inp,
            out,
            self.island_idx,
            self.blocks,
            self.threads,
        )

    def dma_reduce_scatter_varlen(
        self,
        out: torch.Tensor,
        pair_in: torch.Tensor,
        rx_scratch: torch.Tensor,
        *,
        rows_self: int,
        rows_peer: int,
        row_bytes: int,
        write_remote: bool = False,
    ) -> None:
        self._assert_ws_mode("dma")
        tx_h, rx_h = self._tx_rx_host(write_remote)
        tx_d, rx_d = self._tx_rx(write_remote)
        slot = self._dma_slot & 1
        self._dma_slot ^= 1
        self.ext.launch_shm_dma_rs_varlen(
            tx_h,
            rx_h,
            tx_d,
            rx_d,
            self.data_offset,
            self.slot_bytes,
            self.epoch_state,
            pair_in,
            out,
            rx_scratch,
            int(rows_self),
            int(rows_peer),
            int(row_bytes),
            self.island_idx,
            slot,
        )

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        try:
            atexit.unregister(self.destroy)
        except Exception:
            pass
        for hp in self._host_ptrs:
            try:
                self.ext.unregister_host_shm(hp)
            except Exception:
                pass
        self._host_ptrs.clear()
        self._dev_ptrs.clear()
        self._ctypes_refs.clear()
        for mm in self._mmaps:
            try:
                mm.close()
            except Exception:
                pass
        self._mmaps.clear()
        for fd in self._fds:
            try:
                os.close(fd)
            except Exception:
                pass
        self._fds.clear()
        my_path = self.paths[self.island_idx]
        try:
            if os.path.exists(my_path):
                os.unlink(my_path)
        except OSError:
            pass


class IntraNumaSparseIpcWorkspace:
    """Strictly intra-NUMA 4-GPU CUDA IPC workspace for bit-exact Sparse Active-Row RS."""

    def __init__(
        self,
        ext: Any,
        intra_group: Any,
        *,
        local_rank: int,
        device: torch.device,
        max_chunk_rows: int,
        hidden_bf16: int,
        blocks: int = 32,
        threads: int = 320,
        compact_slots: bool = False,
    ) -> None:
        assert 0 <= local_rank < 4, f"IntraNumaSparseIpcWorkspace requires 4-GPU island, got rank {local_rank}"
        assert (hidden_bf16 * 2) % 16 == 0, f"hidden_bf16={hidden_bf16} must be 8-elem (16B) aligned"
        self.ext = ext
        self.local_rank = int(local_rank)
        self.max_chunk_rows = int(max_chunk_rows)
        self.max_out_rows = 2 * self.max_chunk_rows
        self.hidden_bf16 = int(hidden_bf16)
        self.row_packs = (self.hidden_bf16 * 2) // 16
        self.blocks = int(blocks)
        self.threads = int(threads)
        self.compact_slots = bool(compact_slots)
        self.num_source_slots = 3 if self.compact_slots else 5
        self._destroyed = False

        flag_bytes = align_up(2 * 2 * 64 * 4 * 128, 256)
        self.mask_offset = flag_bytes
        self.mask_source_stride = align_up(max(64 * 4, self.max_out_rows * 4), 256)
        self.mask_slot_bytes = self.num_source_slots * self.mask_source_stride
        self.data_offset = align_up(self.mask_offset + 2 * self.mask_slot_bytes, 256)
        self.data_source_stride_packs = align_up(self.max_out_rows * self.row_packs, 16)
        self.data_slot_bytes = self.num_source_slots * self.data_source_stride_packs * 16
        self.total_bytes = self.data_offset + 2 * self.data_slot_bytes

        self.self_ptr: int = 0
        self.peer_bases: List[int] = [0] * 4
        self._opened_ptrs: List[int] = []

        # Phase 1: Allocate intra-NUMA CUDA IPC buffer and exchange handles + errors.
        my_handle: Optional[List[int]] = None
        alloc_err: Optional[str] = None
        try:
            raw = ext.alloc_ipc_buffer(self.total_bytes)
            self.self_ptr = int(raw[0])
            my_handle = [int(x) for x in raw[1:]]
        except Exception as e:
            alloc_err = f"{type(e).__name__}: {e}"

        # Exchange IPC handles & errors STRICTLY inside the 4-GPU intra-NUMA island!
        all_results: List[Optional[Tuple[Optional[List[int]], Optional[str]]]] = [None] * 4
        dist.all_gather_object(all_results, (my_handle, alloc_err), group=intra_group)
        first_alloc_err = next(
            (res[1] for res in all_results if res is None or res[1] is not None or res[0] is None),
            None,
        )
        if first_alloc_err is not None or any(res is None or res[0] is None for res in all_results):
            self.destroy()
            raise RuntimeError(
                f"IntraNumaSparseIpcWorkspace alloc failed: {first_alloc_err or 'missing handle'}"
            )
        all_handles = [res[0] for res in all_results]

        # Phase 2: Open intra-NUMA peer IPC handles and exchange status uniformly.
        open_err: Optional[str] = None
        try:
            for r in range(4):
                if r == self.local_rank:
                    self.peer_bases[r] = self.self_ptr
                else:
                    p = ext.open_ipc_handle(all_handles[r])
                    self.peer_bases[r] = p
                    self._opened_ptrs.append(p)
        except Exception as e:
            open_err = f"{type(e).__name__}: {e}"

        open_errs: List[Optional[str]] = [None] * 4
        dist.all_gather_object(open_errs, open_err, group=intra_group)
        first_open_err = next((e for e in open_errs if e is not None), None)
        if first_open_err is not None:
            self.destroy()
            raise RuntimeError(f"IntraNumaSparseIpcWorkspace open failed: {first_open_err}")

        self.epoch_state = torch.tensor([1, 0], dtype=torch.int32, device=device)
        atexit.register(self.destroy)

    def reduce_scatter(
        self,
        out: torch.Tensor,
        inp_canonical: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        ep_start: int,
        ep_end: int,
        variant: int = 0,
        input_rank_stride_rows: Optional[int] = None,
        row_offset: int = 0,
    ) -> None:
        if self.compact_slots:
            if int(variant) != 0:
                raise RuntimeError("PIX variant=1 requires compact_slots=False (5 source slots)")
            self.reduce_scatter_v4(
                out,
                inp_canonical,
                topk_ids,
                ep_start=ep_start,
                ep_end=ep_end,
                island_mode=0,
                local_mask_mode=False,
                input_rank_stride_rows=input_rank_stride_rows,
                row_offset=row_offset,
            )
            return
        rows_per_rank = out.shape[0] // 2
        rank_stride = (
            rows_per_rank if input_rank_stride_rows is None else int(input_rank_stride_rows)
        )
        hidden = out.shape[1]
        top_k = topk_ids.shape[1]
        self.ext.launch_sparse_ipc_rs(
            self.peer_bases,
            self.mask_offset,
            self.mask_slot_bytes,
            self.mask_source_stride,
            self.data_offset,
            self.data_slot_bytes,
            self.data_source_stride_packs,
            self.epoch_state,
            inp_canonical,
            topk_ids,
            out,
            rows_per_rank,
            rank_stride,
            int(row_offset),
            hidden,
            top_k,
            int(ep_start),
            int(ep_end),
            self.local_rank,
            int(variant),
            self.blocks,
            self.threads,
        )

    def reduce_scatter_v4(
        self,
        out: torch.Tensor,
        inp_canonical: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        ep_start: int,
        ep_end: int,
        island_ep_base: int = 0,
        ep_per_rank: int = 0,
        island_mode: int = 0,
        local_mask_mode: bool = False,
        input_rank_stride_rows: Optional[int] = None,
        row_offset: int = 0,
        blocks: Optional[int] = None,
    ) -> None:
        rows_per_rank = out.shape[0] // 2 if int(island_mode) == 0 else out.shape[0]
        rank_stride = (
            rows_per_rank if input_rank_stride_rows is None else int(input_rank_stride_rows)
        )
        hidden = out.shape[1]
        top_k = topk_ids.shape[1]
        eff_ep_per_rank = int(ep_per_rank) if ep_per_rank > 0 else max(1, int(ep_end) - int(ep_start))
        self.ext.launch_sparse_ipc_rs_v4(
            self.peer_bases,
            self.mask_offset,
            self.mask_slot_bytes,
            self.mask_source_stride,
            self.data_offset,
            self.data_slot_bytes,
            self.data_source_stride_packs,
            self.epoch_state,
            inp_canonical,
            topk_ids,
            out,
            rows_per_rank,
            rank_stride,
            int(row_offset),
            hidden,
            top_k,
            int(ep_start),
            int(ep_end),
            int(island_ep_base),
            eff_ep_per_rank,
            self.local_rank,
            int(island_mode),
            1 if local_mask_mode else 0,
            1 if self.compact_slots else 0,
            int(self.blocks if blocks is None else blocks),
            self.threads,
        )

    def reduce_scatter_v3(
        self,
        out: torch.Tensor,
        inp: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        rank_base_row: List[int],
        rank_chunk_rows: List[int],
        ep_start: int,
        ep_end: int,
        island_ep_base: int = 0,
        ep_per_rank: int = 0,
        local_mask_mode: bool = False,
        blocks: Optional[int] = None,
    ) -> None:
        hidden = out.shape[1]
        top_k = topk_ids.shape[1]
        eff_ep_per_rank = int(ep_per_rank) if ep_per_rank > 0 else max(1, int(ep_end) - int(ep_start))
        if blocks is None:
            max_pair = max(
                rank_chunk_rows[i] + rank_chunk_rows[i + 4] for i in range(4)
            )
            blocks = min(64, max(4, (max_pair + 7) // 8))
        self.ext.launch_warp_sparse_ipc_rsv3(
            self.peer_bases,
            self.mask_offset,
            self.mask_slot_bytes,
            self.mask_source_stride,
            self.data_offset,
            self.data_slot_bytes,
            self.data_source_stride_packs,
            self.epoch_state,
            inp,
            topk_ids,
            out,
            [int(x) for x in rank_base_row],
            [int(x) for x in rank_chunk_rows],
            int(hidden),
            int(top_k),
            int(ep_start),
            int(ep_end),
            int(island_ep_base),
            eff_ep_per_rank,
            self.local_rank,
            1 if local_mask_mode else 0,
            1 if self.compact_slots else 0,
            int(blocks),
            256,
        )

    def scatter_stripes_bf16(
        self,
        out: torch.Tensor,
        stripe_in: torch.Tensor,
        *,
        stripe_base: List[int],
        stripe_rows: List[int],
        isl_rank_off: List[int],
        peer_add_in: Optional[torch.Tensor] = None,
        blocks: Optional[int] = None,
    ) -> None:
        if blocks is None:
            max_sr = max(stripe_rows) if stripe_rows else 0
            blocks = min(64, max(4, (max_sr + 7) // 8))
        self.ext.launch_intra_island_stripe_redist(
            self.peer_bases,
            self.data_offset,
            self.data_slot_bytes,
            self.data_source_stride_packs,
            self.epoch_state,
            stripe_in,
            peer_add_in,
            out,
            [int(x) for x in stripe_base],
            [int(x) for x in stripe_rows],
            [int(x) for x in isl_rank_off],
            int(self.hidden_bf16 * 2),
            int(self.row_packs),
            self.local_rank,
            1 if self.compact_slots else 0,
            2,  # RS workspace has 2 phases per slot
            0,  # scatter mode
            int(blocks),
            256,
        )

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        try:
            atexit.unregister(self.destroy)
        except Exception:
            pass
        for p in self._opened_ptrs:
            try:
                self.ext.close_ipc_handle(p)
            except Exception:
                pass
        self._opened_ptrs.clear()
        if self.self_ptr:
            ptr = self.self_ptr
            self.self_ptr = 0
            try:
                self.ext.free_ipc_buffer(ptr)
            except Exception:
                pass


class IntraNumaSparseIpcAgWorkspace:
    """Strictly intra-NUMA 4-GPU CUDA IPC workspace for bit-exact Warp-Per-Row
    128B-aligned Sparse Routed-MXFP8 AllGather (uniform & varlen)."""

    def __init__(
        self,
        ext: Any,
        intra_group: Any,
        *,
        local_rank: int,
        device: torch.device,
        max_rows_per_src: int,
        max_row_bytes: int,
        compact_slots: bool = True,
    ) -> None:
        assert 0 <= local_rank < 4, f"Requires 4-GPU island, got rank {local_rank}"
        assert max_row_bytes % 16 == 0, f"max_row_bytes={max_row_bytes} must be 16B aligned"
        self.ext = ext
        self.local_rank = int(local_rank)
        self.max_rows_per_src = int(max_rows_per_src)
        self.max_row_bytes = int(max_row_bytes)
        self.compact_slots = bool(compact_slots)
        self.num_source_slots = 3 if self.compact_slots else 4
        # Round staging stride up to 8 uint4s (128B cache-line aligned!) to avoid
        # PCIe TLP cache-line splits on non-128B-aligned rows like 5328B (333 packs -> 336).
        self.stage_row_packs = align_up(self.max_row_bytes // 16, 8)
        self._destroyed = False

        flag_bytes = align_up(2 * 64 * 4 * 128, 256)
        self.mask_offset = flag_bytes
        self.mask_source_stride = align_up(max(64 * 4, self.max_rows_per_src * 4), 256)
        self.mask_slot_bytes = self.num_source_slots * self.mask_source_stride
        self.data_offset = align_up(self.mask_offset + 2 * self.mask_slot_bytes, 256)
        self.data_source_stride_packs = align_up(
            self.max_rows_per_src * self.stage_row_packs, 16
        )
        self.data_slot_bytes = self.num_source_slots * self.data_source_stride_packs * 16
        self.total_bytes = self.data_offset + 2 * self.data_slot_bytes

        self.self_ptr: int = 0
        self.peer_bases: List[int] = [0] * 4
        self._opened_ptrs: List[int] = []

        my_handle: Optional[List[int]] = None
        alloc_err: Optional[str] = None
        try:
            raw = ext.alloc_ipc_buffer(self.total_bytes)
            self.self_ptr = int(raw[0])
            my_handle = [int(x) for x in raw[1:]]
        except Exception as e:
            alloc_err = f"{type(e).__name__}: {e}"

        all_results: List[Optional[Tuple[Optional[List[int]], Optional[str]]]] = [None] * 4
        dist.all_gather_object(all_results, (my_handle, alloc_err), group=intra_group)
        first_alloc_err = next(
            (res[1] for res in all_results if res is None or res[1] is not None or res[0] is None),
            None,
        )
        if first_alloc_err is not None or any(res is None or res[0] is None for res in all_results):
            self.destroy()
            raise RuntimeError(
                f"IntraNumaSparseIpcAgWorkspace alloc failed: {first_alloc_err or 'missing handle'}"
            )
        all_handles = [res[0] for res in all_results]

        open_err: Optional[str] = None
        try:
            for r in range(4):
                if r == self.local_rank:
                    self.peer_bases[r] = self.self_ptr
                else:
                    p = ext.open_ipc_handle(all_handles[r])
                    self.peer_bases[r] = p
                    self._opened_ptrs.append(p)
        except Exception as e:
            open_err = f"{type(e).__name__}: {e}"

        open_errs: List[Optional[str]] = [None] * 4
        dist.all_gather_object(open_errs, open_err, group=intra_group)
        first_open_err = next((e for e in open_errs if e is not None), None)
        if first_open_err is not None:
            self.destroy()
            raise RuntimeError(f"IntraNumaSparseIpcAgWorkspace open failed: {first_open_err}")

        self.epoch_state = torch.tensor([1, 0], dtype=torch.int32, device=device)
        atexit.register(self.destroy)

    def all_gather_half(
        self,
        out: torch.Tensor,
        inp: torch.Tensor,
        *,
        src_rows: List[int],
        dst_row_off: List[int],
        row_bytes: int,
        id_byte_off: int,
        top_k: int,
        island_ep_base: int,
        ep_per_rank: int,
        pad_expert_id: int,
        blocks: Optional[int] = None,
    ) -> None:
        if blocks is None:
            max_src = max(src_rows) if src_rows else 0
            blocks = min(64, max(4, (max_src + 7) // 8))
        stage_packs = align_up(int(row_bytes) // 16, 8)
        assert stage_packs <= self.stage_row_packs, (
            f"row_bytes={row_bytes} stage_packs={stage_packs} > {self.stage_row_packs}"
        )
        self.ext.launch_warp_sparse_ipc_ag_half(
            self.peer_bases,
            self.mask_offset,
            self.mask_slot_bytes,
            self.mask_source_stride,
            self.data_offset,
            self.data_slot_bytes,
            self.data_source_stride_packs,
            self.epoch_state,
            inp,
            out,
            [int(x) for x in src_rows],
            [int(x) for x in dst_row_off],
            int(row_bytes),
            int(stage_packs),
            int(id_byte_off),
            int(top_k),
            int(island_ep_base),
            int(ep_per_rank),
            int(pad_expert_id),
            self.local_rank,
            1 if self.compact_slots else 0,
            int(blocks),
            256,
        )

    def gather_stripes_u8(
        self,
        stripe_out: torch.Tensor,
        inp: torch.Tensor,
        *,
        stripe_base: List[int],
        stripe_rows: List[int],
        isl_rank_off: List[int],
        row_bytes: int,
        blocks: Optional[int] = None,
    ) -> None:
        if blocks is None:
            max_sr = max(stripe_rows) if stripe_rows else 0
            blocks = min(64, max(4, (max_sr + 7) // 8))
        stage_packs = align_up(int(row_bytes) // 16, 8)
        assert stage_packs <= self.stage_row_packs, (
            f"row_bytes={row_bytes} stage_packs={stage_packs} > {self.stage_row_packs}"
        )
        self.ext.launch_intra_island_stripe_redist(
            self.peer_bases,
            self.data_offset,
            self.data_slot_bytes,
            self.data_source_stride_packs,
            self.epoch_state,
            inp,
            None,
            stripe_out,
            [int(x) for x in stripe_base],
            [int(x) for x in stripe_rows],
            [int(x) for x in isl_rank_off],
            int(row_bytes),
            int(stage_packs),
            self.local_rank,
            1 if self.compact_slots else 0,
            1,  # AG workspace has 1 phase per slot
            1,  # gather mode
            int(blocks),
            256,
        )

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        try:
            atexit.unregister(self.destroy)
        except Exception:
            pass
        for p in self._opened_ptrs:
            try:
                self.ext.close_ipc_handle(p)
            except Exception:
                pass
        self._opened_ptrs.clear()
        if self.self_ptr:
            ptr = self.self_ptr
            self.self_ptr = 0
            try:
                self.ext.free_ipc_buffer(ptr)
            except Exception:
                pass
