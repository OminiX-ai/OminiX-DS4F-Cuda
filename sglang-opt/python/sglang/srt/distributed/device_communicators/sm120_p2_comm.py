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

    def all_gather(
        self, out: torch.Tensor, inp: torch.Tensor, *, write_remote: bool = True
    ) -> None:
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

    def reduce_scatter(
        self, out: torch.Tensor, inp: torch.Tensor, *, write_remote: bool = True
    ) -> None:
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
        self._destroyed = False

        flag_bytes = align_up(2 * 2 * 64 * 4 * 128, 256)
        self.mask_offset = flag_bytes
        self.mask_source_stride = align_up(self.max_out_rows * 4, 256)
        self.mask_slot_bytes = 5 * self.mask_source_stride
        self.data_offset = align_up(self.mask_offset + 2 * self.mask_slot_bytes, 256)
        self.data_source_stride_packs = align_up(self.max_out_rows * self.row_packs, 16)
        self.data_slot_bytes = 5 * self.data_source_stride_packs * 16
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


_HIER_RS_CACHE: dict[tuple[int, int, int], "Sm120HierarchicalReduceScatter"] = {}
_HIER_RS_FAILED: set[tuple[int, int, int]] = set()


class Sm120HierarchicalReduceScatter:
    """8-GPU 2-stage Hierarchical Dual-NUMA Sparse ReduceScatter for SM120 DP8/EP8 MoE.

    Stage 1 (Intra-NUMA 4-GPU direct PCIe CUDA IPC):
        ``{0,1,2,3}`` and ``{4,5,6,7}`` reduce ``[8*L, D]`` (canonical ``[2, 4, L, D]``)
        into ``[2*L, D]`` while skipping all exact-zero inactive & pad rows via ``topk_ids``.
    Stage 2 (Cross-NUMA 2-GPU zero-copy pinned ``/dev/shm``):
        Twin pairs ``{k, k+4}`` reduce ``[2*L, D]`` into this rank's final ``[L, D]`` slice
        with strictly ZERO cross-UPI GPU P2P and ZERO ``mbind(2)``.
    """

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        device: torch.device,
        max_chunk_rows: int,
        hidden_bf16: int,
        cpu_group: Any = None,
    ) -> None:
        if world_size != 8:
            raise ValueError(f"Sm120HierarchicalReduceScatter requires world_size=8, got {world_size}")
        self.rank = int(rank)
        self.island_idx = self.rank // 4
        self.local_rank = self.rank % 4
        self.device = device
        self.max_chunk_rows = int(max_chunk_rows)
        self.hidden_bf16 = int(hidden_bf16)

        # Build strictly scoped 4-GPU intra-NUMA and 2-GPU cross-NUMA Gloo/CPU rendezvous groups.
        intra_groups = [
            dist.new_group(ranks=[0, 1, 2, 3], backend="gloo"),
            dist.new_group(ranks=[4, 5, 6, 7], backend="gloo"),
        ]
        pair_groups = [
            dist.new_group(ranks=[k, k + 4], backend="gloo") for k in range(4)
        ]
        self._intra_group = intra_groups[self.island_idx]
        self._pair_group = pair_groups[self.local_rank]

        ext = load_sm120_p2_comm_ext(rank_in_group=self.rank, sync_group=cpu_group)
        self.intra_ws = IntraNumaSparseIpcWorkspace(
            ext,
            self._intra_group,
            local_rank=self.local_rank,
            device=device,
            max_chunk_rows=self.max_chunk_rows,
            hidden_bf16=self.hidden_bf16,
        )
        self.pair_ws = PinnedShmPairWorkspace(
            ext,
            self._pair_group,
            island_idx=self.island_idx,
            pair_id=self.local_rank,
            numa_node=self.island_idx,
            device=device,
            max_shard_bytes=self.max_chunk_rows * self.hidden_bf16 * 2,
        )
        # Static CUDA-Graph-safe Stage 1 -> Stage 2 intermediate buffer.
        self._stage1_buf = torch.empty(
            (2 * self.max_chunk_rows, self.hidden_bf16),
            dtype=torch.bfloat16,
            device=device,
        )

    def supports(self, out: torch.Tensor, inp: torch.Tensor, topk_ids: Optional[torch.Tensor]) -> bool:
        if topk_ids is None:
            return False
        if not (inp.is_cuda and out.is_cuda and inp.dtype == torch.bfloat16 and out.dtype == torch.bfloat16):
            return False
        if not (inp.is_contiguous() and out.is_contiguous() and topk_ids.is_contiguous()):
            return False
        if inp.dim() != 2 or out.dim() != 2 or inp.shape[1] != self.hidden_bf16 or out.shape[1] != self.hidden_bf16:
            return False
        rows_per_rank = out.shape[0]
        if rows_per_rank <= 0 or rows_per_rank > self.max_chunk_rows:
            return False
        if inp.shape[0] != 8 * rows_per_rank or topk_ids.shape[0] != 8 * rows_per_rank:
            return False
        return True

    def reduce_scatter(
        self,
        out: torch.Tensor,
        inp: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        ep_start: int,
        ep_end: int,
    ) -> None:
        rows_per_rank = out.shape[0]
        mid = self._stage1_buf[: 2 * rows_per_rank]
        self.intra_ws.reduce_scatter(
            mid,
            inp,
            topk_ids,
            ep_start=ep_start,
            ep_end=ep_end,
            variant=0,
        )
        self.pair_ws.reduce_scatter(out, mid, write_remote=True)

    @classmethod
    def try_get(
        cls,
        *,
        tp_group: Any,
        hidden_bf16: int,
        max_chunk_rows: int = 1024,
    ) -> Optional["Sm120HierarchicalReduceScatter"]:
        if tp_group is None or getattr(tp_group, "world_size", 0) != 8:
            return None
        rank = int(getattr(tp_group, "rank_in_group", -1))
        if rank < 0 or rank >= 8:
            return None
        dev = getattr(tp_group, "device", None)
        if dev is None:
            return None
        device = torch.device(f"cuda:{dev}") if isinstance(dev, int) else dev
        if device.type != "cuda":
            return None
        key = (rank, int(hidden_bf16), int(max_chunk_rows))
        if key in _HIER_RS_CACHE:
            return _HIER_RS_CACHE[key]
        if key in _HIER_RS_FAILED:
            return None
        if torch.cuda.is_current_stream_capturing():
            # Never perform Gloo rendezvous or cudaMalloc during CUDA Graph capture.
            return None
        try:
            inst = cls(
                rank=rank,
                world_size=8,
                device=device,
                max_chunk_rows=max_chunk_rows,
                hidden_bf16=hidden_bf16,
                cpu_group=getattr(tp_group, "cpu_group", None),
            )
            _HIER_RS_CACHE[key] = inst
            logger.info(
                "Sm120HierarchicalReduceScatter enabled (rank=%d, hidden=%d, max_chunk_rows=%d)",
                rank,
                hidden_bf16,
                max_chunk_rows,
            )
            return inst
        except Exception as e:
            logger.warning(
                "Sm120HierarchicalReduceScatter init failed (%s); falling back to NCCL reduce_scatter",
                e,
            )
            _HIER_RS_FAILED.add(key)
            return None
