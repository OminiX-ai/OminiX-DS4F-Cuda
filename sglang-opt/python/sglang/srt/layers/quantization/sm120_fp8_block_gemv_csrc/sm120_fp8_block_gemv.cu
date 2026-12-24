// SM120 small-M block-scaled FP8 weight-streaming linear.
//
//   out[M, n_out] = x[M, K] @ dequant(W[N, K], S)^T        (optionally fused SwiGLU)
//
//   W : FP8 E4M3, row-major [N, K]      (DeepSeek-V4.1 dense linears)
//   S : FP32 block scales [ceil(N/32), K/32]  (32x32 blocks; UE8M0 checkpoints are pow2)
//   x : BF16 [M, ldx], out : BF16 [M, ldo], M <= 64
//
// Two MMA paths share one kernel template (see ../README.md):
//   * bf16 (W8A16, default): weights are the 16-row "A" operand of
//     mma.sync.m16n8k16 (bf16 in, fp32 accumulate), tokens the 8-column "B"
//     operand (swap-AB). FP8 -> BF16 dequant is exact (bit shuffle + one bf16x2
//     FMA by 2^120); the per-block FP32 weight scale multiplies the fp32 MMA
//     result of each 32-wide K block. No activation quantization error.
//   * f8 (W8A8): mma.sync.m16n8k32 e4m3 x e4m3 -> fp32. Activations are quantized
//     beforehand to E4M3 with one FP32 scale per (token, 32-wide K block)
//     (launch_quant); each K block's MMA result is multiplied by
//     weight_scale * act_scale[token]. Half the MMAs, no weight dequant, half the
//     activation bytes; activation quantization adds ~2^-4 relative error per element.
//   * K permutation (both paths): inside a 32-wide K block, lane t (= lane % 4)
//     owns the 8 contiguous K elements [8t, 8t+8). A and B use the same
//     permutation, so the dot product is unchanged and every operand is a plain
//     vector load (8 B of weights per row; 16 B bf16 or 8 B e4m3 per token).
//   * Parallelism for narrow N: KW warps of a block split K and reduce in shared
//     memory; gridDim.y > 1 adds a cross-block split-K: every block writes fp32
//     partials, the last block to arrive at a tile (atomic counter) sums them in
//     split order (deterministic), applies SwiGLU if fused, writes bf16 and resets
//     the counter. No memset, no finalize kernel.
//   * PDL: weights do not depend on the previous kernel, so each thread prefetches
//     its first weight chunk to L2 before griddepcontrol.wait.
//
// Requires: K % 32 == 0, N % 16 == 0 (all DeepSeek-V4.1 shapes satisfy both),
// 16-byte aligned x rows (ldx % 8 == 0), 8-byte aligned xq rows and W rows.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include <atomic>

#include "sm120_fp8_block_gemv.h"

namespace sm120gemv {

constexpr int kThreads = 256;  // 8 warps
constexpr int kWarps = kThreads / 32;
constexpr float kFp8Max = 448.f;

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

// Two E4M3 bytes -> one bf16x2 word with the exact value (incl. E4M3 subnormals).
// `sel` picks the bytes: 0x4140 -> bytes {0,1}, 0x4342 -> bytes {2,3}; each byte
// lands in the low byte of its 16-bit half. Placing the 7 magnitude bits at
// bf16 bits [4,11) gives value * 2^-120 (E4M3 subnormals become bf16 subnormals,
// still exact); one bf16x2 FMA by 2^120 restores the true value exactly, so the
// MMA products and fp32 sums stay far from the fp32 subnormal range.
//
// `mul` is the bf16x2 multiplier: 2^120 (0x7B80) for the plain value, or
// scale * 2^120 to fold a power-of-two block scale into the conversion (still
// exact: the product is the e4m3 value times a power of two, well inside the
// bf16 range for DeepSeek's UE8M0 scales).
__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t w, uint32_t sel, uint32_t mul = 0x7B807B80u) {
  const uint32_t t = __byte_perm(w, 0u, sel);
  const uint32_t biased = ((t & 0x007F007Fu) << 4) | ((t & 0x00800080u) << 8);
  uint32_t r;
  // Addend -0.0 keeps the product exact.
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(biased), "r"(mul), "r"(0x80008000u));
  return r;
}

// bf16x2 multiplier scale * 2^120, rounded to nearest even. Exact for power-of-two (UE8M0)
// scales; any other fp32 scale is rounded to bf16 (<= 2^-8 relative), and the FMA rounds the
// dequantized weight to bf16 (<= 2^-8), so each weight carries <= ~2^-7 relative error.
__device__ __forceinline__ uint32_t fold_multiplier(float scale) {
  const uint32_t u = __float_as_uint(scale * 0x1p120f);
  const uint32_t b = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
  return b | (b << 16);
}

// Pure register ops: not volatile, so the compiler may schedule loads ahead of them.
__device__ __forceinline__ void mma_bf16_16816(float (&d)[4], const uint32_t (&a)[4],
                                               uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_e4m3_16832(float (&d)[4], const uint32_t (&a)[4],
                                               uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  __trap();  // f8 path needs sm_89+
#endif
}

__device__ __forceinline__ uint64_t make_evict_first_policy() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
}

__device__ __forceinline__ uint2 ld_weight8(const uint8_t* p, uint64_t pol) {
  // Weights are immutable and streamed exactly once: bypass L1, evict-first in L2.
  // Not volatile and no memory clobber: the compiler may hoist/batch these loads.
  uint2 v;
  asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;\n"
      : "=r"(v.x), "=r"(v.y)
      : "l"(p), "l"(pol));
  return v;
}

// LB contiguous weight bytes of one row (LB = 8, 16 or 32) as LB/4 words.
template <int LB>
__device__ __forceinline__ void ld_weights(const uint8_t* p, uint64_t pol, uint32_t (&v)[LB / 4]) {
  if constexpr (LB == 8) {
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;\n"
        : "=r"(v[0]), "=r"(v[1])
        : "l"(p), "l"(pol));
  } else if constexpr (LB == 16) {
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
        : "l"(p), "l"(pol));
  } else {
    static_assert(LB == 32, "LB must be 8, 16 or 32");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    // 256-bit load; the L2 evict-first qualifier is accepted directly at this width.
    asm("ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
        : "l"(p));
#else
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
        : "l"(p), "l"(pol));
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
        : "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
        : "l"(p + 16), "l"(pol));
#endif
  }
}

// Activations are written by the previous kernel (possibly a PDL primary): use
// ordinary coherent loads, ordered after griddepcontrol.wait (memory clobber).
__device__ __forceinline__ uint4 ld_act16(const __nv_bfloat16* p) {
  return *reinterpret_cast<const uint4*>(p);
}
__device__ __forceinline__ uint2 ld_act8(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }

__device__ __forceinline__ void prefetch_l2(const void* p) {
  asm volatile("prefetch.global.L2::evict_last [%0];\n" ::"l"(p));
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ float silu_mul(float g, float u, float limit) {
  if (limit > 0.f) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  return g / (1.f + __expf(-g)) * u;
}

// Register words one unrolled step holds per thread (weights + activations).
template <int MT, int RT, bool F8, int LB>
__host__ __device__ constexpr int step_regs() {
  return RT * LB / 2 + MT * (F8 ? 4 : LB / 2);
}

template <int MT, int RT, bool F8, int LB>
__host__ __device__ constexpr int min_blocks_per_sm() {
  // 2 blocks/SM caps registers at 128/thread: only for the small accumulator sets.
  return (RT * MT <= 2 && LB == 8) ? 2 : 1;
}

// Instantiated variants (see dispatch below).
template <int MT, int RT, bool ACT, bool F8, int LB, bool FOLD>
__host__ __device__ constexpr bool variant_ok() {
  if (ACT && (RT & 1)) return false;
  if (F8) return LB == 8 && !FOLD && RT <= 2;
  if (!FOLD) return LB == 8 && RT == 2;
  if (RT == 4) return MT <= 2 && LB == 8;
  if (LB == 16) return MT <= 4;
  if (LB == 32) return MT <= 2;
  return true;
}

// ---------------------------------------------------------------------------
// Main kernel
//   MT   : token tiles of 8 (M <= 8*MT)
//   RT   : 16-row weight tiles per warp (ACT: first RT/2 gate tiles, last RT/2 up tiles)
//   ACT  : fused SwiGLU epilogue
//   F8   : e4m3 x e4m3 m16n8k32 path (p.xq / p.sx) instead of bf16 m16n8k16 (p.x)
//   LB   : contiguous weight bytes per lane and row per warp step (8, 16, 32);
//          a warp step covers 4 * LB of K. LB > 8 requires FOLD.
//   FOLD : power-of-two block scale folded into the FP8 -> BF16 conversion (MMAs
//          accumulate straight into acc); otherwise the fp32 scale multiplies the
//          per-32-block MMA result (exact for arbitrary fp32 scales).
// Block: 8 warps = KW (K split, runtime) x NW (row units).
// ---------------------------------------------------------------------------
template <int MT, int RT, bool ACT, bool F8, int LB, bool FOLD>
__global__ void __launch_bounds__(kThreads, (min_blocks_per_sm<MT, RT, F8, LB>()))
fp8_block_gemv_kernel(const Params p) {
  static_assert(variant_ok<MT, RT, ACT, F8, LB, FOLD>(), "variant not instantiated");
  constexpr int KS = 4 * LB;   // K per warp step
  constexpr int NWD = LB / 4;  // weight words per row per step
  constexpr int NXD = LB / 2;  // bf16x2 activation words per token per step
  extern __shared__ float smem_red[];
  __shared__ int s_is_last;

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;  // groupID: weight row within 8 / B-operand token within 8
  const int t = lane & 3;   // thread in group: K sub-slice / C-operand token pair

  const int kw = p.kw;
  const int nw = kWarps / kw;
  const int warp_n = warp % nw;
  const int warp_k = warp / nw;

  const int grp = blockIdx.z;
  const uint8_t* __restrict__ w = p.w + grp * p.w_gstride;
  const float* __restrict__ s = p.s + grp * p.s_gstride;

  constexpr int kOutTiles = ACT ? RT / 2 : RT;
  const int unit = blockIdx.x * nw + warp_n;
  const int out_base = unit * kOutTiles * 16;  // first output column of this warp

  // Weight row base of each tile.
  int row_base[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    if (ACT) {
      row_base[r] = (r < RT / 2) ? out_base + r * 16 : p.act_inter + out_base + (r - RT / 2) * 16;
    } else {
      row_base[r] = out_base + r * 16;
    }
  }

  // K range of this warp, in warp steps of KS (host guarantees K % KS == 0).
  const int st_total = p.K / KS;
  const int split = blockIdx.y * kw + warp_k;
  const int nsplit = gridDim.y * kw;
  const int st_begin = (int)(((long long)st_total * split) / nsplit);
  const int st_end = (int)(((long long)st_total * (split + 1)) / nsplit);

  // Per-thread weight row pointers (rows g and g+8 of each tile); lane t owns bytes [LB*t, LB*t+LB) of a step.
  const uint8_t* wrow_lo[RT];
  const uint8_t* wrow_hi[RT];
  bool row_ok_lo[RT], row_ok_hi[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    const int n_lo = row_base[r] + g;
    const int n_hi = n_lo + 8;
    row_ok_lo[r] = n_lo < p.N;
    row_ok_hi[r] = n_hi < p.N;
    wrow_lo[r] = w + (long long)(row_ok_lo[r] ? n_lo : 0) * p.K + LB * t;
    wrow_hi[r] = w + (long long)(row_ok_hi[r] ? n_hi : 0) * p.K + LB * t;
  }

  // PDL: prefetch the first weight chunk (independent of the previous kernel).
  if (st_begin < st_end) {
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      if (row_ok_lo[r]) prefetch_l2(wrow_lo[r] + st_begin * KS);
      if (row_ok_hi[r]) prefetch_l2(wrow_hi[r] + st_begin * KS);
    }
  }
  pdl_wait();
  pdl_launch_dependents();
  const uint64_t pol = make_evict_first_policy();

  // B-operand token rows (token g of each 8-token tile).
  const __nv_bfloat16* xrow[MT];
  const uint8_t* xqrow[MT];
  bool tok_ok[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const int tok = m * 8 + g;
    tok_ok[m] = tok < p.M;
    const int tk = tok_ok[m] ? tok : 0;
    if (F8) {
      xqrow[m] = p.xq + grp * p.xq_gstride + (long long)tk * p.ldxq + LB * t;
    } else {
      xrow[m] = p.x + grp * p.x_gstride + (long long)tk * p.ldx + LB * t;
    }
  }
  // C-operand tokens (2t, 2t+1 of each tile) for the f8 activation scales.
  const float* __restrict__ sxg = F8 ? p.sx + grp * p.sx_gstride : nullptr;

  float acc[RT][MT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[r][m][i] = 0.f;

  // Scale row per tile (tile rows lie in one 32-row scale block); lane t's K bytes lie in one 32-block.
  const float* srow[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r)
    srow[r] = s + (long long)(min(row_base[r], p.N - 1) >> 5) * p.s_ld + ((LB * t) >> 5);

  struct Step {
    uint32_t wl[RT][NWD], wh[RT][NWD];
    uint32_t xw[MT][F8 ? 2 : NXD];
    float sxv[MT][2];
  };

  auto load_step = [&](int st, Step& S) {
    const int off = st * KS;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      if (row_ok_lo[r]) {
        ld_weights<LB>(wrow_lo[r] + off, pol, S.wl[r]);
      } else {
#pragma unroll
        for (int q = 0; q < NWD; ++q) S.wl[r][q] = 0u;
      }
      if (row_ok_hi[r]) {
        ld_weights<LB>(wrow_hi[r] + off, pol, S.wh[r]);
      } else {
#pragma unroll
        for (int q = 0; q < NWD; ++q) S.wh[r][q] = 0u;
      }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if constexpr (F8) {
        const uint2 v = tok_ok[m] ? ld_act8(xqrow[m] + off) : make_uint2(0u, 0u);
        S.xw[m][0] = v.x;
        S.xw[m][1] = v.y;
        const int c0 = m * 8 + 2 * t;
        const int kb = off >> 5;
        S.sxv[m][0] = c0 < p.M ? sxg[(long long)kb * p.M + c0] : 0.f;
        S.sxv[m][1] = c0 + 1 < p.M ? sxg[(long long)kb * p.M + c0 + 1] : 0.f;
      } else {
#pragma unroll
        for (int h = 0; h < NXD / 4; ++h) {
          const uint4 v = tok_ok[m] ? ld_act16(xrow[m] + off + 8 * h) : make_uint4(0u, 0u, 0u, 0u);
          S.xw[m][4 * h + 0] = v.x;
          S.xw[m][4 * h + 1] = v.y;
          S.xw[m][4 * h + 2] = v.z;
          S.xw[m][4 * h + 3] = v.w;
        }
      }
    }
  };

  auto compute_step = [&](int st, const Step& S) {
    const int off = st * KS;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      // Scale of this lane's 32-block (FOLD, LB > 8: lanes may sit in different blocks).
      const float sc = __ldg(srow[r] + (off >> 5));
      if constexpr (F8) {
        // A fragment (m16n8k32, 8-bit): {row g k0-3, row g+8 k0-3, row g k16-19, row g+8 k16-19}
        // with logical k0-3 / k16-19 of lane t = physical bytes [8t, 8t+4) / [8t+4, 8t+8).
        const uint32_t a[4] = {S.wl[r][0], S.wh[r][0], S.wl[r][1], S.wh[r][1]};
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          float d[4] = {0.f, 0.f, 0.f, 0.f};
          mma_e4m3_16832(d, a, S.xw[m][0], S.xw[m][1]);
          const float s0 = sc * S.sxv[m][0], s1 = sc * S.sxv[m][1];
          acc[r][m][0] = fmaf(d[0], s0, acc[r][m][0]);
          acc[r][m][1] = fmaf(d[1], s1, acc[r][m][1]);
          acc[r][m][2] = fmaf(d[2], s0, acc[r][m][2]);
          acc[r][m][3] = fmaf(d[3], s1, acc[r][m][3]);
        }
      } else if constexpr (FOLD) {
        // Word q of the lane's LB bytes feeds MMA q (4 K elements per lane and row).
        const uint32_t mul = fold_multiplier(sc);
#pragma unroll
        for (int q = 0; q < NWD; ++q) {
          uint32_t a[4];
          a[0] = e4m3x2_to_bf16x2(S.wl[r][q], 0x4140, mul);
          a[1] = e4m3x2_to_bf16x2(S.wh[r][q], 0x4140, mul);
          a[2] = e4m3x2_to_bf16x2(S.wl[r][q], 0x4342, mul);
          a[3] = e4m3x2_to_bf16x2(S.wh[r][q], 0x4342, mul);
#pragma unroll
          for (int m = 0; m < MT; ++m) mma_bf16_16816(acc[r][m], a, S.xw[m][2 * q], S.xw[m][2 * q + 1]);
        }
      } else {
        // Exact mode (LB = 8): steps j = 0 (bytes 0..3) and j = 1 (bytes 4..7), fp32 scale after the MMA.
        uint32_t a0[4], a1[4];
        a0[0] = e4m3x2_to_bf16x2(S.wl[r][0], 0x4140);
        a0[1] = e4m3x2_to_bf16x2(S.wh[r][0], 0x4140);
        a0[2] = e4m3x2_to_bf16x2(S.wl[r][0], 0x4342);
        a0[3] = e4m3x2_to_bf16x2(S.wh[r][0], 0x4342);
        a1[0] = e4m3x2_to_bf16x2(S.wl[r][1], 0x4140);
        a1[1] = e4m3x2_to_bf16x2(S.wh[r][1], 0x4140);
        a1[2] = e4m3x2_to_bf16x2(S.wl[r][1], 0x4342);
        a1[3] = e4m3x2_to_bf16x2(S.wh[r][1], 0x4342);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          float d[4] = {0.f, 0.f, 0.f, 0.f};
          mma_bf16_16816(d, a0, S.xw[m][0], S.xw[m][1]);
          mma_bf16_16816(d, a1, S.xw[m][2], S.xw[m][3]);
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[r][m][i] = fmaf(d[i], sc, acc[r][m][i]);
        }
      }
    }
  };

  // U steps per iteration: all loads of an iteration are issued before its MMAs.
  constexpr int SR = step_regs<MT, RT, F8, LB>();
  constexpr int U = SR <= 12 ? 4 : (SR <= 24 ? 2 : 1);
  int st = st_begin;
  for (; st + U <= st_end; st += U) {
    Step S[U];
#pragma unroll
    for (int u = 0; u < U; ++u) load_step(st + u, S[u]);
#pragma unroll
    for (int u = 0; u < U; ++u) compute_step(st + u, S[u]);
  }
  for (; st < st_end; ++st) {
    Step S1;
    load_step(st, S1);
    compute_step(st, S1);
  }

  // In-block split-K reduction: warps with warp_k > 0 publish, warp_k == 0 sums.
  constexpr int kRegs = RT * MT * 4;
  if (kw > 1) {
    if (warp_k > 0) {
      float* dst = smem_red + ((warp_k - 1) * nw + warp_n) * kRegs * 32 + lane;
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
          for (int i = 0; i < 4; ++i) dst[((r * MT + m) * 4 + i) * 32] = acc[r][m][i];
    }
    __syncthreads();
    if (warp_k == 0) {
      for (int q = 1; q < kw; ++q) {
        const float* src = smem_red + ((q - 1) * nw + warp_n) * kRegs * 32 + lane;
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
          for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[r][m][i] += src[((r * MT + m) * 4 + i) * 32];
      }
    }
  }
  const bool owner = warp_k == 0;

  // Fragment element (r, m, i) -> weight row / token:
  //   acc[r][m][0..1] -> (row g, tokens 2t, 2t+1), acc[r][m][2..3] -> (row g+8, tokens 2t, 2t+1).
  if (gridDim.y > 1) {
    // Cross-block split-K: publish partials, the last block of this tile reduces.
    const long long part_stride = (long long)gridDim.z * p.M * p.N;
    float* part = p.ws + (long long)blockIdx.y * part_stride + (long long)grp * p.M * p.N;
    if (owner) {
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int row = row_base[r] + g + ((i & 2) ? 8 : 0);
            const int tok = m * 8 + 2 * t + (i & 1);
            if (row < p.N && tok < p.M) __stcg(part + (long long)tok * p.N + row, acc[r][m][i]);
          }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      unsigned int* cnt = p.counters + (long long)grp * gridDim.x + blockIdx.x;
      const unsigned int prev = atomicAdd(cnt, 1u);
      const int last = prev == gridDim.y - 1;
      if (last) atomicExch(cnt, 0u);  // every block of this tile has arrived: reset for the next launch
      s_is_last = last;
    }
    __syncthreads();
    if (!s_is_last || !owner) return;
    __threadfence();
    const float* base = p.ws + (long long)grp * p.M * p.N;
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int row = row_base[r] + g + ((i & 2) ? 8 : 0);
          const int tok = m * 8 + 2 * t + (i & 1);
          float v = 0.f;
          if (row < p.N && tok < p.M) {
            const float* q = base + (long long)tok * p.N + row;
            for (int sp = 0; sp < (int)gridDim.y; ++sp) v += __ldcg(q + sp * part_stride);
          }
          acc[r][m][i] = v;
        }
  }
  if (!owner) return;

  __nv_bfloat16* out = p.out + grp * p.o_gstride;
#pragma unroll
  for (int r = 0; r < kOutTiles; ++r) {
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int n = out_base + r * 16 + g + ((i & 2) ? 8 : 0);
        const int tok = m * 8 + 2 * t + (i & 1);
        if (n >= p.n_out || tok >= p.M) continue;
        float v = acc[r][m][i];
        if (ACT) v = silu_mul(v, acc[r + RT / 2][m][i], p.swiglu_limit);
        out[(long long)tok * p.ldo + n] = __float2bfloat16_rn(v);
      }
    }
  }
}

// Per-(token, 32-wide K block) activation quantization: bf16 -> e4m3, scale = amax / 448.
// One thread per 8 elements; the 4 threads of a 32-block are adjacent lanes.
__global__ void __launch_bounds__(256) quant_act_kernel(const __nv_bfloat16* __restrict__ x, long long ldx, int M,
                                                        int Ktot, uint8_t* __restrict__ xq, long long ldxq,
                                                        float* __restrict__ sx) {
  pdl_wait();
  pdl_launch_dependents();
  const int per_row = Ktot / 8;
  const long long total = (long long)M * per_row;
  const long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  const bool ok = idx < total;
  const int tok = ok ? (int)(idx / per_row) : 0;
  const int c8 = ok ? (int)(idx % per_row) : 0;
  float v[8];
  float amax = 0.f;
  if (ok) {
    const uint4 raw = *reinterpret_cast<const uint4*>(x + (long long)tok * ldx + c8 * 8);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(h[j]);
      v[2 * j] = f.x;
      v[2 * j + 1] = f.y;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  if (!ok) return;
  const float scale = amax > 0.f ? amax / kFp8Max : 1.f;
  const float inv = 1.f / scale;
  uint32_t packed[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const __nv_fp8x2_storage_t lo =
        __nv_cvt_float2_to_fp8x2(make_float2(v[4 * j] * inv, v[4 * j + 1] * inv), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi =
        __nv_cvt_float2_to_fp8x2(make_float2(v[4 * j + 2] * inv, v[4 * j + 3] * inv), __NV_SATFINITE, __NV_E4M3);
    packed[j] = (uint32_t)lo | ((uint32_t)hi << 16);
  }
  *reinterpret_cast<uint2*>(xq + (long long)tok * ldxq + c8 * 8) = make_uint2(packed[0], packed[1]);
  if ((c8 & 3) == 0) sx[(long long)(c8 >> 2) * M + tok] = scale;
}

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------

static int round_mt(int M) {
  const int need = (M + 7) / 8;
  if (need <= 1) return 1;
  if (need <= 2) return 2;
  if (need <= 4) return 4;
  return 8;  // 12-12 RTX PRO 6000: MT=6 ran slower than MT=8 on every V4.1 shape
}

void refresh_gridn(Config& c, int n_out) {
  const int out_tiles = c.act ? c.rt / 2 : c.rt;
  const int units = (n_out + out_tiles * 16 - 1) / (out_tiles * 16);
  const int nw = kWarps / c.kw;
  c.gridn = (units + nw - 1) / nw;
}

int default_lb(int mt, int K, bool f8, bool fold) {
  // 12-12 RTX PRO 6000 sweep (V4.1 shapes): 32 B lanes win at M <= 8, 16 B up to M = 32, 8 B above.
  if (f8 || !fold) return 8;
  if (mt == 1 && K % 128 == 0) return 32;
  if (mt <= 4 && K % 64 == 0) return 16;
  return 8;
}

void refresh_split(Config& c, int K, int groups, int num_sms, const Tune& tn, bool keep_kw) {
  // Steps of 4*lb K per warp; keep >= min_k_per_warp K elements per warp.
  const int steps = K / (4 * c.lb);
  int min_steps = tn.min_k_per_warp / (4 * c.lb);
  if (min_steps < 1) min_steps = 1;
  if (!keep_kw) {
    int kw = 1;
    while (kw * 2 <= kWarps && kw * 2 * min_steps <= steps) kw *= 2;
    c.kw = kw;
  }
  c.gridk = 1;
  // 12-12 sweep: the cross-block split only pays at M <= 8 on grids under half the SMs;
  // at larger M its fp32 partial traffic costs more than the parallelism gains.
  const int blocks = c.gridn * (groups > 0 ? groups : 1);
  const int target = tn.target_blocks_per_sm * num_sms;
  if (c.mt == 1 && blocks * 2 < num_sms) {
    int gk = (target + blocks - 1) / blocks;
    const int cap = steps / (c.kw * min_steps);
    if (gk > cap) gk = cap;
    if (gk > tn.max_gridk) gk = tn.max_gridk;
    c.gridk = gk < 1 ? 1 : gk;
  }
}

Config choose_config(int M, int n_out, int K, bool act, int num_sms, int groups, bool f8, bool fold, const Tune& tn) {
  // 12-11 RTX PRO 6000 profile: time grew ~linearly with M at fixed weight bytes because
  // narrow-N shapes ran only 16-56 blocks (2-3 warps per SM): latency-bound. Fill
  // the GPU with a cross-block split-K (now self-cleaning, no extra launches)
  // until gridn * groups * gridk >= target_blocks_per_sm * num_sms.
  Config c;
  c.mt = round_mt(M);
  c.act = act;
  c.f8 = f8;
  c.fold = fold && !f8;
  // One 16-row tile per warp (sweep winner for every non-SwiGLU shape); SwiGLU pairs gate/up tiles.
  c.rt = (act || (!c.f8 && !c.fold)) ? 2 : 1;
  c.lb = default_lb(c.mt, K, c.f8, c.fold);
  c.kw = 8;
  c.gridn = 1;
  refresh_split(c, K, groups, num_sms, tn, false);
  refresh_gridn(c, n_out);
  refresh_split(c, K, groups, num_sms, tn, true);
  return c;
}

size_t smem_bytes(const Config& c) {
  const int nw = kWarps / c.kw;
  return (size_t)(c.kw - 1) * nw * c.rt * c.mt * 4 * 32 * sizeof(float);
}

size_t workspace_floats(const Config& c, int groups, int M, int N) {
  return c.gridk > 1 ? (size_t)c.gridk * groups * M * N : 0;
}

template <int MT, int RT, bool ACT, bool F8, int LB, bool FOLD>
static cudaError_t launch_t(const Params& p, const Config& c, int groups, bool pdl, cudaStream_t st) {
  if constexpr (!variant_ok<MT, RT, ACT, F8, LB, FOLD>()) {
    return cudaErrorInvalidValue;
  } else {
    auto kern = fp8_block_gemv_kernel<MT, RT, ACT, F8, LB, FOLD>;
    const size_t smem = smem_bytes(c);
    if (smem > 48 * 1024) {
      int dev = 0;
      cudaGetDevice(&dev);
      static std::atomic<int> max_smem_set[16];
      const bool cacheable = dev >= 0 && dev < 16;
      if (!cacheable || (int)smem > max_smem_set[dev].load(std::memory_order_relaxed)) {
        cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (e != cudaSuccess) return e;
        if (cacheable) {
          int prev = max_smem_set[dev].load(std::memory_order_relaxed);
          while ((int)smem > prev && !max_smem_set[dev].compare_exchange_weak(prev, (int)smem)) {}
        }
      }
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(c.gridn, c.gridk, groups);
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, kern, p);
  }
}

template <int MT, int RT, bool ACT, bool F8>
static cudaError_t dispatch_lb(const Params& p, const Config& c, int groups, bool pdl, cudaStream_t st) {
  if (F8 || !c.fold) {
    if (c.lb != 8) return cudaErrorInvalidValue;
    return launch_t<MT, RT, ACT, F8, 8, false>(p, c, groups, pdl, st);
  }
  switch (c.lb) {
    case 8: return launch_t<MT, RT, ACT, F8, 8, !F8>(p, c, groups, pdl, st);
    case 16: return launch_t<MT, RT, ACT, F8, 16, !F8>(p, c, groups, pdl, st);
    case 32: return launch_t<MT, RT, ACT, F8, 32, !F8>(p, c, groups, pdl, st);
    default: return cudaErrorInvalidValue;
  }
}

template <int MT, bool ACT, bool F8>
static cudaError_t dispatch_rt(const Params& p, const Config& c, int groups, bool pdl, cudaStream_t st) {
  switch (c.rt) {
    case 1: return dispatch_lb<MT, 1, ACT, F8>(p, c, groups, pdl, st);
    case 2: return dispatch_lb<MT, 2, ACT, F8>(p, c, groups, pdl, st);
    case 4: return dispatch_lb<MT, 4, ACT, F8>(p, c, groups, pdl, st);
    default: return cudaErrorInvalidValue;
  }
}

template <bool ACT, bool F8>
static cudaError_t dispatch_mt(const Params& p, const Config& c, int groups, bool pdl, cudaStream_t st) {
  switch (c.mt) {
    case 1: return dispatch_rt<1, ACT, F8>(p, c, groups, pdl, st);
    case 2: return dispatch_rt<2, ACT, F8>(p, c, groups, pdl, st);
    case 4: return dispatch_rt<4, ACT, F8>(p, c, groups, pdl, st);
    case 6: return dispatch_rt<6, ACT, F8>(p, c, groups, pdl, st);
    case 8: return dispatch_rt<8, ACT, F8>(p, c, groups, pdl, st);
    default: return cudaErrorInvalidValue;
  }
}

cudaError_t launch(const Params& p_in, const Config& c, int groups, bool pdl, cudaStream_t st) {
  Params p = p_in;
  p.kw = c.kw;
  if (p.M < 1 || p.M > 64 || (p.K & 31) || (p.N & 15)) return cudaErrorInvalidValue;
  if (p.K % (4 * c.lb)) return cudaErrorInvalidValue;
  if (c.act && (c.rt & 1)) return cudaErrorInvalidValue;
  if (c.gridk > 1 && (p.ws == nullptr || p.counters == nullptr)) return cudaErrorInvalidValue;
  if (c.f8 && (p.xq == nullptr || p.sx == nullptr)) return cudaErrorInvalidValue;
  if (!c.f8 && p.x == nullptr) return cudaErrorInvalidValue;
  if (c.act) return c.f8 ? dispatch_mt<true, true>(p, c, groups, pdl, st) : dispatch_mt<true, false>(p, c, groups, pdl, st);
  return c.f8 ? dispatch_mt<false, true>(p, c, groups, pdl, st) : dispatch_mt<false, false>(p, c, groups, pdl, st);
}

cudaError_t launch_quant(const __nv_bfloat16* x, long long ldx, int M, int Ktot, uint8_t* xq, long long ldxq,
                         float* sx, bool pdl, cudaStream_t st) {
  if (Ktot % 32 || ldx % 8 || ldxq % 8) return cudaErrorInvalidValue;
  const long long total = (long long)M * (Ktot / 8);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)((total + 255) / 256));
  cfg.blockDim = dim3(256);
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  return cudaLaunchKernelEx(&cfg, quant_act_kernel, x, ldx, M, Ktot, xq, ldxq, sx);
}

}  // namespace sm120gemv
