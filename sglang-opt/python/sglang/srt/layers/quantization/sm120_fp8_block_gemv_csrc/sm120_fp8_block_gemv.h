#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stddef.h>
#include <stdint.h>

namespace sm120gemv {

struct Params {
  // BF16 activations (bf16 path).
  const __nv_bfloat16* x;  // [M, ldx] (+ group offset x_gstride elements)
  long long ldx;
  long long x_gstride;
  // FP8 activations (f8 path): xq E4M3 [M, ldxq] (+ group offset xq_gstride bytes),
  // per-(token, 32-wide K block) FP32 scales sx laid out [Ktot/32][M] (+ sx_gstride elements).
  const uint8_t* xq;
  long long ldxq;
  long long xq_gstride;
  const float* sx;
  long long sx_gstride;
  const uint8_t* w;        // E4M3 [G][N][K]
  long long w_gstride;     // bytes between groups
  const float* s;          // [G][ceil(N/32)][s_ld]
  long long s_gstride;
  int s_ld;                // = K / 32
  __nv_bfloat16* out;      // [M, ldo] (+ group offset o_gstride elements)
  long long ldo;
  long long o_gstride;
  // Cross-block split-K (gridk > 1): fp32 partials [gridk][G][M][N] (no zeroing needed)
  // and per-tile arrival counters [G][gridn] that must be zero before the first launch;
  // the last-arriving block reduces the partials in split order (deterministic) and
  // resets its counter, so the workspace is self-cleaning across launches.
  float* ws;
  unsigned int* counters;
  int M, N, K;             // N = weight rows (ACT: 2 * n_out)
  int n_out;               // output columns per group
  int act_inter;           // ACT: up rows start here (= n_out)
  float swiglu_limit;      // ACT: clamp (<= 0 disables)
  int kw;                  // warps splitting K inside a block (1,2,4,8)
};

struct Config {
  int mt;     // token tiles of 8
  int rt;     // 16-row weight tiles per warp (1: non-ACT only, 2, 4: mt <= 2 only)
  int kw;     // in-block K split
  int gridk;  // cross-block K split (self-cleaning partials + last-block reduction)
  int gridn;  // blocks along N
  bool act;   // fused SwiGLU
  bool f8;    // FP8 x FP8 mma.m16n8k32 path (activations pre-quantized per 32-K block)
  bool fold;  // bf16 path: power-of-two weight scales folded into the dequant (else exact fp32 scales)
  int lb;     // weight bytes per lane and row per warp step: 8, 16 or 32 (16/32 need fold)
};

struct Tune {
  int target_blocks_per_sm = 1;  // M <= 8, grid < SMs/2: grow gridk until gridn * groups * gridk >= this * num_sms
  int min_k_per_warp = 128;      // minimum K elements per warp (in-block and cross-block split)
  int max_gridk = 16;
};

Config choose_config(int M, int n_out, int K, bool act, int num_sms, int groups = 1, bool f8 = false,
                     bool fold = true, const Tune& t = Tune());
int default_lb(int mt, int K, bool f8, bool fold);
// Recompute gridn after overriding rt or kw; recompute kw (unless keep_kw) and gridk after overriding lb.
void refresh_gridn(Config& c, int n_out);
void refresh_split(Config& c, int K, int groups, int num_sms, const Tune& t, bool keep_kw);
size_t smem_bytes(const Config& c);
size_t workspace_floats(const Config& c, int groups, int M, int N);
cudaError_t launch(const Params& p, const Config& c, int groups, bool pdl, cudaStream_t st);
// x [M, ldx] bf16 (Ktot columns) -> xq [M, ldxq] e4m3, sx [Ktot/32][M] fp32 (scale = amax/448).
cudaError_t launch_quant(const __nv_bfloat16* x, long long ldx, int M, int Ktot, uint8_t* xq, long long ldxq,
                         float* sx, bool pdl, cudaStream_t st);

}  // namespace sm120gemv
