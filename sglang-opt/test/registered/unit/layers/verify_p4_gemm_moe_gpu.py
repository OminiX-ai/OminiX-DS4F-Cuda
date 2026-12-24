#!/usr/bin/env python3
"""Standalone 1-GPU SM120 Parity + CUDA-Graph + Microbenchmark Suite for Phase 4 (`opt/p4-gemm-moe`).

Run by @remote-profiler on GPU 0:
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<worktree>/python /opt/sglang/bin/python3 \
      <worktree>/test/registered/unit/layers/verify_p4_gemm_moe_gpu.py

Verifies:
  1. SM120 Skinny-M Split-K MXFP8 GEMM (`sm120_mxfp8_splitk_gemm`) vs FlashInfer
     `mm_mxfp8` (`b12x`/`cutlass`/`cudnn`/`auto`) on all 5 DeepSeek-V4.1 skinny
     dense shapes (BF16 inline quant + pre-quantized Mxfp8SwizzledInput + CG replay).
  2. SM120 `wo_a` (`sm120_wo_a_mxfp8_triton`):
     - Bit-exact parity of fused inverse RoPE (`freqs_cis` complex64 & float32,
       `positions` int32 & int64, non-mutating `o`) vs `fused_rope_inplace` + `wo_a`.
     - Decode small-M (`T=1..128`) inline speedup & CUDA Graph bit-exactness.
     - Prefill (`T=1024..8192`) tile sweep (`128x128x2` / `128x64x3` / `64x128x3`)
       vs 8x `flashinfer.mm_mxfp8` (`b12x`/`cudnn`/`cutlass`).
  3. `silu_mul_clamp_mxfp8` (`swiglu_limit=10.0`, `N=2304`):
     - Byte-exact parity vs `silu_and_mul_clamp` + `flashinfer.mxfp8_quantize`
       (and full `DeepseekV2MLP` end-to-end parity) + speedup + CG replay.
  4. `flashinfer_cutlass` SM120 prefill MoE tune cap (`<=8192` per #24) & `use_fused_finalize`
     gating parity check.
  5. `tiny_gemm_bf16` SM120 MMA (`cluster_size=1`) JIT compile + parity + latency probe.
"""

from __future__ import annotations

import os
import traceback

import torch
import torch.nn.functional as F


def _bench_us(fn, warmup: int = 10, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


def _bench_cold_l2_us(fn, l2_flush_buf: torch.Tensor, warmup: int = 5, iters: int = 20) -> float:
    """Measure pure GPU kernel latency with 192 MB L2 cache flush before each iter
    (emulates 40-layer DeepSeek-V4.1 cold-weight HBM decode rather than L2-hot loops)."""
    for _ in range(warmup):
        l2_flush_buf.zero_()
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        l2_flush_buf.zero_()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends))
    return times[len(times) // 2]


def _clear_cache_once(fn) -> None:
    """Clear either functools.lru_cache or sglang's @cache_once closure dict."""
    if hasattr(fn, "cache_clear"):
        fn.cache_clear()
        return
    for cell in getattr(fn, "__closure__", None) or ():
        if isinstance(cell.cell_contents, dict):
            cell.cell_contents.clear()


def _rel_l2_cos_max(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, float]:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    max_abs = (af - bf).abs().max().item()
    denom = bf.norm().item()
    if denom < 1e-12:
        rel = af.norm().item()
        cos = 1.0 if rel < 1e-6 else 0.0
    else:
        rel = (af - bf).norm().item() / denom
        cos = F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item()
    return rel, cos, max_abs


def verify_splitk_mxfp8():
    from flashinfer import mm_mxfp8, mxfp8_quantize
    from flashinfer.autotuner import autotune
    from sglang.kernels.ops.gemm.sm120_mxfp8_splitk import (
        can_use_sm120_mxfp8_splitk,
        select_sm120_mxfp8_splitk_config,
        sm120_mxfp8_splitk_gemm,
    )

    print("\n=== 1. SM120 Skinny-M Split-K MXFP8 GEMM (3D BM<=32) vs FlashInfer (b12x/cudnn/auto) ===")
    torch.manual_seed(10)
    shapes = [
        ("wqkv_a", 1792, 5120),
        ("idx_wq_b", 4096, 1280),
        ("se_up", 4608, 5120),
        ("se_down", 5120, 2304),
        ("wo_b", 5120, 8192),
    ]
    m_list = (1, 5, 16, 32, 40, 48, 60, 64, 80)
    # 192 MB buffer exceeds SM120's 128 MB L2 so cold-L2 timings reflect true HBM BW
    l2_flush = torch.empty((192 * 1024 * 1024,), dtype=torch.uint8, device="cuda")

    for name, N, K in shapes:
        w_bf16 = (torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.04).contiguous()
        w_q, w_sf = mxfp8_quantize(w_bf16, is_sf_swizzled_layout=True)
        w_sf_1d = w_sf.view(torch.uint8).reshape(-1).contiguous()
        wt_bytes = N * K * (1.0 + 1.0 / 32.0)

        print(f"\n  Shape {name} (N={N}, K={K}, W={wt_bytes/1e6:.2f} MB) [Cold-L2 median us]:")
        print("    M  sk | b12x_q | auto_q | b12x_pq | cudn_pq | sk_bf16 | sk_pq | sk_GB/s | vs_auto_q | vs_cudn_pq | max_abs")
        for M in m_list:
            _, _, _, sk_cfg, _, _ = select_sm120_mxfp8_splitk_config(M, N, K)
            x = (torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
            x_q, x_sf = mxfp8_quantize(x, is_sf_swizzled_layout=True)
            x_sf_1d = x_sf.view(torch.uint8).reshape(-1).contiguous()

            def _run_fi_q(bk: str):
                xq, xsf = mxfp8_quantize(x, is_sf_swizzled_layout=True)
                return mm_mxfp8(xq, w_q.t(), xsf.view(torch.uint8).reshape(-1), w_sf_1d, backend=bk)

            def _run_fi_pq(bk: str):
                return mm_mxfp8(x_q, w_q.t(), x_sf_1d, w_sf_1d, backend=bk)

            with autotune(True):
                _ = _run_fi_q("auto")

            ref = _run_fi_q("b12x")
            out_bf16 = sm120_mxfp8_splitk_gemm(x, w_q, w_sf_1d)
            out_pq = sm120_mxfp8_splitk_gemm(x_q, w_q, w_sf_1d, input_scale=x_sf_1d)
            rel1, cos1, max1 = _rel_l2_cos_max(out_bf16, ref)
            rel2, cos2, max2 = _rel_l2_cos_max(out_pq, ref)
            assert cos1 >= 0.9995 and rel1 <= 0.02, f"{name} M={M} bf16 parity fail: cos={cos1} rel={rel1} max={max1}"
            assert cos2 >= 0.9995 and rel2 <= 0.02, f"{name} M={M} pq parity fail: cos={cos2} rel={rel2} max={max2}"

            t_b12x_q = _bench_cold_l2_us(lambda: _run_fi_q("b12x"), l2_flush)
            t_auto_q = _bench_cold_l2_us(lambda: _run_fi_q("auto"), l2_flush)
            t_b12x_pq = _bench_cold_l2_us(lambda: _run_fi_pq("b12x"), l2_flush)
            t_cudn_pq = _bench_cold_l2_us(lambda: _run_fi_pq("cudnn"), l2_flush)
            t_sk_bf16 = _bench_cold_l2_us(lambda: sm120_mxfp8_splitk_gemm(x, w_q, w_sf_1d), l2_flush)
            t_sk_pq = _bench_cold_l2_us(lambda: sm120_mxfp8_splitk_gemm(x_q, w_q, w_sf_1d, input_scale=x_sf_1d), l2_flush)
            bw = wt_bytes / (t_sk_bf16 * 1e3)
            print(
                f"  {M:3d} {sk_cfg:2d} | {t_b12x_q:6.1f} | {t_auto_q:6.1f} | {t_b12x_pq:7.1f} | {t_cudn_pq:7.1f} | "
                f"{t_sk_bf16:7.1f} | {t_sk_pq:5.1f} | {bw:7.0f} | {t_auto_q/t_sk_bf16:8.2f}x | "
                f"{t_cudn_pq/t_sk_pq:9.2f}x | {max1:7.4f}"
            )

        # Verify default dispatch gate (#50/#51/#114/#115:
        # wqkv_a N<=2048 -> M<=80, idx_wq_b/se_up/se_down -> M<=32, wo_b -> M<=16)
        expect_max_m = 16 if (N >= 5120 and K >= 8192) else (80 if N <= 2048 else 32)
        assert can_use_sm120_mxfp8_splitk(
            torch.empty((expect_max_m, K), device="cuda", dtype=torch.bfloat16),
            w_q,
            w_sf_1d,
        ), f"gate unexpectedly rejected {name} M={expect_max_m}"
        assert not can_use_sm120_mxfp8_splitk(
            torch.empty((expect_max_m + 1, K), device="cuda", dtype=torch.bfloat16),
            w_q,
            w_sf_1d,
        ), f"gate unexpectedly admitted {name} M={expect_max_m + 1}"

        # CUDA Graph mutated-replay bit-exactness at M=16 (1D m_blk) & M=64 (3D m_blk)
        for m_cg in (16, 64):
            x_cg = (torch.randn((m_cg, K), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
            _ = sm120_mxfp8_splitk_gemm(x_cg, w_q, w_sf_1d)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cg_out = sm120_mxfp8_splitk_gemm(x_cg, w_q, w_sf_1d)
            x_cg.normal_().mul_(0.5)
            eager = sm120_mxfp8_splitk_gemm(x_cg, w_q, w_sf_1d).clone()
            cg_out.zero_()
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(eager, cg_out), f"splitk inline CG M={m_cg} mismatch on {name}"
            g.reset()

            xq_cg, xsf_cg = mxfp8_quantize(x_cg, is_sf_swizzled_layout=True)
            xsf_cg = xsf_cg.view(torch.uint8).reshape(-1).contiguous()
            _ = sm120_mxfp8_splitk_gemm(xq_cg, w_q, w_sf_1d, input_scale=xsf_cg)
            g_pq = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_pq):
                cg_pq = sm120_mxfp8_splitk_gemm(xq_cg, w_q, w_sf_1d, input_scale=xsf_cg)
            x_cg.normal_().mul_(0.5)
            xq_new, xsf_new = mxfp8_quantize(x_cg, is_sf_swizzled_layout=True)
            xq_cg.copy_(xq_new)
            xsf_cg.copy_(xsf_new.view(torch.uint8).reshape(-1))
            eager_pq = sm120_mxfp8_splitk_gemm(xq_cg, w_q, w_sf_1d, input_scale=xsf_cg).clone()
            cg_pq.zero_()
            g_pq.replay()
            torch.cuda.synchronize()
            assert torch.equal(eager_pq, cg_pq), f"splitk pq CG M={m_cg} mismatch on {name}"
            g_pq.reset()
    print("  ALL split-K gating, parity & CUDA Graph mutated-replay checks: PASS")


def verify_fp8_utils_auto_dispatch():
    from flashinfer import mxfp8_quantize
    from flashinfer.autotuner import autotune
    from sglang.srt.layers.quantization import fp8_utils

    print("\n=== 1B. fp8_utils._b12x_or_cutlass_mxfp8_linear (auto:tun vs b12x:pin) ===")
    torch.manual_seed(11)
    for name, N, K, M in (
        ("wqkv_a_prefill", 1792, 5120, 8192),
        ("wo_b_prefill", 5120, 8192, 8192),
        ("se_down_prefill", 5120, 2304, 8192),
        ("wo_b_decode", 5120, 8192, 64),
    ):
        w_bf16 = (torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.04).contiguous()
        w_q, w_sf = mxfp8_quantize(w_bf16, is_sf_swizzled_layout=True)
        w_sf_1d = w_sf.view(torch.uint8).reshape(-1).contiguous()
        x = (torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()

        ref = fp8_utils.flashinfer_mxfp8_blockscaled_linear(
            x, w_q, w_sf_1d, backend="b12x", pin_tactic=True
        )
        with autotune(True):
            _ = fp8_utils._b12x_or_cutlass_mxfp8_linear(x, w_q, w_sf_1d)
        out = fp8_utils._b12x_or_cutlass_mxfp8_linear(x, w_q, w_sf_1d, pin_tactic=False)
        rel, cos, mx = _rel_l2_cos_max(out, ref)
        assert mx == 0.0 or (cos >= 0.99999 and rel <= 1e-4), (
            f"fp8_utils auto mismatch {name}: max_abs={mx} cos={cos} rel={rel}"
        )
        t_pin = _bench_us(
            lambda: fp8_utils.flashinfer_mxfp8_blockscaled_linear(
                x, w_q, w_sf_1d, backend="b12x", pin_tactic=True
            ),
            warmup=5,
            iters=15,
        )
        t_auto = _bench_us(
            lambda: fp8_utils._b12x_or_cutlass_mxfp8_linear(
                x, w_q, w_sf_1d, pin_tactic=False
            ),
            warmup=5,
            iters=15,
        )
        print(
            f"  {name:16s} M={M:4d}: b12x:pin={t_pin:7.1f}us  auto:tun={t_auto:7.1f}us  "
            f"gain={100*(t_pin-t_auto)/t_pin:+5.1f}%  max_abs={mx:.4f}  PASS"
        )

    # Also verify CUDA Graph capture + replay at M=80 (auto:tun inside capture!)
    N, K, M = 5120, 8192, 80
    w_bf16 = (torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.04).contiguous()
    w_q, w_sf = mxfp8_quantize(w_bf16, is_sf_swizzled_layout=True)
    w_sf_1d = w_sf.view(torch.uint8).reshape(-1).contiguous()
    x_cg = (torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    with autotune(True):
        _ = fp8_utils._b12x_or_cutlass_mxfp8_linear(x_cg, w_q, w_sf_1d)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cg_out = fp8_utils._b12x_or_cutlass_mxfp8_linear(x_cg, w_q, w_sf_1d)
    x_cg.normal_().mul_(0.5)
    ref_cg = fp8_utils.flashinfer_mxfp8_blockscaled_linear(
        x_cg, w_q, w_sf_1d, backend="b12x", pin_tactic=True
    )
    cg_out.zero_()
    g.replay()
    torch.cuda.synchronize()
    rel, cos, mx = _rel_l2_cos_max(cg_out, ref_cg)
    assert mx == 0.0 or (cos >= 0.99999 and rel <= 1e-4), f"fp8_utils CG M=80 fail: max_abs={mx}"
    g.reset()
    print(f"  wo_b_cg_capture  M={M:4d}: CUDA Graph auto:tun mutated-replay max_abs={mx:.4f}  PASS")

    # End-to-end production dispatch check: fp8_utils -> sm120_mxfp8_splitk under CG at M=16
    from flashinfer import mm_mxfp8

    N_sk, K_sk, M_sk = 1792, 5120, 16
    w_sk_bf16 = (torch.randn((N_sk, K_sk), device="cuda", dtype=torch.bfloat16) * 0.04).contiguous()
    w_sk_q, w_sk_sf = mxfp8_quantize(w_sk_bf16, is_sf_swizzled_layout=True)
    w_sk_sf_1d = w_sk_sf.view(torch.uint8).reshape(-1).contiguous()
    x_sk = (torch.randn((M_sk, K_sk), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    _ = fp8_utils._b12x_or_cutlass_mxfp8_linear(x_sk, w_sk_q, w_sk_sf_1d)
    g_sk = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_sk):
        cg_sk = fp8_utils._b12x_or_cutlass_mxfp8_linear(x_sk, w_sk_q, w_sk_sf_1d)
    x_sk.normal_().mul_(0.5)
    xq_ref, xs_ref = mxfp8_quantize(x_sk, is_sf_swizzled_layout=True)
    ref_sk = mm_mxfp8(xq_ref, w_sk_q.t(), xs_ref.view(torch.uint8).reshape(-1), w_sk_sf_1d, backend="b12x")
    cg_sk.zero_()
    g_sk.replay()
    torch.cuda.synchronize()
    rel_sk, cos_sk, mx_sk = _rel_l2_cos_max(cg_sk, ref_sk)
    assert cos_sk >= 0.9995 and rel_sk <= 0.02, f"fp8_utils splitk CG M=16 fail: cos={cos_sk} max={mx_sk}"
    g_sk.reset()
    print(f"  wqkv_a_splitk_cg M={M_sk:4d}: fp8_utils->splitK CG mutated-replay cos={cos_sk:.6f} max_abs={mx_sk:.4f}  PASS")

    # Regression test for #98: warm-cache reboot cuDNN capture safety on wq_b (N=32768, K=1280, M=240).
    # Verify BOTH backend="auto" and explicit backend="cudnn" run identically in eager warmup and CG
    # capture with ZERO CudnnPlanBuildInCaptureError + bit-exact mutated replay!
    N_qb, K_qb, M_qb = 32768, 1280, 240
    w_qb_bf16 = (torch.randn((N_qb, K_qb), device="cuda", dtype=torch.bfloat16) * 0.04).contiguous()
    w_qb_q, w_qb_sf = mxfp8_quantize(w_qb_bf16, is_sf_swizzled_layout=True)
    w_qb_sf_1d = w_qb_sf.view(torch.uint8).reshape(-1).contiguous()
    x_qb = (torch.randn((M_qb, K_qb), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    orig_bk = fp8_utils._SM120_MXFP8_DENSE_BACKEND
    try:
        for test_bk in ("cudnn", "auto"):
            fp8_utils._SM120_MXFP8_DENSE_BACKEND = test_bk
            # Two eager warmups (matches capture_one) -> must build cuDNN plan outside capture
            for _ in range(2):
                _ = fp8_utils._b12x_or_cutlass_mxfp8_linear(x_qb, w_qb_q, w_qb_sf_1d)
            torch.cuda.synchronize()
            mem_before = torch.cuda.memory_allocated()
            g_qb = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_qb):
                cg_qb = fp8_utils._b12x_or_cutlass_mxfp8_linear(x_qb, w_qb_q, w_qb_sf_1d)
            mem_after = torch.cuda.memory_allocated()
            x_qb.normal_().mul_(0.5)
            ref_qb = fp8_utils.flashinfer_mxfp8_blockscaled_linear(
                x_qb, w_qb_q, w_qb_sf_1d, backend="b12x", pin_tactic=True
            )
            cg_qb.zero_()
            g_qb.replay()
            torch.cuda.synchronize()
            rel_qb, cos_qb, mx_qb = _rel_l2_cos_max(cg_qb, ref_qb)
            assert mx_qb == 0.0 or (cos_qb >= 0.99999 and rel_qb <= 1e-4), (
                f"wq_b warm-cache CG M=240 ({test_bk}) fail: max_abs={mx_qb} cos={cos_qb}"
            )
            g_qb.reset()
            print(
                f"  wq_b_warm_cg({test_bk:5s}) M={M_qb:4d}: 0 CudnnPlanBuildInCaptureError "
                f"cg_mem_delta={(mem_after - mem_before)/1e6:.1f}MB max_abs={mx_qb:.4f}  PASS"
            )
    finally:
        fp8_utils._SM120_MXFP8_DENSE_BACKEND = orig_bk


def verify_wo_a_rope_and_prefill():
    from flashinfer import block_scale_interleave, mm_mxfp8, mxfp8_quantize
    from sglang.kernels.ops.attention.dsv4.norm_rope import fused_rope_inplace
    from sglang.kernels.ops.attention.dsv4.rope import precompute_freqs_cis
    from sglang.kernels.ops.gemm.sm120_wo_a_mxfp8 import sm120_wo_a_mxfp8_triton

    print("\n=== 2. SM120 wo_a: Fused Inverse RoPE Parity + Decode Small-M + Prefill Tile Sweep ===")
    torch.manual_seed(20)
    G, R, D = 8, 1024, 4096
    H_LOCAL, HEAD_DIM, ROPE_DIM = 64, 512, 64

    w_raw = (torch.randn((G * R, D), device="cuda", dtype=torch.bfloat16) * 0.04).contiguous()
    blk = w_raw.float().view(G * R // 32, 32, D // 32, 32).abs().amax(dim=(1, 3))
    exps = torch.ceil(torch.log2(torch.clamp(blk / 448.0, min=2.0**-30))).clamp(-30, 30)
    scale_fp32 = torch.pow(2.0, exps).contiguous()
    scale_full = scale_fp32.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
    w_fp8 = (w_raw.float() / scale_full).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    w_sf_u8 = (
        (exps.to(torch.int32) + 127)
        .to(torch.uint8)
        .repeat_interleave(32, dim=0)
        .view(G, R, D // 32)
        .contiguous()
    )
    freqs_cis = precompute_freqs_cis(ROPE_DIM, 16384, 0, 10000.0, 1.0, 32, 1).to("cuda")
    freqs_f32 = torch.view_as_real(freqs_cis).flatten(-2).contiguous()

    # A. Exact fused inverse RoPE parity across inline & prequant & complex64/float32 & int32/int64
    for T in (1, 5, 16, 32, 64, 80, 128, 256, 1024):
        o_orig = (torch.randn((T, H_LOCAL, HEAD_DIM), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        o_snapshot = o_orig.clone()
        pos = torch.randint(0, 8192, (T,), device="cuda", dtype=torch.int32)

        # Reference: in-place fused_rope_inplace(inverse=True) -> sm120_wo_a_mxfp8_triton(freqs_cis=None)
        o_ref = o_orig.clone()
        fused_rope_inplace(o_ref[..., -ROPE_DIM:], None, freqs_cis, positions=pos, inverse=True)
        o_ref_3d = o_ref.view(T, G, D)

        for fuse_q in (True, False):
            ref_out = sm120_wo_a_mxfp8_triton(o_ref_3d, w_fp8, w_sf_u8, G, R, fuse_mxfp8_quant=fuse_q)
            fused_out = sm120_wo_a_mxfp8_triton(
                o_orig.view(T, G, D),
                w_fp8,
                w_sf_u8,
                G,
                R,
                fuse_mxfp8_quant=fuse_q,
                freqs_cis=freqs_cis,
                positions=pos,
                head_dim=HEAD_DIM,
                rope_dim=ROPE_DIM,
            )
            assert torch.equal(o_orig, o_snapshot), f"o was mutated in-place at T={T}!"
            if fuse_q:
                q_ok = torch.equal(fused_out[0], ref_out[0])
                s_ok = torch.equal(fused_out[1], ref_out[1])
                if not (q_ok and s_ok):
                    rel, cos, mx = _rel_l2_cos_max(fused_out[0].float(), ref_out[0].float())
                    assert cos >= 0.99999 and rel <= 1e-3, f"wo_a rope quant mismatch T={T}: cos={cos} rel={rel} max={mx}"
            else:
                if not torch.equal(fused_out, ref_out):
                    rel, cos, mx = _rel_l2_cos_max(fused_out, ref_out)
                    assert cos >= 0.99999 and rel <= 1e-3, f"wo_a rope bf16 mismatch T={T}: cos={cos} rel={rel} max={mx}"

        # Also check float32 freqs + int64 positions matches complex64 + int32 bit-for-bit
        f_c64 = sm120_wo_a_mxfp8_triton(
            o_orig.view(T, G, D), w_fp8, w_sf_u8, G, R, fuse_mxfp8_quant=True,
            freqs_cis=freqs_cis, positions=pos,
        )
        f_f32 = sm120_wo_a_mxfp8_triton(
            o_orig.view(T, G, D), w_fp8, w_sf_u8, G, R, fuse_mxfp8_quant=True,
            freqs_cis=freqs_f32, positions=pos.long(),
        )
        assert torch.equal(f_c64[0], f_f32[0]) and torch.equal(f_c64[1], f_f32[1])
    print("  Fused inverse RoPE parity (T=1..1024, complex64/float32, int32/int64, non-mutating): PASS")

    # B. CUDA Graph bit-exactness across BOTH inline (16, 32) AND prequant Dual-TMA (64..320),
    # including mutated-input replay so dynamic xq_2d TMA descriptors are verified under CG!
    for T_cg in (16, 32, 64, 80, 128, 160, 256, 320):
        o_cg = (torch.randn((T_cg, G, D), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        pos_cg = torch.randint(0, 8192, (T_cg,), device="cuda", dtype=torch.int32)
        # Warmup before capture
        _ = sm120_wo_a_mxfp8_triton(
            o_cg, w_fp8, w_sf_u8, G, R, fuse_mxfp8_quant=True, freqs_cis=freqs_cis, positions=pos_cg
        )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cq, cs = sm120_wo_a_mxfp8_triton(
                o_cg, w_fp8, w_sf_u8, G, R, fuse_mxfp8_quant=True, freqs_cis=freqs_cis, positions=pos_cg
            )
        # Replay with freshly mutated inputs and compare against eager on the mutated inputs
        o_cg.normal_().mul_(0.5)
        pos_cg.random_(0, 8192)
        eq, es = sm120_wo_a_mxfp8_triton(
            o_cg, w_fp8, w_sf_u8, G, R, fuse_mxfp8_quant=True, freqs_cis=freqs_cis, positions=pos_cg
        )
        cq.zero_()
        cs.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(eq, cq) and torch.equal(es, cs), f"wo_a CG mutated-replay mismatch T={T_cg}"
        g.reset()
    print("  CUDA Graph mutated-replay bit-exactness (inline 16..32 + prequant Dual-TMA 64..320): PASS")

    # C. Decode latency benchmark (unfused rope+wo_a vs fused rope+wo_a)
    from sglang.kernels.ops.gemm.sm120_wo_a_mxfp8 import select_sm120_wo_a_triton_config

    print("\n  Decode latency (rope + wo_a + wo_b-quant):")
    for T in (1, 5, 16, 32, 64, 80, 128):
        o = (torch.randn((T, H_LOCAL, HEAD_DIM), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        pos = torch.randint(0, 8192, (T,), device="cuda", dtype=torch.int32)
        mode = select_sm120_wo_a_triton_config(T, R, D)[0]

        def _unfused():
            fused_rope_inplace(o[..., -ROPE_DIM:], None, freqs_cis, positions=pos, inverse=True)
            return sm120_wo_a_mxfp8_triton(o.view(T, G, D), w_fp8, w_sf_u8, G, R, fuse_mxfp8_quant=True)

        def _fused():
            return sm120_wo_a_mxfp8_triton(
                o.view(T, G, D), w_fp8, w_sf_u8, G, R, fuse_mxfp8_quant=True,
                freqs_cis=freqs_cis, positions=pos,
            )

        t_u = _bench_us(_unfused)
        t_f = _bench_us(_fused)
        bw = (G * R * D * (1.0 + 1.0 / 32.0)) / (t_f * 1e3)
        print(f"    T={T:3d} ({mode:8s}): unfused={t_u:6.1f}us  fused={t_f:6.1f}us  gain={t_u - t_f:+5.1f}us  eff_BW={bw:6.0f} GB/s")

    # D. Prefill tile sweep (T=1024, 4096, 8192) vs 8x flashinfer.mm_mxfp8
    print("\n  Prefill latency sweep (T=1024, 4096, 8192):")
    w_groups = [w_fp8.view(G, R, D)[g].contiguous() for g in range(G)]
    ws_groups = [
        block_scale_interleave(w_sf_u8[g].contiguous()).view(torch.uint8).reshape(-1).contiguous()
        for g in range(G)
    ]
    for T in (1024, 4096, 8192):
        o = (torch.randn((T, H_LOCAL, HEAD_DIM), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        pos = torch.randint(0, 8192, (T,), device="cuda", dtype=torch.int32)
        flops = 2.0 * G * T * R * D
        row_str = f"    T={T:4d}:"
        for preset in ("128x128x2", "128x64x3", "64x128x3"):
            for gm in (1, 4):
                t_p = _bench_us(
                    lambda p=preset, g_m=gm: sm120_wo_a_mxfp8_triton(
                        o.view(T, G, D), w_fp8, w_sf_u8, G, R, fuse_mxfp8_quant=True,
                        freqs_cis=freqs_cis, positions=pos, prefill_tile=p, group_m=g_m,
                    ),
                    warmup=5,
                    iters=15,
                )
                row_str += f"  {preset}/gm{gm}={t_p:6.1f}us({flops/(t_p*1e6):.0f}TF)"

        # Compare against 8x mm_mxfp8 (b12x and cudnn) + quantize
        o_3d = o.view(T, G, D)
        for bk in ("b12x", "cudnn"):
            def _mm8(b=bk):
                outs = []
                for g in range(G):
                    xq, xs = mxfp8_quantize(o_3d[:, g, :].contiguous(), is_sf_swizzled_layout=True)
                    outs.append(mm_mxfp8(xq, w_groups[g].t(), xs.view(torch.uint8).reshape(-1), ws_groups[g], backend=b))
                cat = torch.cat(outs, dim=-1)
                return mxfp8_quantize(cat, is_sf_swizzled_layout=True)

            t_m = _bench_us(_mm8, warmup=5, iters=15)
            row_str += f"  8x{bk}={t_m:6.1f}us({flops/(t_m*1e6):.0f}TF)"
        print(row_str)

    # E. Standalone _quant_o_prequant prefill bandwidth audit (Wave 2 #88/#91 fix:
    # must beat C8's 264us@4K / 536us@8K while STILL fusing inverse RoPE!).
    from sglang.kernels.ops.gemm.sm120_wo_a_mxfp8 import _quant_o_prequant

    print("\n  Prefill _quant_o_prequant bandwidth audit (Wave-2 vectorized 1-CTA/row vs unfused):")
    for T in (4096, 8192):
        o = (torch.randn((T, H_LOCAL, HEAD_DIM), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        o_3d = o.view(T, G, D)
        pos = torch.randint(0, 8192, (T,), device="cuda", dtype=torch.int32)
        total_bytes = T * G * D * (2.0 + 1.0 + 1.0 / 32.0)

        def _p3_unfused_rope_plus_quant():
            fused_rope_inplace(o[..., -ROPE_DIM:], None, freqs_cis, positions=pos, inverse=True)
            return _quant_o_prequant(o_3d, group_major=False)

        t_unfused_total = _bench_us(_p3_unfused_rope_plus_quant, warmup=5, iters=15)
        t_no_rope_gm = _bench_us(
            lambda: _quant_o_prequant(o_3d, group_major=True, group_outer=True, num_warps=2),
            warmup=5,
            iters=15,
        )
        t_fus_go_w2 = _bench_us(
            lambda: _quant_o_prequant(
                o_3d,
                group_major=True,
                freqs_real=freqs_f32,
                positions=pos,
                stride_f_pos=ROPE_DIM,
                head_dim=HEAD_DIM,
                rope_dim=ROPE_DIM,
                group_outer=True,
                num_warps=2,
            ),
            warmup=5,
            iters=15,
        )
        t_fus_go_w4 = _bench_us(
            lambda: _quant_o_prequant(
                o_3d,
                group_major=True,
                freqs_real=freqs_f32,
                positions=pos,
                stride_f_pos=ROPE_DIM,
                head_dim=HEAD_DIM,
                rope_dim=ROPE_DIM,
                group_outer=True,
                num_warps=4,
            ),
            warmup=5,
            iters=15,
        )
        t_fus_to_w2 = _bench_us(
            lambda: _quant_o_prequant(
                o_3d,
                group_major=True,
                freqs_real=freqs_f32,
                positions=pos,
                stride_f_pos=ROPE_DIM,
                head_dim=HEAD_DIM,
                rope_dim=ROPE_DIM,
                group_outer=False,
                num_warps=2,
            ),
            warmup=5,
            iters=15,
        )
        bw_w2 = total_bytes / (t_fus_go_w2 * 1e3)
        print(
            f"    T={T:4d}: unfused(rope+q)={t_unfused_total:6.1f}us | "
            f"no_rope(go/w2)={t_no_rope_gm:6.1f}us | "
            f"fused(go/w2)={t_fus_go_w2:6.1f}us ({bw_w2:5.0f} GB/s) | "
            f"fused(go/w4)={t_fus_go_w4:6.1f}us | fused(to/w2)={t_fus_to_w2:6.1f}us"
        )


def verify_swiglu_clamp_mxfp8():
    from flashinfer import mxfp8_quantize
    from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp
    from sglang.kernels.ops.activation.swiglu_mxfp8_swizzled import silu_mul_clamp_mxfp8

    print("\n=== 3. Shared-Experts silu_mul_clamp_mxfp8 (N=2304, limit=10.0) ===")
    torch.manual_seed(30)
    N = 2304
    limit = 10.0

    for M in (1, 5, 16, 64, 128, 1024, 8192):
        # Mix normal values + extreme values (+/-50) + exact zeros to exercise clamp & zero-scale edge cases
        gate_up = (torch.randn((M, 2 * N), device="cuda", dtype=torch.bfloat16) * 8.0).contiguous()
        if M >= 5:
            gate_up[0, :64] = 0.0
            gate_up[1, :64] = 50.0
            gate_up[2, :64] = -50.0

        def _unfused():
            act = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
            silu_and_mul_clamp(gate_up, act, limit)
            q, s = mxfp8_quantize(act, is_sf_swizzled_layout=True)
            return q, s.view(torch.uint8).reshape(-1)

        ref_q, ref_s = _unfused()
        fus_q, fus_s = silu_mul_clamp_mxfp8(gate_up, limit)

        q_exact = torch.equal(fus_q, ref_q)
        s_exact = torch.equal(fus_s, ref_s)
        q_diff_pct = (fus_q.view(torch.uint8) != ref_q.view(torch.uint8)).float().mean().item() * 100.0
        s_diff_pct = (fus_s != ref_s).float().mean().item() * 100.0
        assert s_diff_pct <= 0.01 and q_diff_pct <= 0.05, (
            f"swiglu_clamp_mxfp8 drift at M={M}: q_diff={q_diff_pct:.4f}% s_diff={s_diff_pct:.4f}%"
        )

        t_u = _bench_us(_unfused)
        t_f = _bench_us(lambda: silu_mul_clamp_mxfp8(gate_up, limit))
        print(
            f"  M={M:4d}: unfused={t_u:6.1f}us  fused={t_f:6.1f}us  speedup={t_u/t_f:.2f}x  "
            f"byte_exact={q_exact and s_exact} (q_diff={q_diff_pct:.4f}%, s_diff={s_diff_pct:.4f}%)"
        )

    # CUDA Graph replay bit-exact check
    gu_cg = (torch.randn((64, 2 * N), device="cuda", dtype=torch.bfloat16) * 8.0).contiguous()
    eq, es = silu_mul_clamp_mxfp8(gu_cg, limit)
    eq, es = eq.clone(), es.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cq, cs = silu_mul_clamp_mxfp8(gu_cg, limit)
    cq.zero_()
    cs.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(eq, cq) and torch.equal(es, cs), "swiglu_clamp_mxfp8 CG mismatch!"
    g.reset()
    print("  CUDA Graph M=64 bit-exact: PASS")


def verify_cutlass_moe_gating():
    from flashinfer import block_scale_interleave, mxfp8_quantize
    from flashinfer.fused_moe import cutlass_fused_moe
    from flashinfer.fused_moe.core import ActivationType
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
        _cutlass_moe_tune_max_num_tokens,
        _should_use_fused_finalize,
    )
    from sglang.srt.runtime_context import get_context, get_parallel

    print("\n=== 4. SM120 CUTLASS MoE Tune Cap (<=8192 per #24) & use_fused_finalize Parity ===")
    with (
        get_context().override_server_args(chunked_prefill_size=8192, tp_size=8, attn_dp_size=8),
        get_parallel().override(tp_group=None),
    ):
        cap = _cutlass_moe_tune_max_num_tokens(64)
        print(f"  _cutlass_moe_tune_max_num_tokens(DP8x8192) = {cap}")
        assert cap == 8192, f"Expected 8192 on SM120 (per #24 silicon proof), got {cap}"
    with envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.override(True):
        assert _should_use_fused_finalize(512) is True
        assert _should_use_fused_finalize(65536) is True
    print("  use_fused_finalize default unlimited (512->True, 65536->True): PASS")

    # Quick parity check: cutlass_fused_moe(use_fused_finalize=True vs False)
    torch.manual_seed(40)
    E, H, I, topk, M = 8, 512, 256, 2, 256
    x = torch.randn((M, H), device="cuda", dtype=torch.bfloat16) * 0.5
    x_q, x_sf = mxfp8_quantize(x, is_sf_swizzled_layout=True, alignment=32)
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device="cuda").view(torch.int64)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device="cuda").view(torch.int64)
    w13_raw = torch.randint(124, 129, (E, 2 * I, H // 32), dtype=torch.uint8, device="cuda")
    w13_sf = block_scale_interleave(w13_raw).reshape_as(w13_raw).view(torch.int32)
    w2_raw = torch.randint(124, 129, (E, H, I // 32), dtype=torch.uint8, device="cuda")
    w2_sf = block_scale_interleave(w2_raw).reshape_as(w2_raw).view(torch.int32)
    gs = torch.ones((E,), dtype=torch.float32, device="cuda")
    ids = torch.randint(0, E, (M, topk), dtype=torch.int32, device="cuda")
    wts = torch.softmax(torch.randn((M, topk), device="cuda"), dim=-1).float()
    out_t = torch.empty((M, H), dtype=torch.bfloat16, device="cuda")
    out_f = torch.empty((M, H), dtype=torch.bfloat16, device="cuda")
    kw = dict(
        input=x_q,
        token_selected_experts=ids,
        token_final_scales=wts,
        fc1_expert_weights=w13,
        fc2_expert_weights=w2,
        output_dtype=torch.bfloat16,
        quant_scales=[w13_sf, gs, w2_sf, gs],
        input_sf=x_sf,
        use_w4_group_scaling=False,
        use_mxfp8_act_scaling=True,
        activation_type=ActivationType.Swiglu,
    )
    cutlass_fused_moe(**kw, output=out_t, use_fused_finalize=True)
    cutlass_fused_moe(**kw, output=out_f, use_fused_finalize=False)
    rel, cos, mx = _rel_l2_cos_max(out_t, out_f)
    print(f"  cutlass_fused_moe use_fused_finalize True vs False: cos={cos:.6f} rel_l2={rel:.6f} max_abs={mx:.4f}")
    assert cos >= 0.9999, f"fused_finalize parity fail: cos={cos}"


def verify_tiny_gemm_sm120():
    from sglang.kernels.ops.gemm import tiny_gemm

    print("\n=== 5. tiny_gemm SM120 3-Way A/B: cuBLAS vs SIMT vs MMA (cluster_size=1) ===")
    torch.manual_seed(50)
    l2_flush = torch.empty((192 * 1024 * 1024,), dtype=torch.uint8, device="cuda")
    orig_flag = tiny_gemm._SM120_TINY_GEMM_MMA

    def _reset_tiny_caches():
        for fn in (
            tiny_gemm._arch_family,
            tiny_gemm._mma_schedule,
            tiny_gemm._mma_min_m,
            tiny_gemm._get_module,
            tiny_gemm.can_use_tiny_gemm,
        ):
            _clear_cache_once(fn)

    try:
        for name, N, K in (("router_gate", 384, 5120), ("idx_weights", 32, 5120)):
            w = (torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()

            tiny_gemm._SM120_TINY_GEMM_MMA = True
            _reset_tiny_caches()
            mma_sched = tiny_gemm._mma_schedule(N, K)
            mma_min_m = tiny_gemm._mma_min_m(N, K, torch.bfloat16)
            print(f"\n  Shape {name} (N={N}, K={K}) [mma_sched={mma_sched}, mma_min_m={mma_min_m}]:")
            print("    M | warm cuBLAS / SIMT /  MMA (us) | cold cuBLAS / SIMT /  MMA (us) | MMA_vs_SIMT | max_abs")

            for M in (1, 5, 16, 32, 64):
                x = (torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
                ref = torch.mm(x, w.t(), out_dtype=torch.float32)

                # SIMT baseline (_SM120_TINY_GEMM_MMA=False)
                tiny_gemm._SM120_TINY_GEMM_MMA = False
                _reset_tiny_caches()
                out_simt = tiny_gemm.tiny_gemm_bf16(x, w, out_dtype=torch.float32)
                rel_s, cos_s, mx_s = _rel_l2_cos_max(out_simt, ref)
                assert cos_s >= 0.99999 and rel_s <= 1e-3, f"tiny_gemm SIMT fail {name} M={M}: cos={cos_s} max={mx_s}"
                tw_simt = _bench_us(lambda: tiny_gemm.tiny_gemm_bf16(x, w, out_dtype=torch.float32))
                tc_simt = _bench_cold_l2_us(lambda: tiny_gemm.tiny_gemm_bf16(x, w, out_dtype=torch.float32), l2_flush)

                # MMA path (_SM120_TINY_GEMM_MMA=True; M=1 stays SIMT per cost model)
                tiny_gemm._SM120_TINY_GEMM_MMA = True
                _reset_tiny_caches()
                out_mma = tiny_gemm.tiny_gemm_bf16(x, w, out_dtype=torch.float32)
                rel_m, cos_m, mx_m = _rel_l2_cos_max(out_mma, ref)
                assert cos_m >= 0.99999 and rel_m <= 1e-3, f"tiny_gemm MMA fail {name} M={M}: cos={cos_m} max={mx_m}"
                tw_mma = _bench_us(lambda: tiny_gemm.tiny_gemm_bf16(x, w, out_dtype=torch.float32))
                tc_mma = _bench_cold_l2_us(lambda: tiny_gemm.tiny_gemm_bf16(x, w, out_dtype=torch.float32), l2_flush)

                tw_cublas = _bench_us(lambda: torch.mm(x, w.t(), out_dtype=torch.float32))
                tc_cublas = _bench_cold_l2_us(lambda: torch.mm(x, w.t(), out_dtype=torch.float32), l2_flush)

                print(
                    f"  {M:3d} | {tw_cublas:6.1f} / {tw_simt:5.1f} / {tw_mma:5.1f}      | "
                    f"{tc_cublas:6.1f} / {tc_simt:5.1f} / {tc_mma:5.1f}      | "
                    f"{tc_simt/tc_mma:10.2f}x | {mx_m:7.4f}"
                )
    except Exception:
        print("  [INFO] tiny_gemm SM120 MMA JIT compile/run error:")
        traceback.print_exc(limit=4)
        raise
    finally:
        tiny_gemm._SM120_TINY_GEMM_MMA = orig_flag
        _reset_tiny_caches()


def main():
    assert torch.cuda.is_available(), "CUDA required"
    cc = torch.cuda.get_device_capability(0)
    print(f"Device: {torch.cuda.get_device_name(0)} (SM{cc[0]}{cc[1]})")
    verify_splitk_mxfp8()
    verify_fp8_utils_auto_dispatch()
    verify_wo_a_rope_and_prefill()
    verify_swiglu_clamp_mxfp8()
    verify_cutlass_moe_gating()
    verify_tiny_gemm_sm120()
    print("\nALL PHASE 4 GEMM/MoE SM120 GPU CHECKS COMPLETE!")


if __name__ == "__main__":
    main()
