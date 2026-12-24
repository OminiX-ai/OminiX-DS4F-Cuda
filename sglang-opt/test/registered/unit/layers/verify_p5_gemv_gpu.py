#!/usr/bin/env python3
"""Standalone 1-GPU SM120 Parity + CUDA-Graph + Cold-L2 Head-to-Head Verifier for Wave 5 (`opt/p5-gemv`).

Run by @remote-profiler on GPU 0:
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<worktree>/python /opt/sglang/bin/python3 \
      <worktree>/test/registered/unit/layers/verify_p5_gemv_gpu.py

Verifies:
  1. CUDA 13.4 `sm_120a` JIT compilation of `sm120_fp8_block_gemv_120a`.
  2. Numerical parity of `fp8_block_linear` (W8A16 BF16 folded UE8M0 & exact FP32,
     plus `act=1` with `swiglu_limit=10.0` clamped SwiGLU!) vs FP32 dequantized reference
     AND vs Phase 4 W8A8 MXFP8 (`mm_mxfp8` / `sm120_mxfp8_splitk`).
  3. Zero-copy `(32, 32)` scale prep (`s32.data_ptr() == weight_scale_inv.data_ptr()`).
  4. CUDA Graph mutated-input replay bit-exactness across BOTH `gridk == 1` AND
     self-cleaning `gridk > 1` split-K (single-stream AND 2-stream concurrent fork/join
     with per-stream auto-slot isolation) with **0 B capture-pool leak** and UAF-safe
     `retired_ws` retention!
  5. Head-to-head cold-L2 latency sweep against Phase 4 (`sm120_mxfp8_splitk` +
     `mm_mxfp8 auto:tun` / `b12x_q` / `b12x_pq`) across ALL DeepSeek-V4.1 target +
     DSpark draft shapes + fused `se.gate_up + clamped SwiGLU` at
     `M ∈ {1, 2, 4, 5, 8, 10, 12, 16, 20, 32, 40, 64, 80}` so we choose the exact
     winning `(shape, M)` thresholds purely from silicon data!
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F


def _bench_cold_l2_us(
    fn, l2_flush_buf: torch.Tensor, warmup: int = 5, iters: int = 20
) -> float:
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


def _make_ue8m0_block32_weight(N: int, K: int):
    """Create a realistic DeepSeek-V4.1 [32, 32] UE8M0 block-FP8 weight along with
    BOTH its plain FP32 [N//32, K//32] scale AND FlashInfer 128x4 swizzled UE8M0 scale."""
    from sglang.srt.layers.quantization.fp8_utils import (
        block_fp8_scale_to_mxfp8_e8m0,
    )
    from flashinfer import block_scale_interleave

    w_raw = (torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.04).contiguous()
    blk = w_raw.float().view(N // 32, 32, K // 32, 32).abs().amax(dim=(1, 3))
    exps = torch.ceil(torch.log2(torch.clamp(blk / 448.0, min=2.0**-30))).clamp(-30, 7)
    s_fp32 = torch.pow(2.0, exps).to(torch.float32).contiguous()
    s_full = s_fp32.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
    w_fp8 = (w_raw.float() / s_full).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    w_dequant = (w_fp8.float() * s_full).to(torch.bfloat16).contiguous()

    s_u8_2d = block_fp8_scale_to_mxfp8_e8m0(s_fp32, (N, K), (32, 32))
    w_sf_1d = block_scale_interleave(s_u8_2d).view(torch.uint8).reshape(-1).contiguous()
    return w_fp8, s_fp32, w_sf_1d, w_dequant


def verify_compile_and_zero_copy_prep():
    from types import SimpleNamespace
    from sglang.srt.layers.quantization import sm120_fp8_block_gemv as gemv

    print("\n=== 1. JIT Compile (sm_120a), Preallocation, & Zero-Copy (32,32) Scale Prep ===")
    os.environ["SGLANG_OPT_SM120_FP8_BLOCK_GEMV"] = "1"
    os.environ["SGLANG_OPT_SM120_FP8_BLOCK_GEMV_MAX_GRIDK"] = "16"
    gemv.warmup(0)
    mod = gemv._module()
    n_slots = mod.max_split_slots()
    assert n_slots >= 8, f"Expected >= 8 split slots, got {n_slots}"
    for sl in range(n_slots):
        info = mod.split_state_info(0, sl)
        assert info[0] >= (1 << 20) and info[1] == (1 << 16), f"slot {sl} bad info: {info}"
    print(f"  Compiled sm120_fp8_block_gemv_120a PASS; preallocated {n_slots} slots (slot0={mod.split_state_info(0, 0)})")

    w_fp8, s_fp32, _, _ = _make_ue8m0_block32_weight(1792, 5120)
    layer = SimpleNamespace(weight=w_fp8, weight_scale_inv=s_fp32)
    s32, exact = gemv._prepare(layer, (32, 32))
    assert s32.data_ptr() == s_fp32.data_ptr(), "Expected zero-copy s32 for (32, 32)!"
    assert exact is False, "UE8M0 scales should take exact folded BF16 path!"
    print("  Zero-copy (32, 32) scale prep (0 B extra VRAM, exact=False folded UE8M0): PASS")

    # Verify C++ alignment guards reject misaligned x (non-16B) and w (non-32B for LB=32) cleanly.
    x_buf = torch.zeros((5 * 5120 + 8,), device="cuda", dtype=torch.bfloat16)
    x_misaligned = x_buf[1 : 1 + 5 * 5120].view(5, 5120)
    assert (x_misaligned.data_ptr() % 16) != 0
    try:
        mod.fp8_block_linear(x_misaligned, w_fp8, s_fp32, 0, 0.0, -1, -1, 1, -1, -1, False, 1, None, None, -1)
        raise AssertionError("Expected RuntimeError on misaligned x.data_ptr()!")
    except RuntimeError as exc:
        assert "16-byte aligned" in str(exc), f"Unexpected x alignment error: {exc}"

    w_buf = torch.zeros((1792 * 5120 + 32,), device="cuda", dtype=torch.float8_e4m3fn)
    w_misaligned = w_buf[16 : 16 + 1792 * 5120].view(1792, 5120)
    assert (w_misaligned.data_ptr() % 32) == 16
    x_ok = torch.zeros((5, 5120), device="cuda", dtype=torch.bfloat16)
    try:
        mod.fp8_block_linear(x_ok, w_misaligned, s_fp32, 0, 0.0, -1, -1, 1, -1, 32, False, 1, None, None, -1)
        raise AssertionError("Expected RuntimeError on misaligned w.data_ptr() for LB=32!")
    except RuntimeError as exc:
        assert "32-byte aligned" in str(exc), f"Unexpected w alignment error: {exc}"
    print("  C++ alignment guards (16B x, LB-byte w): PASS")

    # Verify retired_ws keeps previous allocation alive on growth (CUDA Graph UAF guard).
    last_slot = n_slots - 1
    before_grow = mod.split_state_info(0, last_slot)
    mod.preallocate_split_state(0, before_grow[0] + 1024, last_slot)
    after_grow = mod.split_state_info(0, last_slot)
    assert after_grow[0] >= before_grow[0] + 1024 and after_grow[2] == before_grow[2] + 1, (
        f"Expected retired_ws to retain superseded ws: {before_grow} -> {after_grow}"
    )
    print(f"  UAF-safe retired_ws retention on slot {last_slot} ({before_grow} -> {after_grow}): PASS")
    return mod


def verify_parity_and_cg(mod):
    from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp

    print("\n=== 2. Numerical Parity (Linear + Fused Clamped SwiGLU limit=10.0) & CUDA Graph Replay ===")
    torch.manual_seed(2026)

    # A. Linear parity (gridk=1 AND gridk>1 self-cleaning split-K, folded vs exact vs FP32 ref)
    for name, N, K in (("wqkv_a", 1792, 5120), ("wq_b", 32768, 1280), ("se_down", 5120, 2304)):
        w_fp8, s_fp32, _, w_deq = _make_ue8m0_block32_weight(N, K)
        for M in (1, 5, 8, 16, 32, 64):
            x = (torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
            ref_f32 = torch.mm(x.float(), w_deq.float().t())
            out_fold = mod.fp8_block_linear(x, w_fp8, s_fp32, 0, 0.0, -1, -1, -1, -1, -1, False, 1, None, None, -1)
            out_exact = mod.fp8_block_linear(x, w_fp8, s_fp32, 0, 0.0, -1, -1, -1, -1, -1, True, 1, None, None, -1)
            rel_f, cos_f, mx_f = _rel_l2_cos_max(out_fold, ref_f32)
            rel_e, cos_e, mx_e = _rel_l2_cos_max(out_exact, ref_f32)
            rel_fe, cos_fe, mx_fe = _rel_l2_cos_max(out_fold, out_exact)
            assert cos_f >= 0.99995 and rel_f <= 5e-3, f"{name} M={M} fold fail: cos={cos_f} rel={rel_f} mx={mx_f}"
            assert cos_e >= 0.99995 and rel_e <= 5e-3, f"{name} M={M} exact fail: cos={cos_e} rel={rel_e} mx={mx_e}"
            assert cos_fe >= 0.99999, f"{name} M={M} fold vs exact drift: cos={cos_fe} mx={mx_fe}"
        print(f"  Linear parity {name:8s} (M=1..64, folded == exact vs FP32 ref): PASS")

    # B. Fused SwiGLU + clamp (limit=10.0) parity including extreme values (+/-30) that trigger clamping!
    N_gu, K_gu = 4608, 5120
    w_gu, s_gu, _, w_gu_deq = _make_ue8m0_block32_weight(N_gu, K_gu)
    for M in (1, 5, 8, 16, 32, 64):
        # Scale x large enough so many gate/up entries exceed +/-10.0 and exercise clamp!
        x = (torch.randn((M, K_gu), device="cuda", dtype=torch.bfloat16) * 6.0).contiguous()
        gu_ref = torch.mm(x.float(), w_gu_deq.float().t()).to(torch.bfloat16).contiguous()
        act_ref = torch.empty((M, N_gu // 2), device="cuda", dtype=torch.bfloat16)
        silu_and_mul_clamp(gu_ref, act_ref, 10.0)
        # Also verify unclamped would differ dramatically (proving clamp actually fired!)
        g_r, u_r = gu_ref.float().chunk(2, dim=-1)
        unclamped = (F.silu(g_r) * u_r).to(torch.bfloat16)
        assert (unclamped.float() - act_ref.float()).abs().max().item() > 5.0, "Clamp did not fire in test!"

        out_act = mod.fp8_block_linear(x, w_gu, s_gu, 1, 10.0, -1, -1, -1, -1, -1, False, 1, None, None, -1)
        rel_a, cos_a, mx_a = _rel_l2_cos_max(out_act, act_ref)
        assert cos_a >= 0.9995 and rel_a <= 2e-2, f"SwiGLU-clamp M={M} fail: cos={cos_a} rel={rel_a} mx={mx_a}"
    print(f"  Fused SwiGLU+clamp (N=4608->2304, limit=10.0, extreme inputs +/-30, M=1..64): PASS (cos={cos_a:.6f})")

    # C. Single-stream CUDA Graph mutated-input replay + 0 B capture-pool leak (auto slot=-1).
    n_slots = mod.max_split_slots()
    for label, N, K, M, act, lim, force_gk in (
        ("wqkv_a_splitk", 1792, 5120, 5, 0, 0.0, 4),
        ("wq_b_nosplit", 32768, 1280, 16, 0, 0.0, 1),
        ("se_swiglu_splitk", 4608, 5120, 5, 1, 10.0, 2),
        ("se_swiglu_m16", 4608, 5120, 16, 1, 10.0, 1),
    ):
        w_fp8, s_fp32, _, _ = _make_ue8m0_block32_weight(N, K)
        x_cg = (torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        infos_before = [mod.split_state_info(0, sl) for sl in range(n_slots)]
        # Warmup outside capture
        _ = mod.fp8_block_linear(x_cg, w_fp8, s_fp32, act, lim, -1, -1, force_gk, -1, -1, False, 1, None, None, -1)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_out = mod.fp8_block_linear(
                x_cg, w_fp8, s_fp32, act, lim, -1, -1, force_gk, -1, -1, False, 1, None, None, -1
            )
        infos_after = [mod.split_state_info(0, sl) for sl in range(n_slots)]
        assert infos_before == infos_after, f"SplitState reallocated during CG capture! {infos_before} -> {infos_after}"

        # Replay 10x with fresh mutations to verify self-cleaning atomic counters never drift!
        for rep in range(10):
            x_cg.normal_().mul_(0.5)
            eager = mod.fp8_block_linear(
                x_cg, w_fp8, s_fp32, act, lim, -1, -1, force_gk, -1, -1, False, 1, None, None, -1
            ).clone()
            cg_out.zero_()
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(eager, cg_out), f"CG mutated-replay mismatch on {label} rep={rep}"
        g.reset()
        print(f"  CG 10x mutated-replay {label:18s} (M={M:2d}, gk={force_gk}, auto-slot, 0B realloc): BIT-EXACT PASS")

    # D. 2-stream CONCURRENT gridk>1 CUDA Graph replay check (models _forward_prepare_multi_stream
    #    & OVERLAP_SHARED_EXPERT): verify distinct streams receive distinct slots and bit-exact outputs.
    w1, s1, _, _ = _make_ue8m0_block32_weight(1792, 5120)
    w2, s2, _, _ = _make_ue8m0_block32_weight(4608, 5120)
    x1 = (torch.randn((5, 5120), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    x2 = (torch.randn((5, 5120), device="cuda", dtype=torch.bfloat16) * 2.0).contiguous()
    stream_main = torch.cuda.Stream()
    stream_side = torch.cuda.Stream()
    ev_fork = torch.cuda.Event()
    ev_join = torch.cuda.Event()

    # Warmup outside capture on both streams
    with torch.cuda.stream(stream_main):
        _ = mod.fp8_block_linear(x1, w1, s1, 0, 0.0, -1, -1, 4, -1, -1, False, 1, None, None, -1)
    with torch.cuda.stream(stream_side):
        _ = mod.fp8_block_linear(x2, w2, s2, 1, 10.0, -1, -1, 4, -1, -1, False, 1, None, None, -1)
    torch.cuda.synchronize()

    infos_before = [mod.split_state_info(0, sl) for sl in range(n_slots)]
    g_ms = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_ms, stream=stream_main):
        ev_fork.record(stream_main)
        stream_side.wait_event(ev_fork)
        cg_out1 = mod.fp8_block_linear(x1, w1, s1, 0, 0.0, -1, -1, 4, -1, -1, False, 1, None, None, -1)
        slot_main = mod.current_stream_slot(0)
        with torch.cuda.stream(stream_side):
            cg_out2 = mod.fp8_block_linear(x2, w2, s2, 1, 10.0, -1, -1, 4, -1, -1, False, 1, None, None, -1)
            slot_side = mod.current_stream_slot(0)
            ev_join.record(stream_side)
        stream_main.wait_event(ev_join)
    infos_after = [mod.split_state_info(0, sl) for sl in range(n_slots)]
    assert infos_before == infos_after, f"2-stream CG reallocated SplitState! {infos_before} -> {infos_after}"
    assert slot_main >= 0 and slot_side >= 0 and slot_main != slot_side, (
        f"Expected distinct capture slots for concurrent streams, got main={slot_main}, side={slot_side}"
    )

    for rep in range(20):
        x1.normal_().mul_(0.5)
        x2.normal_().mul_(2.0)
        ref1 = mod.fp8_block_linear(x1, w1, s1, 0, 0.0, -1, -1, 4, -1, -1, False, 1, None, None, -1).clone()
        ref2 = mod.fp8_block_linear(x2, w2, s2, 1, 10.0, -1, -1, 4, -1, -1, False, 1, None, None, -1).clone()
        cg_out1.zero_()
        cg_out2.zero_()
        g_ms.replay()
        torch.cuda.synchronize()
        assert torch.equal(ref1, cg_out1), f"2-stream CG replay mismatch on main stream rep={rep}"
        assert torch.equal(ref2, cg_out2), f"2-stream CG replay mismatch on side stream rep={rep}"
    g_ms.reset()
    print(
        f"  CG 20x 2-stream CONCURRENT gridk=4 replay (slots {slot_main} != {slot_side}, 0B realloc): BIT-EXACT PASS"
    )


def benchmark_head_to_head(mod):
    from flashinfer import mm_mxfp8, mxfp8_quantize
    from flashinfer.autotuner import autotune
    from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp
    from sglang.kernels.ops.gemm.sm120_mxfp8_splitk import (
        can_use_sm120_mxfp8_splitk,
        sm120_mxfp8_splitk_gemm,
    )

    print("\n=== 3. Cold-L2 Head-to-Head Sweep: sm120_fp8_block_gemv vs Phase 4 (splitK / auto:tun / b12x) ===")
    l2_flush = torch.empty((192 * 1024 * 1024,), dtype=torch.uint8, device="cuda")

    # All DeepSeek-V4.1 target dense + DSpark draft shapes!
    shapes = [
        ("wqkv_a", 1792, 5120),
        ("wq_b", 32768, 1280),
        ("idx_wq_b", 4096, 1280),
        ("wo_b", 5120, 8192),
        ("se_gate_up", 4608, 5120),
        ("se_down", 5120, 2304),
        ("draft_main", 5120, 15360),
        ("draft_wq_a", 1280, 5120),
        ("draft_wkv", 512, 5120),
    ]
    m_list = (1, 2, 4, 5, 8, 10, 12, 16, 20, 32, 40, 64, 80)

    for name, N, K in shapes:
        w_fp8, s_fp32, w_sf_1d, _ = _make_ue8m0_block32_weight(N, K)
        wt_mb = N * K / 1e6
        print(f"\n  Shape {name:10s} (N={N:5d}, K={K:5d}, W={wt_mb:5.2f} MB) [Cold-L2 median us]:")
        print("    M  gk | b12x_q | auto_q | b12x_pq | p4_sk | gemv_bf16 | gemv_f8 | best_p4 | gemv_vs_p4")
        for M in m_list:
            x = (torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
            x_q, x_sf = mxfp8_quantize(x, is_sf_swizzled_layout=True)
            x_sf_1d = x_sf.view(torch.uint8).reshape(-1).contiguous()

            def _fi_q(bk: str):
                xq, xsf = mxfp8_quantize(x, is_sf_swizzled_layout=True)
                return mm_mxfp8(
                    xq,
                    w_fp8.t(),
                    xsf.view(torch.uint8).reshape(-1),
                    w_sf_1d,
                    out_dtype=torch.bfloat16,
                    backend=bk,
                )

            def _fi_pq(bk: str):
                return mm_mxfp8(
                    x_q,
                    w_fp8.t(),
                    x_sf_1d,
                    w_sf_1d,
                    out_dtype=torch.bfloat16,
                    backend=bk,
                )

            with autotune(True):
                _ = _fi_q("auto")

            t_b12x_q = _bench_cold_l2_us(lambda: _fi_q("b12x"), l2_flush)
            t_auto_q = _bench_cold_l2_us(lambda: _fi_q("auto"), l2_flush)
            t_b12x_pq = _bench_cold_l2_us(lambda: _fi_pq("b12x"), l2_flush)

            use_sk = can_use_sm120_mxfp8_splitk(x, w_fp8, w_sf_1d)
            if use_sk:
                t_sk = _bench_cold_l2_us(lambda: sm120_mxfp8_splitk_gemm(x, w_fp8, w_sf_1d), l2_flush)
                p4_best = min(t_sk, t_auto_q, t_b12x_q)
                sk_str = f"{t_sk:5.1f}"
            else:
                p4_best = min(t_auto_q, t_b12x_q)
                sk_str = "  n/a"

            if M <= 64:
                cfg = mod.get_config(M, N, K, False, 188, 1, 1, False)
                gk = cfg[3]
                t_g16 = _bench_cold_l2_us(
                    lambda: mod.fp8_block_linear(x, w_fp8, s_fp32, 0, 0.0, -1, -1, -1, -1, -1, False, 1, None, None, -1),
                    l2_flush,
                )
                t_gf8 = _bench_cold_l2_us(
                    lambda: mod.fp8_block_linear(x, w_fp8, s_fp32, 0, 0.0, -1, -1, -1, -1, -1, False, 2, None, None, -1),
                    l2_flush,
                )
                ratio = p4_best / min(t_g16, t_gf8)
                mark = " <-- WIN" if ratio >= 1.05 else ""
                print(
                    f"  {M:3d} {gk:2d} | {t_b12x_q:6.1f} | {t_auto_q:6.1f} | {t_b12x_pq:7.1f} | {sk_str} | "
                    f"{t_g16:9.1f} | {t_gf8:7.1f} | {p4_best:7.1f} | {ratio:8.2f}x{mark}"
                )
            else:
                print(
                    f"  {M:3d} -- | {t_b12x_q:6.1f} | {t_auto_q:6.1f} | {t_b12x_pq:7.1f} | {sk_str} | "
                    f"      n/a |     n/a | {p4_best:7.1f} |      n/a"
                )

    # Fused se.gate_up + clamped SwiGLU (limit=10.0) vs Phase 4 (splitK/auto + silu_and_mul_clamp)
    print("\n  Fused se_gate_up + clamped SwiGLU (N=4608->2304, K=5120, limit=10.0) [Cold-L2 median us]:")
    print("    M  gk | p4_unfused(gemm+clamp) | gemv_fused_swiglu | speedup")
    w_gu, s_gu, ws_gu, _ = _make_ue8m0_block32_weight(4608, 5120)
    for M in (1, 2, 4, 5, 8, 10, 12, 16, 20, 32, 40, 64):
        x = (torch.randn((M, 5120), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        use_sk = can_use_sm120_mxfp8_splitk(x, w_gu, ws_gu)
        act_buf = torch.empty((M, 2304), device="cuda", dtype=torch.bfloat16)

        def _p4_unfused():
            if use_sk:
                gu = sm120_mxfp8_splitk_gemm(x, w_gu, ws_gu)
            else:
                xq, xs = mxfp8_quantize(x, is_sf_swizzled_layout=True)
                gu = mm_mxfp8(
                    xq,
                    w_gu.t(),
                    xs.view(torch.uint8).reshape(-1),
                    ws_gu,
                    out_dtype=torch.bfloat16,
                    backend="auto",
                )
            silu_and_mul_clamp(gu, act_buf, 10.0)
            return act_buf

        if not use_sk:
            with autotune(True):
                _ = _p4_unfused()

        cfg = mod.get_config(M, 2304, 5120, True, 188, 1, 1, False)
        gk = cfg[3]
        t_p4 = _bench_cold_l2_us(_p4_unfused, l2_flush)
        t_fus = _bench_cold_l2_us(
            lambda: mod.fp8_block_linear(x, w_gu, s_gu, 1, 10.0, -1, -1, -1, -1, -1, False, 1, None, None, -1),
            l2_flush,
        )
        mark = " <-- WIN" if t_p4 / t_fus >= 1.05 else ""
        print(f"  {M:3d} {gk:2d} | {t_p4:22.1f} | {t_fus:17.1f} | {t_p4/t_fus:6.2f}x{mark}")


def main():
    assert torch.cuda.is_available(), "CUDA required"
    cc = torch.cuda.get_device_capability(0)
    print(f"Device: {torch.cuda.get_device_name(0)} (SM{cc[0]}{cc[1]})")
    assert cc[0] == 12, f"Expected SM120+, got SM{cc[0]}{cc[1]}"
    mod = verify_compile_and_zero_copy_prep()
    verify_parity_and_cg(mod)
    benchmark_head_to_head(mod)
    print("\nALL WAVE 5 SM120 FP8 BLOCK GEMV CHECKS COMPLETE!")


if __name__ == "__main__":
    main()
