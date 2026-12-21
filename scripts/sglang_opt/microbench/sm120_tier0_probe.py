#!/usr/bin/env python3
"""Tier 0 single-GPU SM120 kernel probe (card-count-agnostic).

Validates and benchmarks the 1-GPU universal SM120 optimizations on DS4F-1214
shapes on a single explicitly idle GPU (never touches occupied GPUs):
  1. Triton Swap-AB MXFP8 wo_a + fused wo_b 128x4 swizzle (G=8, R=1024, D=4096)
  2. Shared 1D 128x4-swizzled MXFP8 lm_head (TP8 16384x4096 & DP8 129280x4096)
  3. BF16x3 packed compensated mHC projection (K=16384, hc_mult=4, m >= 1)

Usage (when at least 1 GPU is idle on G1):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 /opt/sglang/bin/python3 \
      scripts/sglang_opt/microbench/sm120_tier0_probe.py --check-idle
"""
import argparse
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SGLANG_PY = ROOT / "sglang-opt/python"


def _ensure_sglang_importable():
    if str(SGLANG_PY) not in sys.path:
        sys.path.insert(0, str(SGLANG_PY))
    # Fallback shim if probe runs under base /opt/sglang python without optional orjson
    if "orjson" not in sys.modules:
        try:
            import orjson  # noqa: F401
        except ImportError:
            shim = types.ModuleType("orjson")
            shim.OPT_INDENT_2 = 1
            shim.dumps = lambda obj, *a, **kw: json.dumps(obj).encode("utf-8")
            shim.loads = lambda data: json.loads(data)
            sys.modules["orjson"] = shim


def verify_visible_gpu_idle(max_used_mib: int = 1024) -> int:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    if not vis.isdigit():
        raise SystemExit(f"Set CUDA_VISIBLE_DEVICES to a single GPU index (got {vis!r})")
    idx = int(vis)
    out = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={idx}",
            "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    mem_mib, util = [int(x.strip()) for x in out.split(",")]
    if mem_mib > max_used_mib or util > 10:
        raise SystemExit(
            f"Refusing to run on busy GPU {idx}: memory.used={mem_mib} MiB, util={util}%"
        )
    return idx


def bench_cuda(fn, warmup: int = 20, iters: int = 100) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1000.0  # microseconds


def check_cg_50x_bit_exact(fn) -> bool:
    import torch

    # Warmup once outside graph capture
    ref_out = fn()
    is_tuple = isinstance(ref_out, tuple)
    outs = ref_out if is_tuple else (ref_out,)
    bufs = [torch.empty_like(t) for t in outs]

    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        res = fn()
        res_t = res if is_tuple else (res,)
        for dst, src in zip(bufs, res_t):
            dst.copy_(src)
    g.replay()
    torch.cuda.synchronize()
    snaps = [b.clone() for b in bufs]
    for _ in range(49):
        g.replay()
        for b, s in zip(bufs, snaps):
            if not torch.equal(b, s):
                return False
    torch.cuda.synchronize()
    return True


def probe_wo_a_mxfp8(tokens_list):
    import torch
    from flashinfer import mxfp8_quantize
    from sglang.kernels.ops.gemm.sm120_wo_a_mxfp8 import sm120_wo_a_mxfp8_triton

    # DS4F-1214 real shape: G=8 groups, R=1024 o_lora_rank, D=4096 head_group_dim
    G, R, D = 8, 1024, 4096
    w_bf16 = torch.randn((G, R, D), device="cuda", dtype=torch.bfloat16) * 0.02
    # Quantize weights to native checkpoint FP8 E4M3 + UE8M0 [G, R, D//32]
    w_flat_q, w_flat_sf = mxfp8_quantize(
        w_bf16.reshape(G * R, D), is_sf_swizzled_layout=False
    )
    w_fp8 = w_flat_q.view(G * R, D).contiguous()
    w_sf_u8 = w_flat_sf.view(torch.uint8).reshape(G, R, D // 32).contiguous()
    w_bf16_t = w_bf16.transpose(1, 2).contiguous()  # [G, D, R] for bmm

    results = []
    for t in tokens_list:
        o = torch.randn((t, G, D), device="cuda", dtype=torch.bfloat16) * 0.1

        def run_bf16_plus_quant():
            # Reference path: transpose to [G, T, D] -> bmm -> transpose [T, G*R] -> mxfp8_quantize
            y = torch.bmm(o.transpose(0, 1), w_bf16_t).transpose(0, 1).reshape(t, G * R)
            return mxfp8_quantize(y.contiguous(), is_sf_swizzled_layout=True)

        def run_triton_fused():
            return sm120_wo_a_mxfp8_triton(
                o, w_fp8, w_sf_u8, G, R, fuse_mxfp8_quant=True
            )

        def run_triton_bf16():
            return sm120_wo_a_mxfp8_triton(
                o, w_fp8, w_sf_u8, G, R, fuse_mxfp8_quant=False
            )

        ref_bf16 = torch.bmm(o.transpose(0, 1), w_bf16_t).transpose(0, 1)
        out_bf16 = run_triton_bf16()
        cos_bf16 = torch.nn.functional.cosine_similarity(
            ref_bf16.float().flatten(), out_bf16.float().flatten(), dim=0
        ).item()

        ref_us = bench_cuda(run_bf16_plus_quant, warmup=10, iters=50)
        fused_us = bench_cuda(run_triton_fused, warmup=10, iters=50)
        cg_ok = check_cg_50x_bit_exact(run_triton_fused)
        results.append(
            {
                "op": "wo_a_mxfp8_fused",
                "t": t,
                "bf16_plus_quant_us": round(ref_us, 2),
                "triton_fused_us": round(fused_us, 2),
                "speedup": round(ref_us / max(fused_us, 1e-6), 3),
                "bf16_cosine_sim": round(cos_bf16, 6),
                "cg_50x_bit_exact": cg_ok,
            }
        )
    return results


def probe_lm_head_mxfp8(tokens_list):
    import torch
    from flashinfer import mm_mxfp8, mxfp8_quantize

    hidden = 4096
    results = []
    for label, vocab in [("tp8_16384", 16384), ("dp8_129280", 129280)]:
        w = torch.randn((vocab, hidden), device="cuda", dtype=torch.bfloat16) * 0.02
        w_q, w_sf = mxfp8_quantize(w, is_sf_swizzled_layout=True)
        w_sf = w_sf.view(torch.uint8).reshape(-1).contiguous()
        w_qt = w_q.t()

        for m in tokens_list:
            if label == "dp8_129280" and m > 512:
                continue
            h = torch.randn((m, hidden), device="cuda", dtype=torch.bfloat16) * 0.1
            ref = torch.matmul(h, w.T)

            def run_mxfp8():
                hq, hsf = mxfp8_quantize(h, is_sf_swizzled_layout=True)
                return mm_mxfp8(
                    hq, w_qt, hsf.view(torch.uint8).reshape(-1), w_sf, backend="auto"
                )

            out = run_mxfp8()
            cos = torch.nn.functional.cosine_similarity(
                ref.float().flatten(), out.float().flatten(), dim=0
            ).item()
            bf16_us = bench_cuda(lambda: torch.matmul(h, w.T), warmup=10, iters=50)
            mxfp8_us = bench_cuda(run_mxfp8, warmup=10, iters=50)
            cg_ok = check_cg_50x_bit_exact(run_mxfp8)
            results.append(
                {
                    "op": f"lm_head_{label}",
                    "m": m,
                    "bf16_us": round(bf16_us, 2),
                    "mxfp8_us": round(mxfp8_us, 2),
                    "speedup": round(bf16_us / max(mxfp8_us, 1e-6), 3),
                    "cosine_sim": round(cos, 6),
                    "cg_50x_bit_exact": cg_ok,
                }
            )
    return results


def probe_mhc_bf16x3(tokens_list):
    import torch
    from sglang.kernels.ops.layernorm.mhc import (
        hc_mix_stats_sinkhorn,
        hc_mix_stats_sinkhorn_bf16x3,
        split_bf16_hc_weight,
    )

    hc_mult = 4
    mix = (2 + hc_mult) * hc_mult  # 24
    k = hc_mult * 4096  # 16384
    w_fp32 = torch.randn((mix, k), device="cuda", dtype=torch.float32) * 0.02
    w_parts = split_bf16_hc_weight(w_fp32)
    scale = torch.full((mix,), 0.05, device="cuda", dtype=torch.float32)
    base = torch.zeros((mix,), device="cuda", dtype=torch.float32)

    results = []
    for m in [1] + [x for x in tokens_list if x != 1]:
        x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.2

        def run_ref():
            return hc_mix_stats_sinkhorn(x, w_fp32, scale, base, hc_mult, 20, 1e-6, 1e-6)

        def run_bf16x3():
            return hc_mix_stats_sinkhorn_bf16x3(
                x, w_parts, scale, base, 20, 1e-6, 1e-6, hc_mult, sm120_packed=True
            )

        r_pre, r_post, r_comb = run_ref()
        o_pre, o_post, o_comb = run_bf16x3()
        max_err = max(
            (r_pre - o_pre).abs().max().item(),
            (r_post - o_post).abs().max().item(),
            (r_comb - o_comb).abs().max().item(),
        )
        ref_us = bench_cuda(run_ref, warmup=10, iters=50)
        opt_us = bench_cuda(run_bf16x3, warmup=10, iters=50)
        cg_ok = check_cg_50x_bit_exact(run_bf16x3)
        results.append(
            {
                "op": "mhc_bf16x3_packed",
                "m": m,
                "ref_us": round(ref_us, 2),
                "bf16x3_us": round(opt_us, 2),
                "speedup": round(ref_us / max(opt_us, 1e-6), 3),
                "max_abs_err": round(max_err, 6),
                "cg_50x_bit_exact": cg_ok,
            }
        )
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-idle", action="store_true", help="Abort if selected GPU is busy")
    ap.add_argument("--tokens", default="8,32,64,128,512,2048")
    ap.add_argument("--out", help="Optional JSON output path")
    args = ap.parse_args()

    gpu_idx = (
        verify_visible_gpu_idle()
        if args.check_idle
        else int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
    )
    _ensure_sglang_importable()
    tokens = [int(x) for x in args.tokens.split(",") if x.strip()]
    report = {
        "ts": time.time(),
        "gpu_idx": gpu_idx,
        "wo_a": probe_wo_a_mxfp8(tokens),
        "lm_head": probe_lm_head_mxfp8(tokens),
        "mhc": probe_mhc_bf16x3(tokens),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
