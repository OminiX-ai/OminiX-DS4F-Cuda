#!/usr/bin/env python3
"""1-GPU SM120 probe for routed-MXFP8 fused pack & unpack+128x4 swizzle + pad_id=384.

Verifies bit-for-bit equality (torch.equal), 50x mutated-input CUDA Graph replay,
wire byte savings (-48% vs BF16), and microsecond latency speedup on 1 idle GPU.

Usage:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 /opt/sglang/bin/python3 \
      scripts/sglang_opt/microbench/sm120_routed_gather_probe.py --check-idle
"""
from __future__ import annotations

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


def bench_us(fn, warmup: int = 15, iters: int = 60) -> float:
    import torch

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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-idle", action="store_true")
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--tokens", default="16,32,64,128,512,2048")
    args = ap.parse_args()

    gpu_idx = (
        verify_visible_gpu_idle()
        if args.check_idle
        else int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
    )
    _ensure_sglang_importable()

    import torch
    import triton
    from flashinfer import block_scale_interleave, mxfp8_quantize
    from sglang.srt.models.deepseek_common.sm120_routed_mxfp8_gather import (
        _pack_routed_rows_kernel,
        _quantize_and_pack_routed_rows_kernel,
        _row_bytes,
        _unpack_and_swizzle_routed_rows_kernel,
        _unpack_routed_rows_kernel,
    )

    device = torch.device("cuda:0")
    H = args.hidden
    G = H // 32
    K = args.topk
    NUM_EXPERTS = 384
    ROW = _row_bytes(H, K)
    BF16_WIRE_BYTES = H * 2 + K * 8  # BF16 hidden + int32 ids + fp32 weights
    BLOCK = 1024
    TAIL_BLOCK = triton.next_power_of_2(max(16, ROW - H - G))

    torch.manual_seed(1214)

    # 1. Bit-exact parity including dead pad rows (pad_id == 384), zeros, subnormals, overflow
    parity_cases = [(16, 16), (30, 23), (30, 0), (60, 47), (128, 95)]
    for L, n_real_val in parity_cases:
        local = (torch.randn((L, H), device=device, dtype=torch.bfloat16) * 2.5).contiguous()
        local[0].zero_()
        local[1, :32] = torch.tensor(1e-7, dtype=torch.bfloat16, device=device)
        local[2, :32] = torch.tensor(1200.0, dtype=torch.bfloat16, device=device)
        local[3, :32] = torch.tensor(-900.0, dtype=torch.bfloat16, device=device)
        ids = torch.randint(0, NUM_EXPERTS, (L, K), device=device, dtype=torch.int32)
        weights = torch.rand((L, K), device=device, dtype=torch.float32)
        n_real = torch.tensor(n_real_val, device=device, dtype=torch.int32)

        q_ref, s_ref = mxfp8_quantize(local, is_sf_swizzled_layout=False, alignment=32)
        packed_ref = local.new_empty((L, ROW // 2))
        _pack_routed_rows_kernel[(L, triton.cdiv(ROW, BLOCK))](
            q_ref.view(torch.uint8),
            s_ref.view(torch.uint8),
            ids.view(torch.uint8),
            weights.view(torch.uint8),
            packed_ref.view(torch.uint8),
            n_real,
            H=H, G=G, K4=4 * K, TOPK=K, NUM_EXPERTS=NUM_EXPERTS, ROW=ROW, BLOCK=BLOCK,
        )
        packed_fused = local.new_empty((L, ROW // 2))
        _quantize_and_pack_routed_rows_kernel[(L, triton.cdiv(H, BLOCK))](
            local,
            ids.view(torch.uint8),
            weights.view(torch.uint8),
            packed_fused.view(torch.float8_e4m3fn),
            packed_fused.view(torch.uint8),
            n_real,
            local.stride(0),
            H=H, G=G, K4=4 * K, NUM_EXPERTS=NUM_EXPERTS, ROW=ROW,
            BLOCK_H=BLOCK, TAIL_BLOCK=TAIL_BLOCK,
        )
        torch.cuda.synchronize()
        assert torch.equal(packed_ref.view(torch.uint8), packed_fused.view(torch.uint8)), f"pack mismatch L={L}"

        # Verify dead pad rows carry pad_id == NUM_EXPERTS (384), preventing GPU-0 Expert-0 hotspot
        if n_real_val < L:
            pad_ids_bytes = packed_fused.view(torch.uint8)[n_real_val:, H + G : H + G + 4 * K]
            pad_ids = pad_ids_bytes.contiguous().view(torch.int32)
            assert bool((pad_ids == NUM_EXPERTS).all().item()), f"expected pad_id={NUM_EXPERTS}"

        total = 8 * L
        ranks_canon = torch.cat([torch.roll(packed_ref, shifts=r, dims=0) for r in range(8)], dim=0).contiguous()
        pair_major = ranks_canon.view(2, 4, L, ROW // 2).transpose(0, 1).contiguous().view(total, ROW // 2)

        canon_copy = torch.empty_like(pair_major)
        canon_copy.view(2, 4, L, ROW // 2).copy_(pair_major.view(4, 2, L, ROW // 2).transpose(0, 1))
        hq_ref = torch.empty((total, H), dtype=torch.float8_e4m3fn, device=device)
        sc_lin = torch.empty((total, G), dtype=torch.uint8, device=device)
        gi_ref = torch.empty((total, K), dtype=torch.int32, device=device)
        gw_ref = torch.empty((total, K), dtype=torch.float32, device=device)
        _unpack_routed_rows_kernel[(total, triton.cdiv(ROW, BLOCK))](
            canon_copy.view(torch.uint8), hq_ref.view(torch.uint8), sc_lin,
            gi_ref.view(torch.uint8), gw_ref.view(torch.uint8),
            H=H, G=G, K4=4 * K, ROW=ROW, BLOCK=BLOCK,
        )
        sc_swz_ref = block_scale_interleave(sc_lin).view(torch.uint8).reshape(-1)

        t_pad = ((total + 127) // 128) * 128
        g_pad = ((G + 3) // 4) * 4
        hq_f = torch.empty((total, H), dtype=torch.float8_e4m3fn, device=device)
        sc_swz_f = torch.full((t_pad * g_pad,), 0xAB, dtype=torch.uint8, device=device)
        gi_f = torch.empty((total, K), dtype=torch.int32, device=device)
        gw_f = torch.empty((total, K), dtype=torch.float32, device=device)
        _unpack_and_swizzle_routed_rows_kernel[(t_pad, triton.cdiv(ROW, BLOCK))](
            pair_major.view(torch.uint8), hq_f.view(torch.uint8), sc_swz_f,
            gi_f.view(torch.uint8), gw_f.view(torch.uint8),
            total, L, H=H, G=G, K4=4 * K, ROW=ROW, BLOCK=BLOCK,
            TRANSPOSED_2X4=True, K_ISLAND=4,
        )
        torch.cuda.synchronize()
        assert torch.equal(hq_f.view(torch.uint8), hq_ref.view(torch.uint8))
        assert torch.equal(sc_swz_f, sc_swz_ref)
        assert torch.equal(gi_f, gi_ref)
        assert torch.equal(gw_f.view(torch.uint8), gw_ref.view(torch.uint8))

    # 2. 50x CUDA Graph capture + mutated-input replay
    L_cg = 64
    total_cg = 8 * L_cg
    t_pad_cg = ((total_cg + 127) // 128) * 128
    g_pad_cg = ((G + 3) // 4) * 4
    cg_x = torch.randn((L_cg, H), device=device, dtype=torch.bfloat16)
    cg_ids = torch.randint(0, NUM_EXPERTS, (L_cg, K), device=device, dtype=torch.int32)
    cg_w = torch.rand((L_cg, K), device=device, dtype=torch.float32)
    cg_nreal = torch.tensor(45, device=device, dtype=torch.int32)
    cg_ploc = torch.empty((L_cg, ROW // 2), device=device, dtype=torch.bfloat16)
    cg_pglob = torch.empty((total_cg, ROW // 2), device=device, dtype=torch.bfloat16)
    cg_hq = torch.empty((total_cg, H), device=device, dtype=torch.float8_e4m3fn)
    cg_sf = torch.empty((t_pad_cg * g_pad_cg,), device=device, dtype=torch.uint8)
    cg_gi = torch.empty((total_cg, K), device=device, dtype=torch.int32)
    cg_gw = torch.empty((total_cg, K), device=device, dtype=torch.float32)

    def _run_cg():
        _quantize_and_pack_routed_rows_kernel[(L_cg, triton.cdiv(H, BLOCK))](
            cg_x, cg_ids.view(torch.uint8), cg_w.view(torch.uint8),
            cg_ploc.view(torch.float8_e4m3fn), cg_ploc.view(torch.uint8),
            cg_nreal, cg_x.stride(0),
            H=H, G=G, K4=4 * K, NUM_EXPERTS=NUM_EXPERTS, ROW=ROW,
            BLOCK_H=BLOCK, TAIL_BLOCK=TAIL_BLOCK,
        )
        _unpack_and_swizzle_routed_rows_kernel[(t_pad_cg, triton.cdiv(ROW, BLOCK))](
            cg_pglob.view(torch.uint8), cg_hq.view(torch.uint8), cg_sf,
            cg_gi.view(torch.uint8), cg_gw.view(torch.uint8),
            total_cg, L_cg, H=H, G=G, K4=4 * K, ROW=ROW, BLOCK=BLOCK,
            TRANSPOSED_2X4=True, K_ISLAND=4,
        )

    for _ in range(3):
        _run_cg()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run_cg()
    for it in range(50):
        cg_x.normal_(0.0, 1.5)
        cg_ids.random_(0, NUM_EXPERTS)
        cg_w.uniform_(0.0, 1.0)
        cg_nreal.fill_(10 + (it % (L_cg - 10)))
        cg_pglob.view(torch.uint8).random_(0, 255)
        g.replay()
    torch.cuda.synchronize()
    q_r, s_r = mxfp8_quantize(cg_x, is_sf_swizzled_layout=False, alignment=32)
    p_r = torch.empty_like(cg_ploc)
    _pack_routed_rows_kernel[(L_cg, triton.cdiv(ROW, BLOCK))](
        q_r.view(torch.uint8), s_r.view(torch.uint8), cg_ids.view(torch.uint8),
        cg_w.view(torch.uint8), p_r.view(torch.uint8), cg_nreal,
        H=H, G=G, K4=4 * K, TOPK=K, NUM_EXPERTS=NUM_EXPERTS, ROW=ROW, BLOCK=BLOCK,
    )
    torch.cuda.synchronize()
    cg_50x_exact = bool(torch.equal(cg_ploc.view(torch.uint8), p_r.view(torch.uint8)))

    # 3. Timing sweep across per-rank token counts L
    tokens = [int(x) for x in args.tokens.split(",") if x.strip()]
    rows = []
    for L in tokens:
        total = 8 * L
        t_pad = ((total + 127) // 128) * 128
        g_pad = ((G + 3) // 4) * 4
        x = torch.randn((L, H), device=device, dtype=torch.bfloat16)
        ids = torch.randint(0, NUM_EXPERTS, (L, K), device=device, dtype=torch.int32)
        w = torch.rand((L, K), device=device, dtype=torch.float32)
        n_real = torch.tensor(L, device=device, dtype=torch.int32)
        ploc = torch.empty((L, ROW // 2), device=device, dtype=torch.bfloat16)
        pglob = torch.empty((total, ROW // 2), device=device, dtype=torch.bfloat16)
        canon = torch.empty_like(pglob)
        hq = torch.empty((total, H), device=device, dtype=torch.float8_e4m3fn)
        sc_lin = torch.empty((total, G), device=device, dtype=torch.uint8)
        sc_swz = torch.empty((t_pad * g_pad,), device=device, dtype=torch.uint8)
        gi = torch.empty((total, K), device=device, dtype=torch.int32)
        gw = torch.empty((total, K), device=device, dtype=torch.float32)

        def run_legacy():
            qr, sr = mxfp8_quantize(x, is_sf_swizzled_layout=False, alignment=32)
            _pack_routed_rows_kernel[(L, triton.cdiv(ROW, BLOCK))](
                qr.view(torch.uint8), sr.view(torch.uint8), ids.view(torch.uint8),
                w.view(torch.uint8), ploc.view(torch.uint8), n_real,
                H=H, G=G, K4=4 * K, TOPK=K, NUM_EXPERTS=NUM_EXPERTS, ROW=ROW, BLOCK=BLOCK,
            )
            canon.view(2, 4, L, ROW // 2).copy_(pglob.view(4, 2, L, ROW // 2).transpose(0, 1))
            _unpack_routed_rows_kernel[(total, triton.cdiv(ROW, BLOCK))](
                canon.view(torch.uint8), hq.view(torch.uint8), sc_lin,
                gi.view(torch.uint8), gw.view(torch.uint8),
                H=H, G=G, K4=4 * K, ROW=ROW, BLOCK=BLOCK,
            )
            block_scale_interleave(sc_lin)

        def run_fused():
            _quantize_and_pack_routed_rows_kernel[(L, triton.cdiv(H, BLOCK))](
                x, ids.view(torch.uint8), w.view(torch.uint8),
                ploc.view(torch.float8_e4m3fn), ploc.view(torch.uint8),
                n_real, x.stride(0),
                H=H, G=G, K4=4 * K, NUM_EXPERTS=NUM_EXPERTS, ROW=ROW,
                BLOCK_H=BLOCK, TAIL_BLOCK=TAIL_BLOCK,
            )
            _unpack_and_swizzle_routed_rows_kernel[(t_pad, triton.cdiv(ROW, BLOCK))](
                pglob.view(torch.uint8), hq.view(torch.uint8), sc_swz,
                gi.view(torch.uint8), gw.view(torch.uint8),
                total, L, H=H, G=G, K4=4 * K, ROW=ROW, BLOCK=BLOCK,
                TRANSPOSED_2X4=True, K_ISLAND=4,
            )

        leg_us = bench_us(run_legacy)
        fus_us = bench_us(run_fused)
        rows.append(
            {
                "L": L,
                "total_8L": total,
                "legacy_pack_unpack_us": round(leg_us, 2),
                "fused_pack_unpack_us": round(fus_us, 2),
                "speedup": round(leg_us / max(fus_us, 1e-6), 3),
                "saved_us_per_layer": round(leg_us - fus_us, 2),
            }
        )

    print(
        json.dumps(
            {
                "ts": time.time(),
                "gpu_idx": gpu_idx,
                "hidden": H,
                "topk": K,
                "mxfp8_row_bytes": ROW,
                "bf16_wire_bytes": BF16_WIRE_BYTES,
                "wire_bytes_reduction_pct": round((1.0 - ROW / BF16_WIRE_BYTES) * 100.0, 2),
                "parity_bit_exact": True,
                "pad_id_384_verified": True,
                "cg_50x_mutated_bit_exact": cg_50x_exact,
                "rows": rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
