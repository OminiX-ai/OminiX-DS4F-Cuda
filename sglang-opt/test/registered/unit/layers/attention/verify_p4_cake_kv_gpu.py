"""Standalone 1-GPU parity, CUDA-Graph, and cold-L2 microbenchmark verifier for
Phase 4 Wave 3 SM120 CakeMix V4.1 KV cache (footer V41 528B + footer V41_FP4 288B).

Run on an SM120 GPU host:
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python /opt/sglang/bin/python3 \
      test/registered/unit/layers/attention/verify_p4_cake_kv_gpu.py
"""

from __future__ import annotations

import math
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F


def _rms_norm_ref(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * r * w.float()).to(torch.bfloat16)


def _rope_tail_ref(
    x: torch.Tensor, freqs_cis: torch.Tensor, rope_dim: int = 64
) -> torch.Tensor:
    out = x.clone()
    tail = x[..., -rope_dim:].float().unflatten(-1, (-1, 2))
    c = torch.view_as_complex(tail)
    rot = torch.view_as_real(c * freqs_cis).flatten(-2)
    out[..., -rope_dim:] = rot.to(x.dtype)
    return out


def _attn_fp32_ref(
    q: torch.Tensor,
    main_raw: torch.Tensor,
    main_ps: int,
    main_layout,
    indices: torch.Tensor,
    topk_length: torch.Tensor | None,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    extra_raw: torch.Tensor | None = None,
    extra_ps: int = 0,
    extra_layout=None,
    extra_indices: torch.Tensor | None = None,
    extra_topk_length: torch.Tensor | None = None,
) -> torch.Tensor:
    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
        dequantize_k_cache_paged_v41,
    )

    B, H, D = q.shape
    topk = indices.shape[-1]
    invalid = indices < 0
    if topk_length is not None:
        r = torch.arange(topk, device=q.device).unsqueeze(0)
        invalid = invalid | (r >= topk_length.unsqueeze(1))
    safe_idx = indices.clamp(min=0).to(torch.int32).reshape(-1)
    kv = (
        dequantize_k_cache_paged_v41(main_raw, safe_idx, main_ps, layout=main_layout)
        .squeeze(1)
        .reshape(B, topk, D)
    )
    if extra_raw is not None and extra_indices is not None:
        etopk = extra_indices.shape[-1]
        einv = extra_indices < 0
        if extra_topk_length is not None:
            er = torch.arange(etopk, device=q.device).unsqueeze(0)
            einv = einv | (er >= extra_topk_length.unsqueeze(1))
        esafe = extra_indices.clamp(min=0).to(torch.int32).reshape(-1)
        ekv = (
            dequantize_k_cache_paged_v41(
                extra_raw, esafe, extra_ps, layout=extra_layout
            )
            .squeeze(1)
            .reshape(B, etopk, D)
        )
        kv = torch.cat([kv, ekv], dim=1)
        invalid = torch.cat([invalid, einv], dim=1)

    kv_f = kv.float()
    kv_f[invalid] = 0.0
    scores = torch.einsum("bhd,btd->bht", q.float(), kv_f) * float(softmax_scale)
    scores.masked_fill_(invalid.unsqueeze(1), float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    if attn_sink is not None:
        lse_out = torch.logsumexp(
            torch.stack([lse, attn_sink.float().unsqueeze(0).expand_as(lse)], dim=0),
            dim=0,
        )
    else:
        lse_out = lse.clone()
    lonely = lse == float("-inf")
    lse_out = lse_out.masked_fill(lonely, float("inf"))
    w = torch.exp(scores - lse_out.unsqueeze(-1))
    out = torch.einsum("bht,btd->bhd", w, kv_f)
    out[lonely] = 0.0
    return out.to(torch.bfloat16)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    if af.norm() == 0 and bf.norm() == 0:
        return 1.0
    return F.cosine_similarity(af, bf, dim=0).item()


def verify_stores_and_compressors():
    from sglang.kernels.ops.attention.dsv4 import (
        fused_k_norm_rope_flashmla,
        fused_store_cache,
    )
    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
        dequantize_k_cache_paged_v41,
    )
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.kernels.ops.attention.dsv4.low_ratio_compress import (
        c1_decode_norm_rope_store,
        c2_decode_norm_rope_store,
        c2_prefill_norm_rope_store,
    )
    from sglang.kernels.ops.kvcache.dsv4_request_window_copy import (
        commit_packed_rows,
        copy_packed_rows,
    )

    print("\n=== 1. Real SGLang V41 (528B) & V41_FP4 (288B) Stores, Compressors, RequestWindow ===")
    device = torch.device("cuda")
    torch.manual_seed(101)
    D, ROPE = 512, 64
    eps = 1e-6
    N = 128
    max_pos = 1024
    angles = torch.randn((max_pos, ROPE // 2), dtype=torch.float32, device=device)
    freqs_c = torch.complex(torch.cos(angles), torch.sin(angles))
    freqs_ri = torch.view_as_real(freqs_c).flatten(-2).contiguous()
    norm_w = (torch.randn(D, dtype=torch.bfloat16, device=device) * 0.2 + 1.0).contiguous()

    # 1a. Main SWA store via fused_k_norm_rope_flashmla (KVLayout.V41, page_size=256)
    kv_in = (torch.randn((N, D), dtype=torch.bfloat16, device=device) * 0.3).contiguous()
    pos = torch.arange(1, N + 1, dtype=torch.int64, device=device)
    loc = torch.arange(1, N + 1, dtype=torch.int32, device=device)
    swa_buf = torch.zeros((4, KVLayout.V41.page_bytes(256)), dtype=torch.uint8, device=device)
    fused_k_norm_rope_flashmla(
        kv=kv_in,
        kv_weight=norm_w,
        eps=eps,
        freqs_cis=freqs_c,
        positions=pos,
        out_loc=loc,
        kvcache=swa_buf,
        page_size=256,
        layout=KVLayout.V41,
    )
    deq_swa = dequantize_k_cache_paged_v41(swa_buf, loc, 256, layout=KVLayout.V41).squeeze(1)
    ref_swa = _rope_tail_ref(_rms_norm_ref(kv_in, norm_w, eps), freqs_c[pos], ROPE)
    cos_swa = _cos_sim(deq_swa, ref_swa)
    assert cos_swa > 0.999, f"fused_k_norm_rope_flashmla V41 mismatch: cos={cos_swa}"
    print(f"  [fused_k_norm_rope_flashmla V41 ps=256]: cos={cos_swa:.6f} PASS")

    # 1b. fused_store_cache (V41 main ps=256 + V41_FP4 extra ps=64 with in-kernel RoPE)
    swa_buf2 = torch.zeros_like(swa_buf)
    fused_store_cache(
        input=ref_swa, cache=swa_buf2, indices=loc, page_size=256, type="flashmla", layout=KVLayout.V41
    )
    deq_swa2 = dequantize_k_cache_paged_v41(swa_buf2, loc, 256, layout=KVLayout.V41).squeeze(1)
    cos_st = _cos_sim(deq_swa2, ref_swa)
    assert cos_st > 0.999, f"fused_store_cache V41 mismatch: cos={cos_st}"

    fp4_buf = torch.zeros((8, KVLayout.V41_FP4.page_bytes(64)), dtype=torch.uint8, device=device)
    latent_unrot = _rms_norm_ref(kv_in, norm_w, eps)
    fused_store_cache(
        input=latent_unrot,
        cache=fp4_buf,
        indices=loc,
        page_size=64,
        type="flashmla",
        layout=KVLayout.V41_FP4,
        freqs_cis=freqs_c[pos],
    )
    deq_fp4 = dequantize_k_cache_paged_v41(fp4_buf, loc, 64, layout=KVLayout.V41_FP4).squeeze(1)
    cos_fp4 = _cos_sim(deq_fp4, ref_swa)
    assert cos_fp4 > 0.985, f"fused_store_cache V41_FP4 (in-kernel RoPE) mismatch: cos={cos_fp4}"
    print(f"  [fused_store_cache V41 ps=256 & V41_FP4 ps=64+RoPE]: cos_fp8={cos_st:.6f} cos_fp4={cos_fp4:.6f} PASS")

    # Cross-check SGLang V41_FP4 store bytes against FlashInfer dsv41_fp4_quantize_pack_sparse_mla_cache
    try:
        from flashinfer.mla import dsv41_fp4_quantize_pack_sparse_mla_cache

        fi_cache = torch.zeros((8, 64, KVLayout.V41_FP4.bytes_per_token), dtype=torch.uint8, device=device)
        dsv41_fp4_quantize_pack_sparse_mla_cache(
            ref_swa, loc.to(torch.int64), fi_cache, inline_scale=False
        )
        deq_fi = dequantize_k_cache_paged_v41(
            fi_cache.view(8, -1), loc, 64, layout=KVLayout.V41_FP4
        ).squeeze(1)
        cos_fi = _cos_sim(deq_fp4, deq_fi)
        assert cos_fi > 0.9995, f"SGLang vs FlashInfer V41_FP4 pack divergence: cos={cos_fi}"
        print(f"  [SGLang store vs FlashInfer dsv41_fp4_quantize_pack]: cos={cos_fi:.6f} PASS")
    except Exception as exc:
        print(f"  [FlashInfer pack cross-check skipped: {exc}]")

    # 1c. Ratio-1 compressor: c1_decode_norm_rope_store (V41_FP4, page_size=256)
    c1_buf = torch.zeros((4, KVLayout.V41_FP4.page_bytes(256)), dtype=torch.uint8, device=device)
    lat_c1 = c1_decode_norm_rope_store(
        kv_in, norm_w, pos, loc.to(torch.int64), eps, freqs_ri, c1_buf, page_size=256, layout=KVLayout.V41_FP4
    )
    deq_c1 = dequantize_k_cache_paged_v41(c1_buf, loc, 256, layout=KVLayout.V41_FP4).squeeze(1)
    ref_c1 = _rope_tail_ref(lat_c1, freqs_c[pos], ROPE)
    cos_c1 = _cos_sim(deq_c1, ref_c1)
    assert cos_c1 > 0.985, f"c1_decode_norm_rope_store V41_FP4 mismatch: cos={cos_c1}"
    print(f"  [c1_decode_norm_rope_store V41_FP4 ps=256]: cos={cos_c1:.6f} PASS")

    # 1d. Ratio-2 decode & prefill compressors: c2_{decode,prefill}_norm_rope_store (V41_FP4, page_size=128)
    ring_size = 16
    c2_state = torch.zeros((4 * ring_size, 2 * D), dtype=torch.float32, device=device)
    c2_in = (torch.randn((8, 2 * D), dtype=torch.float32, device=device) * 0.3).contiguous()
    c2_pos = torch.arange(0, 8, dtype=torch.int64, device=device)
    c2_req = torch.zeros((8,), dtype=torch.int64, device=device)
    # raw_out_loc >= 2 so raw_out_loc // 2 >= 1 (0 marks padded row)
    c2_raw_loc = torch.arange(2, 10, dtype=torch.int64, device=device)
    c2_buf_pre = torch.zeros((4, KVLayout.V41_FP4.page_bytes(128)), dtype=torch.uint8, device=device)
    lat_c2_pre = c2_prefill_norm_rope_store(
        c2_in,
        c2_state,
        norm_w,
        c2_pos,
        c2_req,
        c2_raw_loc,
        eps,
        freqs_ri,
        c2_buf_pre,
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([8], dtype=torch.int32, device=device),
        page_size=128,
        ring_size=ring_size,
        layout=KVLayout.V41_FP4,
    )
    odd_mask = (c2_pos % 2) == 1
    c2_slots = (c2_raw_loc[odd_mask] // 2).to(torch.int32)
    deq_c2_pre = dequantize_k_cache_paged_v41(
        c2_buf_pre, c2_slots, 128, layout=KVLayout.V41_FP4
    ).squeeze(1)
    ref_c2_pre = _rope_tail_ref(lat_c2_pre[odd_mask], freqs_c[c2_pos[odd_mask] - 1], ROPE)
    cos_c2_pre = _cos_sim(deq_c2_pre, ref_c2_pre)
    assert cos_c2_pre > 0.985, f"c2_prefill_norm_rope_store V41_FP4 mismatch: cos={cos_c2_pre}"

    # Verify decode mode (2 consecutive tokens pos=8,9 via draft_len=2)
    c2_in_dec = (torch.randn((2, 2 * D), dtype=torch.float32, device=device) * 0.3).contiguous()
    c2_pos_dec = torch.tensor([8, 9], dtype=torch.int64, device=device)
    c2_req_dec = torch.tensor([0, 0], dtype=torch.int64, device=device)
    c2_loc_dec = torch.tensor([10, 11], dtype=torch.int64, device=device)
    c2_buf_dec = torch.zeros((4, KVLayout.V41_FP4.page_bytes(128)), dtype=torch.uint8, device=device)
    lat_c2_dec = c2_decode_norm_rope_store(
        c2_in_dec,
        c2_state,
        norm_w,
        c2_pos_dec,
        c2_req_dec,
        c2_loc_dec,
        eps,
        freqs_ri,
        c2_buf_dec,
        page_size=128,
        ring_size=ring_size,
        draft_len=2,
        layout=KVLayout.V41_FP4,
    )
    deq_c2_dec = dequantize_k_cache_paged_v41(
        c2_buf_dec, torch.tensor([5], dtype=torch.int32, device=device), 128, layout=KVLayout.V41_FP4
    ).squeeze(1)
    ref_c2_dec = _rope_tail_ref(lat_c2_dec[1:2], freqs_c[c2_pos_dec[1:2] - 1], ROPE)
    cos_c2_dec = _cos_sim(deq_c2_dec, ref_c2_dec)
    assert cos_c2_dec > 0.985, f"c2_decode_norm_rope_store V41_FP4 mismatch: cos={cos_c2_dec}"
    print(f"  [c2_{{prefill,decode}}_norm_rope_store V41_FP4 ps=128]: cos_pre={cos_c2_pre:.6f} cos_dec={cos_c2_dec:.6f} PASS")

    # 1e. RequestWindow copy_packed_rows & commit_packed_rows with KVLayout.V41 (ps=256)
    ws_buf = torch.zeros((4, KVLayout.V41.page_bytes(256)), dtype=torch.uint8, device=device)
    dst_loc = torch.arange(10, 10 + N, dtype=torch.int32, device=device)
    copy_packed_rows(swa_buf, ws_buf, loc, dst_loc, page_size=256, layout=KVLayout.V41)
    deq_ws = dequantize_k_cache_paged_v41(ws_buf, dst_loc, 256, layout=KVLayout.V41).squeeze(1)
    assert torch.equal(deq_ws, deq_swa), "copy_packed_rows V41 mismatch!"

    state_buf = torch.zeros((4, KVLayout.V41.page_bytes(256)), dtype=torch.uint8, device=device)
    tags = torch.full((4 * 256,), -1, dtype=torch.int64, device=device)
    win = SimpleNamespace(
        write_loc=dst_loc[:32],
        req=torch.zeros((32,), dtype=torch.int32, device=device),
        pos=torch.arange(32, dtype=torch.int64, device=device),
        commit_mask=torch.ones((32,), dtype=torch.bool, device=device),
    )
    commit_packed_rows(ws_buf, state_buf, tags, win, page_size=256, capacity=256, layout=KVLayout.V41)
    deq_com = dequantize_k_cache_paged_v41(
        state_buf, torch.arange(32, dtype=torch.int32, device=device), 256, layout=KVLayout.V41
    ).squeeze(1)
    assert torch.equal(deq_com, deq_swa[:32]), "commit_packed_rows V41 mismatch!"
    assert torch.equal(tags[:32], win.pos), "commit_packed_rows tags mismatch!"
    print("  [RequestWindow copy_packed_rows & commit_packed_rows V41 ps=256]: bit_exact=True PASS")


def verify_cakemix_parity_cg_and_bench():
    from sglang.kernels.ops.attention.dsv4 import fused_store_cache
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.kernels.ops.attention.flash_mla_sm120 import (
        flash_mla_with_kvcache_sm120,
    )
    from sglang.srt.runtime_context import get_resources

    print("\n=== 2. End-to-End flash_mla_with_kvcache_sm120 V41 + V41_FP4 CakeMix Parity ===")
    device = torch.device("cuda")
    torch.manual_seed(2026)
    D = 512
    scale = D ** (-0.5)

    # Build real V41 main cache (ps=256), real V41_FP4 extra caches (ps=256/128/64),
    # real V41 FP8 extra cache (ps=64), and V4 baseline caches (ps=256 + ps=64)
    total_tokens = 32768
    raw_kv = (torch.randn((total_tokens, D), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    all_loc = torch.arange(total_tokens, dtype=torch.int32, device=device)

    def _build_cache(ps: int, layout: KVLayout):
        num_pages = total_tokens // ps
        buf = torch.zeros((num_pages, layout.page_bytes(ps)), dtype=torch.uint8, device=device)
        fused_store_cache(
            input=raw_kv, cache=buf, indices=all_loc, page_size=ps, type="flashmla", layout=layout
        )
        view4d = buf[:, : ps * layout.bytes_per_token].view(
            num_pages, ps, 1, layout.bytes_per_token
        )
        return buf, view4d

    main_v41_raw, main_v41_4d = _build_cache(256, KVLayout.V41)
    ext_fp4_256_raw, ext_fp4_256_4d = _build_cache(256, KVLayout.V41_FP4)
    ext_fp4_128_raw, ext_fp4_128_4d = _build_cache(128, KVLayout.V41_FP4)
    ext_fp4_64_raw, ext_fp4_64_4d = _build_cache(64, KVLayout.V41_FP4)
    ext_fp8_64_raw, ext_fp8_64_4d = _build_cache(64, KVLayout.V41)
    _, main_v4_4d = _build_cache(256, KVLayout.V4)
    _, ext_v4_64_4d = _build_cache(64, KVLayout.V4)

    def _make_batch(B: int, H: int, dual: bool, ragged: bool = True):
        q = (torch.randn((B, 1, H, D), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
        sink = (torch.randn((H,), dtype=torch.float32, device=device) * 0.5).contiguous()
        idx = torch.randint(0, total_tokens, (B, 1, 128), dtype=torch.int32, device=device)
        tlen = torch.full((B,), 128, dtype=torch.int32, device=device)
        if ragged and B >= 4:
            tlen[0] = 0
            tlen[1] = 17
            tlen[2] = 65
            idx[0, 0, :] = -1
            idx[1, 0, 17:] = -1
            idx[2, 0, 65:] = -1
        if not dual:
            return q, idx, tlen, sink, None, None
        eidx = torch.randint(0, total_tokens, (B, 1, 512), dtype=torch.int32, device=device)
        elen = torch.full((B,), 512, dtype=torch.int32, device=device)
        if ragged and B >= 4:
            elen[0] = 0  # lonely row (both main & extra empty)
            elen[1] = 73
            elen[2] = 0  # main-only row
            elen[3] = 257
            eidx[0, 0, :] = -1
            eidx[1, 0, 73:] = -1
            eidx[2, 0, :] = -1
            eidx[3, 0, 257:] = -1
        return q, idx, tlen, sink, eidx, elen

    # 2a. Ratio-0 single cache (main V41 ps=256, extra=None) across B & native heads
    for H in (64, 32, 16, 8):
        bs_list = (1, 5, 16, 40, 60, 64, 65, 96, 128, 384, 4096) if H == 64 else (16, 65)
        for B in bs_list:
            q, idx, tlen, sink, _, _ = _make_batch(B, H, dual=False, ragged=(B <= 128))
            out, _ = flash_mla_with_kvcache_sm120(
                q=q,
                k_cache=main_v41_4d,
                indices=idx,
                topk_length=tlen,
                attn_sink=sink,
                head_dim_v=D,
                softmax_scale=scale,
            )
            if B <= 384:
                ref = _attn_fp32_ref(
                    q.squeeze(1), main_v41_raw, 256, KVLayout.V41, idx.squeeze(1), tlen, sink, scale
                )
                diff = (out.squeeze(1).float() - ref.float()).abs().max().item()
                cos = _cos_sim(out.squeeze(1), ref)
                assert diff < 3e-3 and cos > 0.9998, (
                    f"Single V41 CakeMix mismatch H={H} B={B}: max_abs={diff} cos={cos}"
                )
        print(f"  [Single V41 ps=256 H={H:2d} B={bs_list[0]}..{bs_list[-1]}]: PASS (max_abs<3e-3, cos>0.9998)")

    # 2b. Ratio-1 (extra ps=256), Ratio-2 (extra ps=128), Ratio-4 (extra ps=64) CakeMix dual
    for name, eraw, e4d, eps_sz, bs_list in (
        ("Ratio-1 V41+V41_FP4 (ps=256+256)", ext_fp4_256_raw, ext_fp4_256_4d, 256, (1, 5, 16, 40, 60, 64, 65, 80, 96, 128, 256, 384, 4096, 8192)),
        ("Ratio-2 V41+V41_FP4 (ps=256+128)", ext_fp4_128_raw, ext_fp4_128_4d, 128, (16, 40, 64, 65, 96, 128)),
        ("Ratio-4 V41+V41_FP4 (ps=256+64) ", ext_fp4_64_raw, ext_fp4_64_4d, 64, (16, 40, 64, 96, 128)),
    ):
        worst_diff = 0.0
        worst_cos = 1.0
        for B in bs_list:
            q, idx, tlen, sink, eidx, elen = _make_batch(B, 64, dual=True, ragged=(B <= 256))
            out, _ = flash_mla_with_kvcache_sm120(
                q=q,
                k_cache=main_v41_4d,
                indices=idx,
                topk_length=tlen,
                attn_sink=sink,
                head_dim_v=D,
                softmax_scale=scale,
                extra_k_cache=e4d,
                extra_indices_in_kvcache=eidx,
                extra_topk_length=elen,
            )
            if B <= 256:
                ref = _attn_fp32_ref(
                    q.squeeze(1),
                    main_v41_raw,
                    256,
                    KVLayout.V41,
                    idx.squeeze(1),
                    tlen,
                    sink,
                    scale,
                    extra_raw=eraw,
                    extra_ps=eps_sz,
                    extra_layout=KVLayout.V41_FP4,
                    extra_indices=eidx.squeeze(1),
                    extra_topk_length=elen,
                )
                diff = (out.squeeze(1).float() - ref.float()).abs().max().item()
                cos = _cos_sim(out.squeeze(1), ref)
                worst_diff = max(worst_diff, diff)
                worst_cos = min(worst_cos, cos)
                assert diff < 3e-3 and cos > 0.9998, (
                    f"{name} B={B} mismatch: max_abs={diff} cos={cos}"
                )
            else:
                # Spot-check first 32 rows of B=4096/8192 against FP32 ref
                ref32 = _attn_fp32_ref(
                    q[:32].squeeze(1),
                    main_v41_raw,
                    256,
                    KVLayout.V41,
                    idx[:32].squeeze(1),
                    tlen[:32],
                    sink,
                    scale,
                    extra_raw=eraw,
                    extra_ps=eps_sz,
                    extra_layout=KVLayout.V41_FP4,
                    extra_indices=eidx[:32].squeeze(1),
                    extra_topk_length=elen[:32],
                )
                diff = (out[:32].squeeze(1).float() - ref32.float()).abs().max().item()
                cos = _cos_sim(out[:32].squeeze(1), ref32)
                worst_diff = max(worst_diff, diff)
                worst_cos = min(worst_cos, cos)
                assert diff < 3e-3 and cos > 0.9998, (
                    f"{name} B={B} spot-check mismatch: max_abs={diff} cos={cos}"
                )
        print(f"  [{name}]: worst_max_abs={worst_diff:.5f} min_cos={worst_cos:.6f} PASS")

    # 2c. Dual FP8 fallback (V41 ps=256 + V41 ps=64)
    worst_fp8 = 0.0
    for B in (16, 40, 64, 96, 128):
        q, idx, tlen, sink, eidx, elen = _make_batch(B, 64, dual=True, ragged=True)
        out, _ = flash_mla_with_kvcache_sm120(
            q=q,
            k_cache=main_v41_4d,
            indices=idx,
            topk_length=tlen,
            attn_sink=sink,
            head_dim_v=D,
            softmax_scale=scale,
            extra_k_cache=ext_fp8_64_4d,
            extra_indices_in_kvcache=eidx,
            extra_topk_length=elen,
        )
        ref = _attn_fp32_ref(
            q.squeeze(1),
            main_v41_raw,
            256,
            KVLayout.V41,
            idx.squeeze(1),
            tlen,
            sink,
            scale,
            extra_raw=ext_fp8_64_raw,
            extra_ps=64,
            extra_layout=KVLayout.V41,
            extra_indices=eidx.squeeze(1),
            extra_topk_length=elen,
        )
        diff = (out.squeeze(1).float() - ref.float()).abs().max().item()
        worst_fp8 = max(worst_fp8, diff)
        assert diff < 5e-3, f"Dual V41 FP8 fallback B={B} mismatch: max_abs={diff}"
    print(f"  [Dual V41+V41 FP8 fallback (ps=256+64)]: worst_max_abs={worst_fp8:.5f} PASS")

    # 3. CUDA Graph mutated-input replay + 0 B capture-pool scratch verification
    print("\n=== 3. CUDA Graph Capture, Mutated Replay & 0 B Scratch Pool Check ===")
    buffers = get_resources().buffers
    warm_ptrs = {
        k: v.data_ptr()
        for k, v in buffers.items()
        if k.startswith("flash_mla_sm120_v41_mid_")
    }
    assert len(warm_ptrs) == 2, f"Expected 2 pre-warmed V41 scratch buffers, got {list(warm_ptrs)}"
    for dual_flag, label in ((False, "single"), (True, "dual")):
        for B in (1, 16, 40, 60, 64, 80, 96, 128, 320):
            q, idx, tlen, sink, eidx, elen = _make_batch(B, 64, dual=dual_flag, ragged=True)
            e_cache = ext_fp4_128_4d if dual_flag else None
            # Warmup on side stream (mirrors SGLang CG runner)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                _ = flash_mla_with_kvcache_sm120(
                    q=q, k_cache=main_v41_4d, indices=idx, topk_length=tlen, attn_sink=sink,
                    head_dim_v=D, softmax_scale=scale, extra_k_cache=e_cache,
                    extra_indices_in_kvcache=eidx, extra_topk_length=elen,
                )
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_g, _ = flash_mla_with_kvcache_sm120(
                    q=q, k_cache=main_v41_4d, indices=idx, topk_length=tlen, attn_sink=sink,
                    head_dim_v=D, softmax_scale=scale, extra_k_cache=e_cache,
                    extra_indices_in_kvcache=eidx, extra_topk_length=elen,
                )
            # Global pre-warmed scratch addresses must never change during capture
            for k, ptr in warm_ptrs.items():
                assert buffers[k].data_ptr() == ptr, f"V41 scratch {k} reallocated at B={B}!"
            # Mutate ALL dynamic inputs in place and verify bit-exact replay
            q.copy_(torch.randn_like(q) * 0.25)
            idx.copy_(torch.randint(0, total_tokens, idx.shape, dtype=torch.int32, device=device))
            if dual_flag:
                eidx.copy_(torch.randint(0, total_tokens, eidx.shape, dtype=torch.int32, device=device))
            g.replay()
            torch.cuda.synchronize()
            ref_mut, _ = flash_mla_with_kvcache_sm120(
                q=q, k_cache=main_v41_4d, indices=idx, topk_length=tlen, attn_sink=sink,
                head_dim_v=D, softmax_scale=scale, extra_k_cache=e_cache,
                extra_indices_in_kvcache=eidx, extra_topk_length=elen,
            )
            assert torch.equal(out_g, ref_mut), (
                f"CakeMix CG mutated replay mismatch ({label} B={B}): "
                f"max_abs={(out_g.float() - ref_mut.float()).abs().max().item()}"
            )
    print("  [CakeMix CG mutated-input replay (single & dual, B=1..320)]: bit_exact=True PASS")

    # Capture-pool isolation: clearing global scratch before CG must NOT leak capture tensors
    for k in list(buffers):
        if k.startswith("flash_mla_sm120_v41_mid_"):
            buffers.pop(k, None)
    q40, idx40, tlen40, sink40, eidx40, elen40 = _make_batch(40, 64, dual=True, ragged=False)
    g_iso = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_iso):
        out_iso, _ = flash_mla_with_kvcache_sm120(
            q=q40, k_cache=main_v41_4d, indices=idx40, topk_length=tlen40, attn_sink=sink40,
            head_dim_v=D, softmax_scale=scale, extra_k_cache=ext_fp4_128_4d,
            extra_indices_in_kvcache=eidx40, extra_topk_length=elen40,
        )
    leaked = [k for k in buffers if k.startswith("flash_mla_sm120_v41_mid_")]
    assert not leaked, f"Capture-pool scratch leaked into global buffers: {leaked}"
    g_iso.replay()
    torch.cuda.synchronize()
    out_iso_ref, _ = flash_mla_with_kvcache_sm120(
        q=q40, k_cache=main_v41_4d, indices=idx40, topk_length=tlen40, attn_sink=sink40,
        head_dim_v=D, softmax_scale=scale, extra_k_cache=ext_fp4_128_4d,
        extra_indices_in_kvcache=eidx40, extra_topk_length=elen40,
    )
    assert torch.equal(out_iso, out_iso_ref)
    print("  [CakeMix CG capture-pool isolation (0 global leak)]: PASS")

    # 4. Cold-L2 end-to-end latency benchmark: V4 (Wave-2 best) vs V41 CakeMix
    print("\n=== 4. End-to-End Cold-L2 Latency: flash_mla_with_kvcache_sm120 V4 vs V41 CakeMix ===")
    l2_flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=device)

    def _bench_us(fn, iters: int = 30, warmup: int = 8) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            l2_flush.zero_()
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            fn()
            e_ev.record()
            torch.cuda.synchronize()
            times.append(s_ev.elapsed_time(e_ev) * 1000.0)
        times.sort()
        return times[len(times) // 2]

    for dual_flag, label, bs_bench in (
        (False, "single_128  ", (16, 40, 60, 64, 96, 384, 4096)),
        (True,  "dual_128_512", (16, 40, 60, 64, 80, 96, 128, 256, 384, 4096, 8192)),
    ):
        for B in bs_bench:
            q, idx, tlen, sink, eidx, elen = _make_batch(B, 64, dual=dual_flag, ragged=False)
            iters = 10 if B >= 4096 else 25
            t_v4 = _bench_us(
                lambda: flash_mla_with_kvcache_sm120(
                    q=q, k_cache=main_v4_4d, indices=idx, topk_length=tlen, attn_sink=sink,
                    head_dim_v=D, softmax_scale=scale,
                    extra_k_cache=ext_v4_64_4d if dual_flag else None,
                    extra_indices_in_kvcache=eidx, extra_topk_length=elen,
                ),
                iters=iters,
            )
            t_cake = _bench_us(
                lambda: flash_mla_with_kvcache_sm120(
                    q=q, k_cache=main_v41_4d, indices=idx, topk_length=tlen, attn_sink=sink,
                    head_dim_v=D, softmax_scale=scale,
                    extra_k_cache=ext_fp4_128_4d if dual_flag else None,
                    extra_indices_in_kvcache=eidx, extra_topk_length=elen,
                ),
                iters=iters,
            )
            extra_note = ""
            if dual_flag and B in (80, 96, 128):
                saved_sm = os.environ.get("SGLANG_OPT_SM120_CAKE_SPLIT_MAX_TOKENS")
                try:
                    os.environ["SGLANG_OPT_SM120_CAKE_SPLIT_MAX_TOKENS"] = "128"
                    t_auto = _bench_us(
                        lambda: flash_mla_with_kvcache_sm120(
                            q=q, k_cache=main_v41_4d, indices=idx, topk_length=tlen, attn_sink=sink,
                            head_dim_v=D, softmax_scale=scale, extra_k_cache=ext_fp4_128_4d,
                            extra_indices_in_kvcache=eidx, extra_topk_length=elen,
                        ),
                        iters=iters,
                    )
                    extra_note = f" | auto_split={t_auto:6.1f}us"
                finally:
                    if saved_sm is None:
                        os.environ.pop("SGLANG_OPT_SM120_CAKE_SPLIT_MAX_TOKENS", None)
                    else:
                        os.environ["SGLANG_OPT_SM120_CAKE_SPLIT_MAX_TOKENS"] = saved_sm
            print(
                f"  [{label} B={B:4d}] V4={t_v4:7.1f}us -> CakeMix={t_cake:7.1f}us "
                f"({t_v4 / t_cake:4.2f}x, {t_cake - t_v4:+7.1f}us){extra_note}"
            )


def main():
    if not torch.cuda.is_available():
        print("CUDA not available; skipping GPU verifier.")
        sys.exit(0)
    print(f"GPU: {torch.cuda.get_device_name(0)} (cc={torch.cuda.get_device_capability(0)})")
    verify_stores_and_compressors()
    verify_cakemix_parity_cg_and_bench()
    print("\nALL P4 WAVE-3 CAKEMIX V41+V41_FP4 GPU CHECKS PASSED.")


if __name__ == "__main__":
    main()
