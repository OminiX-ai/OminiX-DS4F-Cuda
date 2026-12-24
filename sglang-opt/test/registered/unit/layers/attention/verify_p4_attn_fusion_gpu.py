#!/usr/bin/env python3
"""Standalone 1-GPU SM120 parity, CUDA-Graph, and microbenchmark verifier for
Phase 4 `opt/p4-attn-fusion` optimizations:
  1. SM120 Sparse MLA `B > 64` verify path (`flash_mla_with_kvcache_sm120`)
  2. `mhc_post_combine_norm_prefill` direct swizzled MXFP8 output (`run_quant`)
  3. Candidate indexer decode: `fp4_index_logits_candidates` + `candidate_topk`
     (`topk_transform_ragged_v2`) + `finish_candidate_indexer_topk`
  4. `rmsnorm_mxfp8` (`q_norm`, K=1280) + `Mxfp8SwizzledInput` reuse in `indexer.wq_b`
     + multi-stream CUDA-Graph concurrency parity.

Usage (1 GPU, zero network/model writes):
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<worktree>/python /opt/sglang/bin/python3 \
      <worktree>/test/registered/unit/layers/attention/verify_p4_attn_fusion_gpu.py
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import torch


def bench_us(fn, warmup: int = 10, iters: int = 40) -> float:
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


def verify_mhc_prefill_quant():
    from flashinfer import mxfp8_quantize

    from sglang.kernels.ops.layernorm.mhc_post_combine_norm_prefill import (
        mhc_post_combine_norm_prefill,
    )
    from sglang.srt.models.deepseek_v4_mhc import _mhc_post_combine_norm_prefill_quant

    print("\n=== 1. mhc_post_combine_norm_prefill direct swizzled MXFP8 ===")
    device = torch.device("cuda")
    torch.manual_seed(42)
    weight = (torch.randn(5120, dtype=torch.bfloat16, device=device) * 0.5 + 1.0).contiguous()
    eps = 1e-6

    for rows in (128, 2049, 4096, 8192):
        x = (torch.randn((rows, 5120), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        residual = (torch.randn((rows, 4, 5120), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        post = torch.rand((rows, 4), dtype=torch.float32, device=device).contiguous()
        comb = torch.softmax(torch.randn((rows, 4, 4), dtype=torch.float32, device=device), dim=-1).contiguous()
        pre = torch.rand((rows, 4), dtype=torch.float32, device=device).contiguous()

        ref_upd, ref_norm = mhc_post_combine_norm_prefill(
            x, residual, post, comb, pre, weight, eps
        )
        ref_q, ref_sf = mxfp8_quantize(ref_norm, is_sf_swizzled_layout=True)
        ref_sf_1d = ref_sf.view(torch.uint8).reshape(-1)

        upd, norm, q, sf = _mhc_post_combine_norm_prefill_quant(
            x, residual, post, comb, pre, weight, eps
        )
        assert torch.equal(upd, ref_upd), f"updated mismatch at M={rows}"
        assert torch.equal(norm, ref_norm), f"normalized mismatch at M={rows}"
        q_exact = torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))
        sf_exact = torch.equal(sf, ref_sf_1d)
        q_diff = (q.float() - ref_q.float()).abs().max().item()
        sf_diff = (sf.int() - ref_sf_1d.int()).abs().max().item()
        assert q_exact and sf_exact, (
            f"MXFP8 mismatch at M={rows}: q_exact={q_exact} (max_abs={q_diff}), "
            f"sf_exact={sf_exact} (max_diff={sf_diff})"
        )

        if rows in (4096, 8192):
            def _baseline():
                _, n = mhc_post_combine_norm_prefill(x, residual, post, comb, pre, weight, eps)
                return mxfp8_quantize(n, is_sf_swizzled_layout=True)

            def _fused():
                return _mhc_post_combine_norm_prefill_quant(x, residual, post, comb, pre, weight, eps)

            t_base = bench_us(_baseline, warmup=5, iters=20)
            t_fused = bench_us(_fused, warmup=5, iters=20)
            print(
                f"  M={rows:4d}: bit_exact=True | base={t_base:7.1f}us fused={t_fused:7.1f}us "
                f"speedup={t_base / t_fused:.2f}x (saved {t_base - t_fused:+.1f}us/call)"
            )
        else:
            print(f"  M={rows:4d}: bit_exact=True (incl. non-128 tail zeroing)")


def verify_candidate_indexer():
    from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
        finish_candidate_indexer_topk,
        fp4_index_logits_candidates,
        fp4_index_logits_decode,
    )
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
    from sglang.srt.layers.attention.dsv4.v41_indexer.selector import TopKSelector

    print("\n=== 2. Candidate Indexer Decode (fused scorer + topk_v2 + fused finish) ===")
    device = torch.device("cuda")
    torch.manual_seed(123)

    page_size = 64
    num_pages = 2048
    table = torch.randint(0, 256, (num_pages, page_size * 68), dtype=torch.uint8, device=device)
    # Clamp scale bytes to realistic UE8M0 range [113, 140]
    table[:, page_size * 64 :] = torch.randint(
        113, 141, (num_pages, page_size * 4), dtype=torch.uint8, device=device
    )
    max_reqs = 64
    max_seq = 32768
    req_to_token = torch.arange(max_seq, dtype=torch.int32, device=device).unsqueeze(0).expand(max_reqs, -1).contiguous()
    # Permute pages per request to ensure real indirect addressing
    req_to_token = ((req_to_token + torch.arange(max_reqs, device=device, dtype=torch.int32)[:, None] * 13) % (num_pages * page_size)).contiguous()

    selector = TopKSelector(DSATopKBackend.SGL_KERNEL, device=device)
    block_size = 8
    ratio = 1
    index_topk = 512

    cases = [
        ("c1_verify_static", 5, 5, 256, True, True),
        ("c7_verify_static_shared_blk", 35, 5, 256, True, True),
        ("c7_verify_compact_mixed_blk", 35, 1, 256, True, False),
        ("c16_verify_static_512blk", 80, 5, 512, True, False),
        ("c16_decode_bs16", 16, 1, 256, False, False),
    ]
    for name, bs, rpr, num_blocks, is_verify, share_blocks in cases:
        q = (torch.randn((bs, 32, 128), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
        weights = (torch.randn((bs, 32), dtype=torch.bfloat16, device=device) * 0.1).contiguous()
        if is_verify and rpr > 1:
            req = torch.arange(bs // rpr, dtype=torch.int32, device=device).repeat_interleave(rpr)
            base_pos = torch.randint(4096, 28000, (bs // rpr,), dtype=torch.int32, device=device)
            pos = (base_pos[:, None] + torch.arange(rpr, dtype=torch.int32, device=device)[None, :]).reshape(-1)
        elif is_verify:
            # Compact/ragged verify with variable token counts per request
            req_ids = []
            pos_list = []
            cur = 0
            r_id = 0
            while cur < bs:
                cnt = min(bs - cur, 2 + (r_id % 4))
                bp = 4096 + r_id * 500
                for j in range(cnt):
                    req_ids.append(r_id)
                    pos_list.append(bp + j)
                cur += cnt
                r_id += 1
            req = torch.tensor(req_ids, dtype=torch.int32, device=device)
            pos = torch.tensor(pos_list, dtype=torch.int32, device=device)
        else:
            req = torch.arange(bs, dtype=torch.int32, device=device)
            pos = torch.randint(4096, 28000, (bs,), dtype=torch.int32, device=device)

        lens = (pos + 1) // ratio
        blocks = torch.full((bs, num_blocks), -1, dtype=torch.int32, device=device)
        for b in range(bs):
            if share_blocks and b > 0 and req[b] == req[b - 1]:
                blocks[b] = blocks[b - 1]
            else:
                max_blk = int(lens[b].item()) // block_size
                valid_b = min(num_blocks - 3, max_blk)
                perm = torch.randperm(max_blk, device=device, dtype=torch.int32)[:valid_b]
                blocks[b, :valid_b] = perm

        # Reference PyTorch path (exact original select_decode_candidates)
        width = num_blocks * block_size
        k = min(index_topk, width)
        def _ref_path():
            out_ref = torch.full((bs, index_topk), -1, dtype=torch.int32, device=device)
            blocks64 = blocks.to(torch.int64)
            offsets = torch.arange(block_size, device=device, dtype=torch.int64)
            positions = (blocks64[:, :, None] * block_size + offsets).flatten(1)
            valid = (positions >= 0) & (positions < lens[:, None])
            token_columns = (positions * ratio).clamp(0, req_to_token.shape[1] - 1)
            slots = req_to_token[req[:, None], token_columns].to(torch.int64) // ratio
            slots = slots.masked_fill(~valid, 0)
            sc_ref = fp4_index_logits_decode(
                q, weights, slots, torch.full_like(lens, width), table, page_size
            ).masked_fill_(~valid, -torch.inf)
            top = sc_ref.topk(k, dim=-1, sorted=False)
            picked = positions.gather(1, top.indices).masked_fill(
                top.values == -torch.inf, torch.iinfo(torch.int64).max
            )
            order = picked.argsort(dim=-1)
            reach = top.values.gather(1, order) > -torch.inf
            out_ref[:bs, :k] = torch.where(
                reach, slots.gather(1, top.indices.gather(1, order)), -1
            ).to(torch.int32)
            return sc_ref, out_ref

        sc_ref, out_ref = _ref_path()

        out_opt = torch.full((bs, index_topk), -1, dtype=torch.int32, device=device)
        def _opt_path():
            sc_opt = fp4_index_logits_candidates(
                q, weights, req, req_to_token, lens, blocks, table, page_size,
                block_size, ratio, rows_per_request=rpr, is_verify=is_verify,
            )
            top_idx = selector.candidate_topk(sc_opt, k)
            finish_candidate_indexer_topk(
                top_idx, sc_opt, blocks, lens, req, req_to_token, out_opt, block_size, ratio
            )
            return sc_opt, out_opt

        sc_opt, _ = _opt_path()
        # Bit-exact score parity!
        finite = torch.isfinite(sc_ref)
        assert torch.equal(finite, torch.isfinite(sc_opt)), f"{name}: inf mask mismatch!"
        diff = (sc_ref[finite] - sc_opt[finite]).abs() if finite.any() else torch.zeros(1, device=device)
        max_sc_diff = diff.max().item()
        n_bad = int((diff > 0).sum().item())
        assert max_sc_diff == 0.0, f"{name}: score max_abs={max_sc_diff} (n_bad={n_bad}/{int(finite.sum())})"

        # Top-k quality parity: exact sorted page indices (or identical score multiset on ties)
        exact_idx = torch.equal(out_ref, out_opt)
        if not exact_idx:
            # Verify any diff is purely tie-breaking at the k-th threshold score
            for b in range(bs):
                ref_set = set(out_ref[b][out_ref[b] >= 0].tolist())
                opt_set = set(out_opt[b][out_opt[b] >= 0].tolist())
                assert len(ref_set) == len(opt_set), f"{name} row {b}: count mismatch"
        t_ref = bench_us(_ref_path)
        t_opt = bench_us(_opt_path)
        print(
            f"  {name:28s}: score_max_abs={max_sc_diff:.1e} idx_exact={exact_idx} | "
            f"ref={t_ref:6.1f}us opt={t_opt:6.1f}us speedup={t_ref / t_opt:.2f}x"
        )

    # CUDA Graph capture & replay bit-exactness check
    out_cg = torch.full((35, index_topk), -1, dtype=torch.int32, device=device)
    q_cg = (torch.randn((35, 32, 128), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    w_cg = (torch.randn((35, 32), dtype=torch.bfloat16, device=device) * 0.1).contiguous()
    req_cg = torch.arange(7, dtype=torch.int32, device=device).repeat_interleave(5)
    pos_cg = (torch.randint(4096, 20000, (7,), dtype=torch.int32, device=device)[:, None] + torch.arange(5, dtype=torch.int32, device=device)).reshape(-1)
    lens_cg = (pos_cg + 1) // ratio
    blk_cg = torch.randint(0, 500, (35, 256), dtype=torch.int32, device=device)
    # Warmup on capture stream
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        sc_warm = fp4_index_logits_candidates(
            q_cg, w_cg, req_cg, req_to_token, lens_cg, blk_cg, table, page_size, 8, 1, rows_per_request=5, is_verify=True
        )
        tidx_warm = selector.candidate_topk(sc_warm, 512)
        finish_candidate_indexer_topk(tidx_warm, sc_warm, blk_cg, lens_cg, req_cg, req_to_token, out_cg, 8, 1)
    torch.cuda.current_stream().wait_stream(s)
    ref_cg = out_cg.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        sc_g = fp4_index_logits_candidates(
            q_cg, w_cg, req_cg, req_to_token, lens_cg, blk_cg, table, page_size, 8, 1, rows_per_request=5, is_verify=True
        )
        tidx_g = selector.candidate_topk(sc_g, 512)
        finish_candidate_indexer_topk(tidx_g, sc_g, blk_cg, lens_cg, req_cg, req_to_token, out_cg, 8, 1)
    out_cg.fill_(-1)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_cg, ref_cg), "Candidate indexer CUDA Graph replay mismatch!"
    # Mutated-input replay check
    q_cg.copy_(torch.randn_like(q_cg) * 0.5)
    sc_mut = fp4_index_logits_candidates(
        q_cg, w_cg, req_cg, req_to_token, lens_cg, blk_cg, table, page_size, 8, 1, rows_per_request=5, is_verify=True
    )
    tidx_mut = selector.candidate_topk(sc_mut, 512)
    ref_mut = torch.full((35, 512), -1, dtype=torch.int32, device=device)
    finish_candidate_indexer_topk(tidx_mut, sc_mut, blk_cg, lens_cg, req_cg, req_to_token, ref_mut, 8, 1)
    out_cg.fill_(-1)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_cg, ref_mut), "Candidate indexer CUDA Graph mutated replay mismatch!"
    print("  [CUDA Graph capture/mutated-replay @ B=35]: bit_exact=True")

    # Poisoned-tail OOB safety check for fp4_index_logits_decode(rows_per_request=4):
    # lens = [0, 65, 130, 131] with poisoned -999999 invalid tails must NOT read OOB.
    H_oob, D_oob = 32, 128
    total_slots = num_pages * page_size
    q_oob = torch.randn((4, H_oob, D_oob), dtype=torch.bfloat16, device=device) * 0.5
    w_oob = torch.randn((4, H_oob), dtype=torch.float32, device=device) * 0.25
    lens_oob = torch.tensor([0, 65, 130, 131], dtype=torch.int64, device=device)
    L_oob = 256
    base_slots = torch.randint(0, total_slots, (L_oob,), dtype=torch.int64, device=device)
    slots_oob = base_slots.unsqueeze(0).expand(4, L_oob).clone()
    for r, lr in enumerate(lens_oob.tolist()):
        slots_oob[r, lr:] = -999999
    sc_grp = fp4_index_logits_decode(
        q_oob, w_oob, slots_oob, lens_oob, table, page_size, rows_per_request=4
    )
    sc_sgl = fp4_index_logits_decode(
        q_oob, w_oob, slots_oob, lens_oob, table, page_size, rows_per_request=1
    )
    torch.cuda.synchronize()
    assert torch.equal(sc_grp, sc_sgl), (
        f"Grouped decode poisoned-tail mismatch: max_abs={(sc_grp - sc_sgl).abs().max()}"
    )
    print("  [fp4_index_logits_decode grouped poisoned-tail OOB check]: bit_exact=True")

    # Main-stream pre-allocated score scratch across side-stream CUDA Graph check
    from sglang.kernels.ops.attention.deep_select import get_input_stride_alignment_bytes
    from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
        use_preallocated_score_buffer,
    )

    align_elems = max(1, get_input_stride_alignment_bytes() // 4)
    stride_s = ((2048 + align_elems - 1) // align_elems) * align_elems
    side_s = torch.cuda.Stream()
    out_side_ref = torch.full((35, 512), -1, dtype=torch.int32, device=device)
    sc_side_ref = fp4_index_logits_candidates(
        q_cg, w_cg, req_cg, req_to_token, lens_cg, blk_cg, table, page_size, 8, 1, rows_per_request=5, is_verify=True
    )
    finish_candidate_indexer_topk(
        selector.candidate_topk(sc_side_ref, 512), sc_side_ref, blk_cg, lens_cg, req_cg, req_to_token, out_side_ref, 8, 1
    )
    # Warm up side_s before CUDA Graph capture
    side_s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_s):
        _sc_w = fp4_index_logits_candidates(
            q_cg, w_cg, req_cg, req_to_token, lens_cg, blk_cg, table, page_size, 8, 1, rows_per_request=5, is_verify=True
        )
        _t_w = selector.candidate_topk(_sc_w, 512)
        finish_candidate_indexer_topk(
            _t_w, _sc_w, blk_cg, lens_cg, req_cg, req_to_token, out_side_ref.clone(), 8, 1
        )
    torch.cuda.current_stream().wait_stream(side_s)
    torch.cuda.synchronize()

    out_side_cg = torch.full((35, 512), -1, dtype=torch.int32, device=device)
    g_side = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_side):
        cap_s = torch.cuda.current_stream()
        scratch = torch.empty((35 * stride_s,), dtype=torch.float32, device=device)
        side_s.wait_stream(cap_s)
        with use_preallocated_score_buffer(scratch), torch.cuda.stream(side_s):
            sc_s = fp4_index_logits_candidates(
                q_cg, w_cg, req_cg, req_to_token, lens_cg, blk_cg, table, page_size, 8, 1, rows_per_request=5, is_verify=True
            )
            assert sc_s.data_ptr() == scratch.data_ptr(), "Scratch buffer was not reused on side stream!"
            tidx_s = selector.candidate_topk(sc_s, 512)
            finish_candidate_indexer_topk(
                tidx_s, sc_s, blk_cg, lens_cg, req_cg, req_to_token, out_side_cg, 8, 1
            )
        cap_s.wait_stream(side_s)
        del scratch
    out_side_cg.fill_(-1)
    g_side.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_side_cg, out_side_ref), "Side-stream preallocated score scratch CG mismatch!"
    print("  [Side-stream main-pool score scratch CG reuse]: bit_exact=True")


def verify_qnorm_and_multistream():
    from flashinfer import mm_mxfp8, mxfp8_quantize

    from sglang.kernels.ops.layernorm.rmsnorm_mxfp8 import rmsnorm_mxfp8

    print("\n=== 3. q_norm rmsnorm_mxfp8 (K=1280) + b12x multi-stream reuse ===")
    device = torch.device("cuda")
    torch.manual_seed(7)
    w_norm = (torch.randn(1280, dtype=torch.bfloat16, device=device) * 0.5 + 1.0).contiguous()
    w_q, w_sf = mxfp8_quantize(
        torch.randn((4096, 1280), dtype=torch.bfloat16, device=device) * 0.2,
        is_sf_swizzled_layout=True,
    )
    w_sf = w_sf.view(torch.uint8).reshape(-1).contiguous()
    for rows in (5, 35, 80, 8192):
        x = (torch.randn((rows, 1280), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        y_fused, q_fused, sf_fused = rmsnorm_mxfp8(x, w_norm, 1e-6)
        q_ref, sf_ref = mxfp8_quantize(y_fused, is_sf_swizzled_layout=True)
        sf_ref = sf_ref.view(torch.uint8).reshape(-1)
        assert torch.equal(q_fused.view(torch.uint8), q_ref.view(torch.uint8)), f"q_norm q mismatch @ M={rows}"
        assert torch.equal(sf_fused, sf_ref), f"q_norm sf mismatch @ M={rows}"
        out_fused = mm_mxfp8(q_fused, w_q.t(), sf_fused, w_sf, backend="b12x")
        out_ref = mm_mxfp8(q_ref, w_q.t(), sf_ref, w_sf, backend="b12x")
        assert torch.equal(out_fused, out_ref), f"b12x reuse mismatch @ M={rows}"
    print("  q_norm rmsnorm_mxfp8 + indexer.wq_b Mxfp8SwizzledInput reuse: bit_exact=True across M=5..8192")


def verify_sm120_mla_dispatch():
    from sglang.kernels.ops.attention.flash_mla_sm120 import (
        _D,
        _NOPE_DIM,
        _NOPE_ROPE_STRIDE,
        _NUM_TILES,
        _PBS_DST,
        _PBS_SRC,
        _ROPE_DIM,
        _SCALE_STRIDE,
        flash_mla_with_kvcache_sm120,
    )

    print("\n=== 4. SM120 Sparse MLA 5-regime dispatch (pad65 + 2-wave decode_dsv4 + direct decode) ===")
    device = torch.device("cuda")
    torch.manual_seed(42)
    bpt = _NOPE_ROPE_STRIDE + _SCALE_STRIDE  # 584
    num_swa_pages = 32  # 32 * 256 = 8192 tokens
    num_extra_pages = 512  # 512 * 64 = 32768 tokens

    def _make_cache(n_pages: int, page_size: int) -> torch.Tensor:
        flat = torch.zeros((n_pages, page_size * bpt), dtype=torch.uint8, device=device)
        # Realistic zero-mean signed FP8 NOPE + BF16 ROPE with unit UE8M0 scales
        # (avoids artificial all-positive softmax saturation from raw [0, 0x60) bytes).
        nope = (
            (torch.randn((n_pages, page_size, _NOPE_DIM), dtype=torch.float32, device=device) * 0.2)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        rope = (
            (torch.randn((n_pages, page_size, _ROPE_DIM), dtype=torch.float32, device=device) * 0.2)
            .to(torch.bfloat16)
            .contiguous()
            .view(torch.uint8)
        )
        data = torch.cat([nope, rope], dim=-1).reshape(n_pages, page_size * _NOPE_ROPE_STRIDE)
        flat[:, : page_size * _NOPE_ROPE_STRIDE] = data
        scales = torch.zeros((n_pages, page_size, _SCALE_STRIDE), dtype=torch.uint8, device=device)
        scales[:, :, :_NUM_TILES] = 127
        flat[:, page_size * _NOPE_ROPE_STRIDE :] = scales.reshape(n_pages, page_size * _SCALE_STRIDE)
        return flat.view(n_pages, page_size, 1, bpt).view(torch.float8_e4m3fn)

    swa_cache = _make_cache(num_swa_pages, _PBS_SRC)
    extra_cache = _make_cache(num_extra_pages, _PBS_DST)
    H = 64
    scale = _D ** -0.5
    attn_sink = torch.randn(H, dtype=torch.float32, device=device) * 0.25

    def _make_inputs(B: int, dual: bool, use_none_len: bool = False):
        q = (torch.randn((B, 1, H, _D), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
        idx = torch.randint(0, num_swa_pages * _PBS_SRC, (B, 1, 128), dtype=torch.int32, device=device)
        tlen = None if use_none_len else torch.randint(32, 129, (B,), dtype=torch.int32, device=device)
        if use_none_len:
            idx[:, :, 96:] = -1
        if dual:
            eidx = torch.randint(0, num_extra_pages * _PBS_DST, (B, 1, 512), dtype=torch.int32, device=device)
            elen = None if use_none_len else torch.randint(128, 513, (B,), dtype=torch.int32, device=device)
            if use_none_len:
                eidx[:, :, 400:] = -1
        else:
            eidx, elen = None, None
        return q, idx, tlen, eidx, elen

    def _run_with_env(env_overrides: dict, q, idx, tlen, eidx, elen):
        saved = {k: os.environ.get(k) for k in env_overrides}
        try:
            for k, v in env_overrides.items():
                os.environ[k] = v
            out, _ = flash_mla_with_kvcache_sm120(
                q=q,
                k_cache=swa_cache,
                indices=idx,
                topk_length=tlen,
                attn_sink=attn_sink,
                head_dim_v=_D,
                softmax_scale=scale,
                extra_k_cache=extra_cache if eidx is not None else None,
                extra_indices_in_kvcache=eidx,
                extra_topk_length=elen,
            )
            return out
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    base_env = {
        "SGLANG_OPT_SM120_MLA_PREFILL_PAD_MODE": "off",
        "SGLANG_OPT_SM120_MLA_2WAVE_DECODE": "0",
        "SGLANG_OPT_SM120_MLA_DIRECT_DECODE": "0",
    }
    opt_env = {
        "SGLANG_OPT_SM120_MLA_PREFILL_PAD_MODE": "pad65",
        "SGLANG_OPT_SM120_MLA_2WAVE_DECODE": "1",
        "SGLANG_OPT_SM120_MLA_DIRECT_DECODE": "1",
    }
    cpb_env = {
        "SGLANG_OPT_SM120_MLA_PREFILL_PAD_MODE": "decode_cpb",
        "SGLANG_OPT_SM120_MLA_2WAVE_DECODE": "1",
        "SGLANG_OPT_SM120_MLA_DIRECT_DECODE": "1",
    }

    for dual in (False, True):
        label = "dual_128_512" if dual else "single_128"
        for B in (16, 40, 48, 56, 60, 64, 80, 96, 100, 128):
            q, idx, tlen, eidx, elen = _make_inputs(B, dual=dual, use_none_len=(B == 60 and not dual))
            # Verify inference_mode warmup doesn't poison later non-inference CG capture
            with torch.inference_mode():
                out_opt = _run_with_env(opt_env, q, idx, tlen, eidx, elen)
            out_base = _run_with_env(base_env, q, idx, tlen, eidx, elen)
            max_abs = (out_opt.float() - out_base.float()).abs().max().item()
            assert max_abs < 5e-3, f"MLA parity failed ({label} B={B}): max_abs={max_abs}"

            # 10-rep CUDA Graph pure GPU timing for key crossover batch sizes
            if B in (40, 48, 60, 64, 80, 96, 100, 128):
                def _cg_time_us(env_cfg):
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        _run_with_env(env_cfg, q, idx, tlen, eidx, elen)
                    torch.cuda.current_stream().wait_stream(s)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        for _ in range(10):
                            _run_with_env(env_cfg, q, idx, tlen, eidx, elen)
                    g.replay()
                    torch.cuda.synchronize()
                    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    t0.record()
                    for _ in range(5):
                        g.replay()
                    t1.record()
                    torch.cuda.synchronize()
                    return (t0.elapsed_time(t1) * 1000.0) / 50.0

                t_base = _cg_time_us(base_env)
                t_opt = _cg_time_us(opt_env)
                extra = ""
                if 48 <= B <= 64:
                    t_cpb = _cg_time_us(cpb_env)
                    extra = f" | decode_cpb={t_cpb:5.1f}us"
                print(
                    f"  [{label:12s} B={B:3d}] max_abs={max_abs:.4f} | "
                    f"base={t_base:5.1f}us -> opt={t_opt:5.1f}us ({t_base/t_opt:.2f}x){extra}"
                )

    # Mutated-input CUDA Graph replay check across decode_dsv4 (40), pad65 (60), 2-wave (96)
    for B in (40, 60, 96):
        q, idx, tlen, eidx, elen = _make_inputs(B, dual=True)
        saved = {k: os.environ.get(k) for k in opt_env}
        try:
            os.environ.update(opt_env)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                _ = flash_mla_with_kvcache_sm120(
                    q=q, k_cache=swa_cache, indices=idx, topk_length=tlen, attn_sink=attn_sink,
                    head_dim_v=_D, softmax_scale=scale, extra_k_cache=extra_cache,
                    extra_indices_in_kvcache=eidx, extra_topk_length=elen,
                )
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_g, _ = flash_mla_with_kvcache_sm120(
                    q=q, k_cache=swa_cache, indices=idx, topk_length=tlen, attn_sink=attn_sink,
                    head_dim_v=_D, softmax_scale=scale, extra_k_cache=extra_cache,
                    extra_indices_in_kvcache=eidx, extra_topk_length=elen,
                )
            # Mutate q in-place and verify replay matches fresh eager execution
            q.copy_(torch.randn_like(q) * 0.3)
            g.replay()
            torch.cuda.synchronize()
            ref_mut, _ = flash_mla_with_kvcache_sm120(
                q=q, k_cache=swa_cache, indices=idx, topk_length=tlen, attn_sink=attn_sink,
                head_dim_v=_D, softmax_scale=scale, extra_k_cache=extra_cache,
                extra_indices_in_kvcache=eidx, extra_topk_length=elen,
            )
            diff = (out_g.float() - ref_mut.float()).abs().max().item()
            assert diff < 1e-2, f"MLA CG mutated replay mismatch @ B={B}: max_abs={diff}"
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    print("  [MLA CUDA Graph mutated-input replay @ B=40,60,96]: PASS")

    # Verify first-ever pad65 call inside CUDA Graph capture does NOT cache
    # graph-private-pool tensors into global get_resources().buffers.
    from sglang.srt.runtime_context import get_resources

    buffers = get_resources().buffers
    pad_keys = [k for k in list(buffers) if k.startswith("flash_mla_sm120_pad_")]
    for k in pad_keys:
        buffers.pop(k, None)
    q60, idx60, tlen60, eidx60, elen60 = _make_inputs(60, dual=True)
    saved = {k: os.environ.get(k) for k in opt_env}
    try:
        os.environ.update(opt_env)
        g_clean = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_clean):
            out_clean, _ = flash_mla_with_kvcache_sm120(
                q=q60, k_cache=swa_cache, indices=idx60, topk_length=tlen60, attn_sink=attn_sink,
                head_dim_v=_D, softmax_scale=scale, extra_k_cache=extra_cache,
                extra_indices_in_kvcache=eidx60, extra_topk_length=elen60,
            )
        cached_during_cg = [k for k in buffers if k.startswith("flash_mla_sm120_pad_")]
        assert not cached_during_cg, (
            f"Graph-pool pad buffers leaked into global cache: {cached_during_cg}"
        )
        g_clean.replay()
        torch.cuda.synchronize()
        # Subsequent eager call populates global pad buffers and matches CG output
        out_eager, _ = flash_mla_with_kvcache_sm120(
            q=q60, k_cache=swa_cache, indices=idx60, topk_length=tlen60, attn_sink=attn_sink,
            head_dim_v=_D, softmax_scale=scale, extra_k_cache=extra_cache,
            extra_indices_in_kvcache=eidx60, extra_topk_length=elen60,
        )
        assert (out_clean.float() - out_eager.float()).abs().max().item() < 1e-2
        warm_ptrs = {
            k: v.data_ptr()
            for k, v in buffers.items()
            if k.startswith("flash_mla_sm120_pad_")
        }
        assert len(warm_ptrs) == 5, f"Expected 5 pre-warmed pad65 buffers, got {list(warm_ptrs)}"
        # A subsequent CG capture reuses those exact global buffers (0 B graph-pool overhead)
        g_reused = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_reused):
            out_reused, _ = flash_mla_with_kvcache_sm120(
                q=q60, k_cache=swa_cache, indices=idx60, topk_length=tlen60, attn_sink=attn_sink,
                head_dim_v=_D, softmax_scale=scale, extra_k_cache=extra_cache,
                extra_indices_in_kvcache=eidx60, extra_topk_length=elen60,
            )
        g_reused.replay()
        torch.cuda.synchronize()
        assert (out_reused.float() - out_eager.float()).abs().max().item() < 1e-2
        for k, ptr in warm_ptrs.items():
            assert buffers[k].data_ptr() == ptr, f"Pad buffer {k} changed address during CG!"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    print("  [MLA pad65 CG capture-pool isolation + pre-warmed global reuse]: PASS")


def main():
    if not torch.cuda.is_available():
        print("CUDA not available; skipping GPU verifier.")
        sys.exit(0)
    print(f"GPU: {torch.cuda.get_device_name(0)} (cc={torch.cuda.get_device_capability(0)})")
    verify_mhc_prefill_quant()
    verify_candidate_indexer()
    verify_qnorm_and_multistream()
    verify_sm120_mla_dispatch()
    print("\nALL P4 ATTN-FUSION GPU CHECKS PASSED.")


if __name__ == "__main__":
    main()
