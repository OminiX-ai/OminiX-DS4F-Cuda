"""Standalone 1-GPU bit-exact parity, VRAM, and cold-L2 microbenchmark verifier for
Phase 5 Wave-5 Attention & KV ports (`opt/p5-attn-kv`):
  1. Upstream #55624: V4.1 FP8 KV `amax` floor fix (114 -> 105) + CakeMix low-amax parity
  2. Upstream #53503: Inline PTX packed FP4 indexer decode + hoisted `tl.trans` across
     all 3 grouped kernels + balanced paged + unaligned fallback + CG replay + cold-L2 bench
  3. Upstream #56180: In-place head score reduction (`overwrite_scores=True`) bit-exact & VRAM
  4. ADR-0001: Prefill CG `[:num_tokens]` slice guards in `low_ratio_compress` & `fp4_indexer_rope`

Run on an SM120 GPU host:
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python /opt/sglang/bin/python3 \
      test/registered/unit/layers/attention/verify_p5_attn_kv_gpu.py
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F


def _cold_l2_bench_us(fn, l2_flush: torch.Tensor, iters: int = 30, warmup: int = 8) -> float:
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


def verify_55624_v41_amax_floor():
    from sglang.kernels.ops.attention.dsv4 import (
        fused_k_norm_rope_flashmla,
        fused_store_cache,
    )
    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
        dequantize_k_cache_paged_v41,
    )
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.kernels.ops.attention.flash_mla_sm120 import (
        flash_mla_with_kvcache_sm120,
    )
    from sglang.test.kernels.deepseek_v4.dsv41_kv_quant_reference import (
        quantize_k_cache_v41,
    )

    print("\n=== 1. Upstream #55624: V4.1 FP8 KV amax floor (114 -> 105) ===")
    device = torch.device("cuda")
    torch.manual_seed(55624)
    ps = 256
    D = 512

    # Construct 256 tokens spanning low-amax tiles (< 0.0448 where old floor 114
    # over-scaled up to 512x!), zero tiles, boundary tiles, and normal tiles.
    amplitudes = torch.tensor(
        [0.0, 1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 0.01, 0.04, 0.0448, 0.1, 1.0, 10.0],
        dtype=torch.float32,
        device=device,
    )
    raw = torch.randn((ps, D), dtype=torch.float32, device=device)
    # Give each 32-element scale tile a controlled amplitude
    tile_amps = amplitudes[torch.arange(ps * 16, device=device) % amplitudes.numel()]
    raw = (raw.view(ps, 16, 32) * tile_amps.view(ps, 16, 1)).view(ps, D).to(torch.bfloat16)

    buf = torch.zeros((1, KVLayout.V41.page_bytes(ps)), dtype=torch.uint8, device=device)
    loc = torch.arange(ps, dtype=torch.int32, device=device)
    fused_store_cache(
        input=raw, cache=buf, indices=loc, page_size=ps, type="flashmla", layout=KVLayout.V41
    )
    ref_buf = quantize_k_cache_v41(raw.unsqueeze(0))
    assert torch.equal(buf, ref_buf), (
        f"fused_store_cache V41 bytes diverged from #55624 ref: "
        f"diff_bytes={(buf != ref_buf).sum().item()}"
    )

    # Confirm UE8M0 scale exponents reach 105 (NOT stuck at 114!)
    scales_u8 = buf[0, ps * 512 : ps * 528].view(ps, 16)
    min_exp = int(scales_u8.min().item())
    assert min_exp == 105, f"Expected min UE8M0 exponent 105, got {min_exp}"

    # Verify low-amax tile (amax ~ 1e-3) dequant precision is vastly tighter than old 114 floor
    deq = dequantize_k_cache_paged_v41(buf, loc, ps, layout=KVLayout.V41).squeeze(1)
    low_mask = tile_amps.view(ps, 16) == 1e-3
    low_err = (deq.view(ps, 16, 32).float()[low_mask] - raw.view(ps, 16, 32).float()[low_mask]).abs().max().item()
    assert low_err < 2e-4, f"Low-amax (1e-3) tile error too high: {low_err}"

    # Also verify fused_k_norm_rope_flashmla (with tiny weight producing amax < 0.01)
    tiny_w = torch.full((D,), 1e-3, dtype=torch.bfloat16, device=device)
    angles = torch.randn((ps, 32), dtype=torch.float32, device=device)
    freqs_c = torch.complex(torch.cos(angles), torch.sin(angles))
    buf_nr = torch.zeros_like(buf)
    fused_k_norm_rope_flashmla(
        kv=torch.randn((ps, D), dtype=torch.bfloat16, device=device),
        kv_weight=tiny_w,
        eps=1e-6,
        freqs_cis=freqs_c,
        positions=loc.to(torch.int64),
        out_loc=loc,
        kvcache=buf_nr,
        page_size=ps,
        layout=KVLayout.V41,
    )
    nr_min_exp = int(buf_nr[0, ps * 512 : ps * 528].min().item())
    assert nr_min_exp < 114, f"fused_k_norm_rope_flashmla still floored at {nr_min_exp} >= 114!"

    # End-to-end CakeMix attention over low-amax V41 cache (amax ~ 5e-3)
    low_kv = (torch.randn((ps, D), dtype=torch.bfloat16, device=device) * 2e-3).contiguous()
    low_buf = torch.zeros_like(buf)
    fused_store_cache(
        input=low_kv, cache=low_buf, indices=loc, page_size=ps, type="flashmla", layout=KVLayout.V41
    )
    low_4d = low_buf[:, : ps * 528].view(1, ps, 1, 528)
    q = (torch.randn((16, 1, 64, D), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    idx = torch.randint(0, ps, (16, 1, 128), dtype=torch.int32, device=device)
    tlen = torch.full((16,), 128, dtype=torch.int32, device=device)
    sink = torch.zeros((64,), dtype=torch.float32, device=device)
    out, _ = flash_mla_with_kvcache_sm120(
        q=q, k_cache=low_4d, indices=idx, topk_length=tlen, attn_sink=sink,
        head_dim_v=D, softmax_scale=D ** (-0.5),
    )
    deq_low = dequantize_k_cache_paged_v41(low_buf, idx.reshape(-1), ps, layout=KVLayout.V41).view(16, 128, D).float()
    sc = torch.einsum("bhd,btd->bht", q.squeeze(1).float(), deq_low) * (D ** (-0.5))
    lse = torch.logsumexp(sc, dim=-1)
    lse_s = torch.logsumexp(torch.stack([lse, sink.unsqueeze(0).expand_as(lse)], dim=0), dim=0)
    ref_out = torch.einsum("bht,btd->bhd", torch.exp(sc - lse_s.unsqueeze(-1)), deq_low).to(torch.bfloat16)
    cos = F.cosine_similarity(out.squeeze(1).float().reshape(-1), ref_out.float().reshape(-1), dim=0).item()
    assert cos > 0.9999, f"CakeMix low-amax attention parity mismatch: cos={cos}"
    print(
        f"  [V41 FP8 amax floor=105]: bytes_bit_exact=True, min_exp={min_exp}, "
        f"norm_rope_min_exp={nr_min_exp}, amax_1e-3_err={low_err:.2e}, CakeMix_cos={cos:.6f} PASS"
    )


def verify_53503_ptx_fp4_indexer(l2_flush: torch.Tensor):
    from sglang.kernels.ops.attention.dsv4 import fp4_indexer as fp4_mod
    from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
        fp4_index_logits_candidates,
        fp4_index_logits_decode,
        fp4_index_logits_paged,
    )

    print("\n=== 2. Upstream #53503: Inline PTX Packed FP4 Indexer + Hoisted tl.trans ===")
    device = torch.device("cuda")
    torch.manual_seed(53503)
    H, D = 32, 128
    page_size = 64
    num_pages = 1024  # 65,536 compressed slots
    total_slots = num_pages * page_size

    # Build table covering ALL 16 E2M1 codes (incl. -0.0 = 0x8) and wide UE8M0 range [114..140]
    table = torch.empty((num_pages, page_size * 68), dtype=torch.uint8, device=device)
    table[:, : page_size * 64] = torch.randint(
        0, 256, (num_pages, page_size * 64), dtype=torch.uint8, device=device
    )
    # Valid UE8M0 exponents [1..254] (concentrated in realistic [114..140] plus extreme [10, 200])
    sc_region = torch.randint(
        114, 141, (num_pages, page_size * 4), dtype=torch.uint8, device=device
    )
    sc_region[0, :64] = 10
    sc_region[0, 64:128] = 200
    # Force exact all-16-nibble pattern on page 0 slot 0..15 (incl. 0x88 = -0.0/-0.0)
    nib_grid = torch.arange(256, dtype=torch.uint8, device=device).view(4, 64)
    table[0, :256] = nib_grid.reshape(-1)
    table[:, page_size * 64 :] = sc_region

    max_len = 32768
    num_reqs = 32
    req_to_token = torch.randint(0, total_slots, (num_reqs, max_len), dtype=torch.int32, device=device)

    def _run_with_ptx(flag: str, fn):
        saved = os.environ.get("SGLANG_OPT_SM120_FP4_INDEXER_PTX")
        try:
            os.environ["SGLANG_OPT_SM120_FP4_INDEXER_PTX"] = flag
            out = fn()
            torch.cuda.synchronize()
            return out
        finally:
            if saved is None:
                os.environ.pop("SGLANG_OPT_SM120_FP4_INDEXER_PTX", None)
            else:
                os.environ["SGLANG_OPT_SM120_FP4_INDEXER_PTX"] = saved

    # 2a. Bit-exact parity across ALL 4 kernel entry paths (PTX=1 vs PTX=0 scalar)
    B_grp = 40  # 8 reqs x 5 verify rows
    q = (torch.randn((B_grp, H, D), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    w = (torch.randn((B_grp, H), dtype=torch.float32, device=device) * 0.25).contiguous()
    req_grp = torch.arange(B_grp // 5, dtype=torch.int32, device=device).repeat_interleave(5)
    base_lens = torch.tensor([1, 63, 64, 129, 1024, 8192, 16384, 32768], dtype=torch.int32, device=device)
    lens_grp = (base_lens.repeat_interleave(5) + torch.arange(5, device=device).repeat(8)).clamp_max(max_len).to(torch.int32)
    mask_grp = torch.rand((B_grp, max_len), device=device) > 0.3

    # (i) _fp4_index_logits_paged_grouped_kernel (rows_per_request=5, with & without mask)
    for use_mask in (False, True):
        cm = mask_grp if use_mask else None
        out_s = _run_with_ptx("0", lambda: fp4_index_logits_paged(q, w, req_grp, req_to_token, lens_grp, table, page_size, max_len, 1, cm, rows_per_request=5))
        out_p = _run_with_ptx("1", lambda: fp4_index_logits_paged(q, w, req_grp, req_to_token, lens_grp, table, page_size, max_len, 1, cm, rows_per_request=5))
        # Compare valid prefix [:lens_grp[r]] (paged kernel leaves tail uninitialized by contract)
        for r in range(B_grp):
            lr = int(lens_grp[r].item())
            assert torch.equal(out_s[r, :lr], out_p[r, :lr]), (
                f"paged_grouped (mask={use_mask}) mismatch row {r}: "
                f"max_abs={(out_s[r,:lr] - out_p[r,:lr]).abs().max().item()}"
            )
    print("  [fp4_index_logits_paged_grouped (GROUP=5, mask=False/True)]: bit_exact=True PASS")

    # (ii) _fp4_index_logits_paged_balanced_kernel (rows_per_request=1)
    out_bal_s = _run_with_ptx("0", lambda: fp4_index_logits_paged(q[:8], w[:8], req_grp[::5], req_to_token, base_lens, table, page_size, max_len, 1, rows_per_request=1))
    out_bal_p = _run_with_ptx("1", lambda: fp4_index_logits_paged(q[:8], w[:8], req_grp[::5], req_to_token, base_lens, table, page_size, max_len, 1, rows_per_request=1))
    for r in range(8):
        lr = int(base_lens[r].item())
        assert torch.equal(out_bal_s[r, :lr], out_bal_p[r, :lr]), f"paged_balanced mismatch row {r}"
    print("  [fp4_index_logits_paged_balanced (GROUP=1)]: bit_exact=True PASS")

    # (iii) _fp4_index_logits_candidates_grouped_kernel (Phase-4 candidate consumer verify!)
    blocks = torch.randint(0, max_len // 8, (B_grp // 5, 256), dtype=torch.int32, device=device).repeat_interleave(5, dim=0)
    # Introduce some diverged blocks & -1 invalid blocks to exercise both reuse and non-reuse branches
    blocks[1::5, 10:20] = torch.randint(0, max_len // 8, (B_grp // 5, 10), dtype=torch.int32, device=device)
    blocks[2::5, 240:] = -1
    out_cand_s = _run_with_ptx("0", lambda: fp4_index_logits_candidates(q, w, req_grp, req_to_token, lens_grp, blocks, table, page_size, 8, 1, rows_per_request=5, is_verify=True))
    out_cand_p = _run_with_ptx("1", lambda: fp4_index_logits_candidates(q, w, req_grp, req_to_token, lens_grp, blocks, table, page_size, 8, 1, rows_per_request=5, is_verify=True))
    assert torch.equal(out_cand_s, out_cand_p), (
        f"candidates_grouped mismatch: max_abs={(out_cand_s - out_cand_p).abs().max().item()}"
    )
    print("  [fp4_index_logits_candidates_grouped (GROUP=5, reuse+diverge)]: bit_exact=True PASS")

    # (iv) _fp4_index_logits_decode_grouped_kernel (rows_per_request=5 + poisoned invalid tails)
    L_dec = 4096
    slots_dec = torch.randint(0, total_slots, (B_grp // 5, L_dec), dtype=torch.int64, device=device).repeat_interleave(5, dim=0)
    lens_dec = torch.tensor([0, 65, 130, 512, 4096], dtype=torch.int64, device=device).repeat(B_grp // 5)
    for r in range(B_grp):
        lr = int(lens_dec[r].item())
        if lr < L_dec:
            slots_dec[r, lr:] = -999999
    out_dec_s = _run_with_ptx("0", lambda: fp4_index_logits_decode(q, w, slots_dec, lens_dec, table, page_size, rows_per_request=5))
    out_dec_p = _run_with_ptx("1", lambda: fp4_index_logits_decode(q, w, slots_dec, lens_dec, table, page_size, rows_per_request=5))
    assert torch.equal(out_dec_s, out_dec_p), "decode_grouped mismatch!"
    print("  [fp4_index_logits_decode_grouped (GROUP=5, poisoned tails)]: bit_exact=True PASS")

    # (v) Unaligned table fallback guard (data_ptr % 4 != 0 must cleanly fall back to scalar)
    padded_tbl = torch.zeros((num_pages, page_size * 68 + 4), dtype=torch.uint8, device=device)
    padded_tbl[:, 1 : 1 + page_size * 68] = table
    unaligned_tbl = padded_tbl[:, 1 : 1 + page_size * 68]
    assert not fp4_mod._can_use_ptx_fp4_decode(unaligned_tbl), "Unaligned table must disable PTX decode!"
    out_unaligned = _run_with_ptx("1", lambda: fp4_index_logits_candidates(q, w, req_grp, req_to_token, lens_grp, blocks, unaligned_tbl, page_size, 8, 1, rows_per_request=5, is_verify=True))
    assert torch.equal(out_unaligned, out_cand_p), "Unaligned fallback mismatch!"
    print("  [Unaligned table PTX guard fallback]: bit_exact=True PASS")

    # (vi) CUDA Graph capture + mutated-input replay (paged_grouped & candidates_grouped)
    os.environ["SGLANG_OPT_SM120_FP4_INDEXER_PTX"] = "1"
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = fp4_index_logits_paged(q, w, req_grp, req_to_token, lens_grp, table, page_size, max_len, 1, rows_per_request=5)
        _ = fp4_index_logits_candidates(q, w, req_grp, req_to_token, lens_grp, blocks, table, page_size, 8, 1, rows_per_request=5, is_verify=True)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cg_paged = fp4_index_logits_paged(q, w, req_grp, req_to_token, lens_grp, table, page_size, max_len, 1, rows_per_request=5)
        cg_cand = fp4_index_logits_candidates(q, w, req_grp, req_to_token, lens_grp, blocks, table, page_size, 8, 1, rows_per_request=5, is_verify=True)
    q.copy_(torch.randn_like(q) * 0.25)
    g.replay()
    torch.cuda.synchronize()
    ref_pg = fp4_index_logits_paged(q, w, req_grp, req_to_token, lens_grp, table, page_size, max_len, 1, rows_per_request=5)
    ref_cd = fp4_index_logits_candidates(q, w, req_grp, req_to_token, lens_grp, blocks, table, page_size, 8, 1, rows_per_request=5, is_verify=True)
    for r in range(B_grp):
        lr = int(lens_grp[r].item())
        assert torch.equal(cg_paged[r, :lr], ref_pg[r, :lr]), f"CG paged_grouped replay mismatch row {r}"
    assert torch.equal(cg_cand, ref_cd), "CG candidates_grouped replay mismatch!"
    print("  [CUDA Graph mutated-input replay (paged_grouped & candidates_grouped)]: bit_exact=True PASS")

    # 2b. Cold-L2 latency benchmark: PTX=0 (scalar) vs PTX=1 (inline PTX + hoisted tl.trans)
    print("\n  --- Cold-L2 Latency: Scalar (PTX=0) vs Inline PTX + Hoisted tl.trans (PTX=1) ---")
    for B_b, L_b in ((5, 32768), (40, 32768), (60, 32768), (80, 16384), (40, 49152)):
        qb = (torch.randn((B_b, H, D), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
        wb = (torch.randn((B_b, H), dtype=torch.float32, device=device) * 0.25).contiguous()
        reqb = (torch.arange(B_b // 5, dtype=torch.int32, device=device) % num_reqs).repeat_interleave(5)
        req_tbl_b = torch.randint(0, total_slots, (num_reqs, L_b), dtype=torch.int32, device=device)
        lensb = torch.full((B_b,), L_b, dtype=torch.int32, device=device)
        os.environ["SGLANG_OPT_SM120_FP4_INDEXER_PTX"] = "0"
        t_s = _cold_l2_bench_us(
            lambda: fp4_index_logits_paged(qb, wb, reqb, req_tbl_b, lensb, table, page_size, L_b, 1, rows_per_request=5),
            l2_flush,
        )
        os.environ["SGLANG_OPT_SM120_FP4_INDEXER_PTX"] = "1"
        t_p = _cold_l2_bench_us(
            lambda: fp4_index_logits_paged(qb, wb, reqb, req_tbl_b, lensb, table, page_size, L_b, 1, rows_per_request=5),
            l2_flush,
        )
        print(
            f"  [paged_grouped B={B_b:3d} L={L_b:5d} G=5] scalar={t_s:7.1f}us -> "
            f"ptx+hoist={t_p:7.1f}us ({t_s / t_p:4.2f}x, {t_p - t_s:+7.1f}us)"
        )

    for B_b in (5, 40, 60, 120):
        qb = (torch.randn((B_b, H, D), dtype=torch.bfloat16, device=device) * 0.25).contiguous()
        wb = (torch.randn((B_b, H), dtype=torch.float32, device=device) * 0.25).contiguous()
        reqb = (torch.arange(B_b // 5, dtype=torch.int32, device=device) % num_reqs).repeat_interleave(5)
        lensb = torch.full((B_b,), max_len, dtype=torch.int32, device=device)
        blkb = torch.randint(0, max_len // 8, (B_b // 5, 256), dtype=torch.int32, device=device).repeat_interleave(5, dim=0)
        os.environ["SGLANG_OPT_SM120_FP4_INDEXER_PTX"] = "0"
        t_s = _cold_l2_bench_us(
            lambda: fp4_index_logits_candidates(qb, wb, reqb, req_to_token, lensb, blkb, table, page_size, 8, 1, rows_per_request=5, is_verify=True),
            l2_flush,
        )
        os.environ["SGLANG_OPT_SM120_FP4_INDEXER_PTX"] = "1"
        t_p = _cold_l2_bench_us(
            lambda: fp4_index_logits_candidates(qb, wb, reqb, req_to_token, lensb, blkb, table, page_size, 8, 1, rows_per_request=5, is_verify=True),
            l2_flush,
        )
        print(
            f"  [cands_grouped B={B_b:3d} W= 2048 G=5] scalar={t_s:7.1f}us -> "
            f"ptx+hoist={t_p:7.1f}us ({t_s / t_p:4.2f}x, {t_p - t_s:+7.1f}us)"
        )
    os.environ.pop("SGLANG_OPT_SM120_FP4_INDEXER_PTX", None)


def verify_56180_inplace_score_reduce():
    from sglang.kernels.ops.attention.dsv4.candidate_scores import candidate_scores
    from sglang.kernels.ops.attention.dsv4.index_score_reduce import reduce_head_scores

    print("\n=== 3. Upstream #56180: In-Place Head Score Reduction (overwrite_scores=True) ===")
    device = torch.device("cuda")
    torch.manual_seed(56180)

    # 3a. PyTorch fallback path (H=64 -> exercises overwrite_scores=True directly!)
    rows, heads, width = 1024, 64, 4096  # 512 MiB BF16 score tensor
    scores_base = torch.randn((rows, heads, width), dtype=torch.bfloat16, device=device)
    weights = torch.randn((rows, heads), dtype=torch.bfloat16, device=device)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    out_oof = reduce_head_scores(scores_base, weights, overwrite_scores=False)
    torch.cuda.synchronize()
    peak_oof_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024**2)

    scores_inp = scores_base.clone()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    inp_base = torch.cuda.memory_allocated()
    out_inp = reduce_head_scores(scores_inp, weights, overwrite_scores=True)
    torch.cuda.synchronize()
    peak_inp_mb = (torch.cuda.max_memory_allocated() - inp_base) / (1024**2)

    assert torch.equal(out_oof, out_inp), "overwrite_scores=True output mismatch!"
    saved_mb = peak_oof_mb - peak_inp_mb
    assert saved_mb > 400.0, f"Expected >400 MiB transient VRAM saved, got {saved_mb:.1f} MiB"
    print(
        f"  [reduce_head_scores H=64 (512MiB input)]: bit_exact=True, "
        f"transient_peak {peak_oof_mb:.1f} -> {peak_inp_mb:.1f} MiB (saved {saved_mb:.1f} MiB) PASS"
    )

    # 3b. candidate_scores with H=32 (uses Triton _reduce_32_heads via reduce_head_scores!)
    q = torch.randn((32, 32, 128), dtype=torch.bfloat16, device=device) * 0.25
    k = torch.randn((2048, 128), dtype=torch.bfloat16, device=device) * 0.25
    w32 = torch.randn((32, 32), dtype=torch.bfloat16, device=device) * 0.25
    blks = torch.randint(0, 256, (32, 64), dtype=torch.int32, device=device)
    lens = torch.full((32,), 2048, dtype=torch.int64, device=device)
    out_cs = candidate_scores(q, k, w32, blks, lens, 8)
    # Reference using explicit gather + torch reduce
    pos = (blks.long()[:, :, None] * 8 + torch.arange(8, device=device)).flatten(1)
    gathered_k = k[pos.clamp(0, 2047)]  # [32, 512, 128]
    ph = torch.einsum("bhd,btd->bht", q, gathered_k)
    ref_cs = (ph.relu() * w32.unsqueeze(-1)).sum(dim=1).float()
    max_diff = (out_cs - ref_cs).abs().max().item()
    assert max_diff < 1e-2, f"candidate_scores mismatch: max_abs={max_diff}"
    print(f"  [candidate_scores H=32 via reduce_head_scores(overwrite=True)]: max_abs={max_diff:.5f} PASS")


def verify_adr0001_slice_guards():
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import (
        index_k_norm_rope_pack_store,
        index_q_rope_pack_weights,
    )
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.kernels.ops.attention.dsv4.low_ratio_compress import (
        c1_decode_norm_rope_store,
        c2_decode_norm_rope_store,
        c2_prefill_norm_rope_store,
    )

    print("\n=== 4. ADR-0001: Prefill CG [:num_tokens] Slice Guards ===")
    device = torch.device("cuda")
    torch.manual_seed(42)
    N, N_pad = 16, 32
    D = 512
    angles = torch.randn((256, 32), dtype=torch.float32, device=device)
    freqs_ri = torch.view_as_real(torch.complex(torch.cos(angles), torch.sin(angles))).flatten(-2).contiguous()
    norm_w = torch.ones((D,), dtype=torch.bfloat16, device=device)

    pos_pad = torch.arange(1, N_pad + 1, dtype=torch.int64, device=device)
    loc_pad = torch.arange(2, N_pad + 2, dtype=torch.int64, device=device)
    req_pad = torch.zeros((N_pad,), dtype=torch.int64, device=device)

    # c1_decode_norm_rope_store
    x_c1 = torch.randn((N, D), dtype=torch.bfloat16, device=device)
    c1_a = torch.zeros((2, KVLayout.V41_FP4.page_bytes(256)), dtype=torch.uint8, device=device)
    c1_b = torch.zeros_like(c1_a)
    o1_a = c1_decode_norm_rope_store(x_c1, norm_w, pos_pad[:N], loc_pad[:N], 1e-6, freqs_ri, c1_a, page_size=256, layout=KVLayout.V41_FP4)
    o1_b = c1_decode_norm_rope_store(x_c1, norm_w, pos_pad, loc_pad, 1e-6, freqs_ri, c1_b, page_size=256, layout=KVLayout.V41_FP4)
    assert torch.equal(o1_a, o1_b) and torch.equal(c1_a, c1_b)

    # c2_decode & c2_prefill_norm_rope_store
    x_c2 = torch.randn((N, 2 * D), dtype=torch.float32, device=device)
    st_a = torch.zeros((4 * 16, 2 * D), dtype=torch.float32, device=device)
    st_b = torch.zeros_like(st_a)
    c2_a = torch.zeros((2, KVLayout.V41_FP4.page_bytes(128)), dtype=torch.uint8, device=device)
    c2_b = torch.zeros_like(c2_a)
    c2_prefill_norm_rope_store(
        x_c2, st_a, norm_w, pos_pad[:N] - 1, req_pad[:N], loc_pad[:N], 1e-6, freqs_ri, c2_a,
        torch.tensor([0], dtype=torch.int32, device=device), torch.tensor([N], dtype=torch.int32, device=device),
        page_size=128, ring_size=16, layout=KVLayout.V41_FP4,
    )
    c2_prefill_norm_rope_store(
        x_c2, st_b, norm_w, pos_pad - 1, req_pad, loc_pad, 1e-6, freqs_ri, c2_b,
        torch.tensor([0], dtype=torch.int32, device=device), torch.tensor([N], dtype=torch.int32, device=device),
        page_size=128, ring_size=16, layout=KVLayout.V41_FP4,
    )
    assert torch.equal(c2_a, c2_b) and torch.equal(st_a, st_b)

    st_da = torch.zeros_like(st_a)
    st_db = torch.zeros_like(st_a)
    c2_da = torch.zeros_like(c2_a)
    c2_db = torch.zeros_like(c2_a)
    c2_decode_norm_rope_store(
        x_c2[:2], st_da, norm_w, torch.tensor([0, 1], dtype=torch.int64, device=device),
        req_pad[:2], loc_pad[:2], 1e-6, freqs_ri, c2_da, page_size=128, ring_size=16, draft_len=2, layout=KVLayout.V41_FP4,
    )
    c2_decode_norm_rope_store(
        x_c2[:2], st_db, norm_w, torch.cat([torch.tensor([0, 1], dtype=torch.int64, device=device), pos_pad]),
        req_pad, loc_pad, 1e-6, freqs_ri, c2_db, page_size=128, ring_size=16, draft_len=2, layout=KVLayout.V41_FP4,
    )
    assert torch.equal(c2_da, c2_db)

    # index_k_norm_rope_pack_store & index_q_rope_pack_weights
    xk = torch.randn((N, 128), dtype=torch.bfloat16, device=device)
    knorm_w = torch.ones((128,), dtype=torch.bfloat16, device=device)
    ic_a = torch.zeros((2, 64 * 68), dtype=torch.uint8, device=device)
    ic_b = torch.zeros_like(ic_a)
    index_k_norm_rope_pack_store(xk, knorm_w, 1e-6, freqs_ri, pos_pad[:N], loc_pad[:N], ic_a, ratio=1)
    index_k_norm_rope_pack_store(xk, knorm_w, 1e-6, freqs_ri, pos_pad, loc_pad, ic_b, ratio=1)
    assert torch.equal(ic_a, ic_b)

    xq = torch.randn((N, 32, 128), dtype=torch.bfloat16, device=device)
    hw_pad = torch.randn((N_pad, 32), dtype=torch.bfloat16, device=device)
    q1, sf1, w1 = index_q_rope_pack_weights(xq, freqs_ri, pos_pad[:N], hw_pad[:N], 0.125)
    q2, sf2, w2 = index_q_rope_pack_weights(xq, freqs_ri, pos_pad, hw_pad, 0.125)
    assert torch.equal(q1, q2) and torch.equal(sf1, sf2) and torch.equal(w1, w2)
    print("  [ADR-0001 [:num_tokens] slice guards (c1/c2/index_k/index_q)]: bit_exact=True PASS")


def main():
    if not torch.cuda.is_available():
        print("CUDA not available; skipping GPU verifier.")
        sys.exit(0)
    print(f"GPU: {torch.cuda.get_device_name(0)} (cc={torch.cuda.get_device_capability(0)})")
    l2_flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
    verify_55624_v41_amax_floor()
    verify_53503_ptx_fp4_indexer(l2_flush)
    verify_56180_inplace_score_reduce()
    verify_adr0001_slice_guards()
    print("\nALL P5 WAVE-5 ATTN-KV GPU CHECKS PASSED.")


if __name__ == "__main__":
    main()
