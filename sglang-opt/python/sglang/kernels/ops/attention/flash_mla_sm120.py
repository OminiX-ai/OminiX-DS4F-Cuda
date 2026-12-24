"""SM120 FlashMLA sparse decode implementation.

On SM120 (Blackwell Desktop / RTX PRO 6000) the flash_mla CUDA kernel
is not available, so this module provides alternative implementations,
selected by ``SGLANG_SM120_FLASHMLA_BACKEND``:

- FlashInfer's SM120 sparse MLA decode (``flashinfer``, the default)
- A fused Triton kernel (``triton``)
- A pure-PyTorch fallback (``torch``)

The FP8 KV cache uses a page-internal layout where NOPE+ROPE data has
stride (nope_dim + rope_dim*2) per token, and scales are stored in a
separate region at the end of each page.
"""

import logging
import math
import os
from functools import lru_cache
from typing import FrozenSet, Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.utils import is_hip

logger = logging.getLogger(__name__)
_is_hip = is_hip()

_GLM_DSA_MODEL_ARCHS = (
    "GlmMoeDsaForCausalLM",
    "GlmMoeDsaForCausalLMNextN",
)

# Page layout constants for DSv4-Flash (MODEL1):
#   nope_dim = 448, rope_dim = 64, quantize_block_size = 64
#   nope_rope_stride = 448 + 64*2 = 576 bytes per token
#   scale_stride = ceil(448/64) + 1 = 8 bytes per token (7 scales + 1 pad)
#   bytes_per_token = 448 + 128 + 8 = 584
#   page_bytes = ceil_div(page_size * 584, 576) * 576

_NOPE_DIM = 448
_ROPE_DIM = 64
_NOPE_ROPE_STRIDE = _NOPE_DIM + _ROPE_DIM * 2  # 576
_TILE_SIZE = 64
_NUM_TILES = _NOPE_DIM // _TILE_SIZE  # 7
_SCALE_STRIDE = _NUM_TILES + 1  # 8 (7 scales + 1 pad)
_D = _NOPE_DIM + _ROPE_DIM  # 512

# Footer KV layout bytes/token identifiers (mirrors dsv4/kv_layout.py):
#   V4       = 584 B/tok (448 FP8 + 64 BF16 RoPE + 8 scale/pad)
#   V41      = 528 B/tok (512 FP8 + 16 UE8M0 g32 scales)
#   V41_FP4  = 288 B/tok (256 packed E2M1 + 32 E4M3 g16 scales)
_V4_BPT = 584
_V41_FP8_BPT = 528
_V41_FP4_BPT = 288
_CAKE_SUPPORTED_HEADS: FrozenSet[int] = frozenset(
    {8, 16, 32, 48, 64, 80, 96, 112, 128}
)
_CAKE_MAX_CHUNKS_PER_BLOCK = 16
SM120_CAKE_SPLIT_MAX_TOKENS = 64


def _gather_and_dequant(k_cache, indices, page_size):
    """Gather KV entries from the paged buffer using correct page-internal addressing.

    Args:
        k_cache: (num_pages, page_size, 1, bytes_per_token) float8_e4m3fn
                 Non-contiguous view of the raw page buffer.
        indices: (...) int32/int64, token-level indices. -1 = invalid.
        page_size: tokens per page (256)

    Returns:
        kv: (..., _D) bfloat16, dequantized KV vectors
    """
    idx_shape = indices.shape
    flat_idx = indices.reshape(-1)  # (N,)
    N = flat_idx.shape[0]
    device = k_cache.device

    # Page-level addressing
    page_bytes = k_cache.stride(0)  # actual byte stride between pages
    pages = flat_idx // page_size
    offsets = flat_idx % page_size

    # Clamp invalid indices
    safe_pages = pages.clamp(min=0)
    safe_offsets = offsets.clamp(min=0)

    # Access raw buffer as uint8 — use as_strided to get full page view
    num_pages = k_cache.shape[0]
    raw_pages = k_cache.as_strided(
        (num_pages, page_bytes),
        (page_bytes, 1),
    ).view(torch.uint8)  # (num_pages, page_bytes) uint8
    # Note: float8_e4m3fn and uint8 are both 1 byte, view is safe

    bpt = k_cache.shape[-1]
    if bpt in (_V41_FP8_BPT, _V41_FP4_BPT):
        from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
            dequantize_k_cache_paged_v41,
        )
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

        layout = KVLayout.V41 if bpt == _V41_FP8_BPT else KVLayout.V41_FP4
        deq = dequantize_k_cache_paged_v41(
            raw_pages,
            flat_idx.clamp(min=0).to(torch.int32),
            page_size,
            layout=layout,
        )
        return deq.squeeze(1).reshape(*idx_shape, _D)

    # Compute byte offsets within each page
    # NOPE: page[safe_page, safe_offset * 576 + 0:448]
    # ROPE: page[safe_page, safe_offset * 576 + 448:576]
    # SCALES: page[safe_page, page_size * 576 + safe_offset * 8 + 0:7]

    nope_base = safe_offsets * _NOPE_ROPE_STRIDE  # (N,)
    nope_offsets = nope_base.unsqueeze(-1) + torch.arange(
        _NOPE_DIM, device=device, dtype=torch.long
    )  # (N, 448)

    rope_base = nope_base + _NOPE_DIM  # (N,)
    rope_offsets = rope_base.unsqueeze(-1) + torch.arange(
        _ROPE_DIM * 2, device=device, dtype=torch.long
    )  # (N, 128)

    scale_section_offset = page_size * _NOPE_ROPE_STRIDE  # 147456
    scale_base = scale_section_offset + safe_offsets * _SCALE_STRIDE  # (N,)
    scale_offsets = scale_base.unsqueeze(-1) + torch.arange(
        _NUM_TILES, device=device, dtype=torch.long
    )  # (N, 7)

    # Gather bytes per page — use advanced indexing
    # raw_pages[safe_pages, nope_offsets] → (N, 448)
    page_idx_nope = safe_pages.unsqueeze(-1).expand_as(nope_offsets)
    nope_bytes = raw_pages[page_idx_nope, nope_offsets]  # (N, 448) uint8

    page_idx_rope = safe_pages.unsqueeze(-1).expand_as(rope_offsets)
    rope_bytes = raw_pages[page_idx_rope, rope_offsets]  # (N, 128) uint8

    page_idx_scale = safe_pages.unsqueeze(-1).expand_as(scale_offsets)
    scale_bytes = raw_pages[page_idx_scale, scale_offsets]  # (N, 7) uint8

    # Reinterpret dtypes
    nope_fp8 = nope_bytes.view(torch.float8_e4m3fn)  # (N, 448)
    rope_bf16 = rope_bytes.contiguous().view(torch.bfloat16)  # (N, 64)
    scale_e8m0 = scale_bytes.view(torch.float8_e8m0fnu)  # (N, 7)

    # Dequantize: nope_tile * scale_tile → bf16 (vectorized)
    result = torch.empty(N, _D, dtype=torch.bfloat16, device=device)
    result[:, :_NOPE_DIM] = (
        (
            nope_fp8.view(N, _NUM_TILES, _TILE_SIZE).float()
            * scale_e8m0.view(N, _NUM_TILES, 1).float()
        )
        .view(N, _NOPE_DIM)
        .to(torch.bfloat16)
    )
    result[:, _NOPE_DIM:] = rope_bf16

    return result.reshape(*idx_shape, _D)


def _sm120_sparse_decode_fwd(
    q,
    k_cache,
    indices,
    topk_length,
    attn_sink,
    head_dim_v,
    softmax_scale,
    extra_k_cache=None,
    extra_indices=None,
    extra_topk_length=None,
):
    B, s_q, H_q, D_qk = q.shape
    num_pages, page_size, H_k, bpt = k_cache.shape
    topk = indices.shape[-1]

    invalid_mask = indices < 0
    safe_indices = indices.clamp(min=0)

    if topk_length is not None:
        topk_range = torch.arange(topk, device=topk_length.device).view(1, 1, topk)
        invalid_mask = invalid_mask | (topk_range >= topk_length.view(B, 1, 1))

    # Gather and dequantize using page-aware addressing
    gathered_kv = _gather_and_dequant(k_cache, safe_indices, page_size)

    if extra_k_cache is not None and extra_indices is not None:
        extra_topk = extra_indices.shape[-1]
        extra_page_size = extra_k_cache.shape[1]
        extra_invalid = extra_indices < 0
        extra_safe = extra_indices.clamp(min=0)
        if extra_topk_length is not None:
            extra_range = torch.arange(
                extra_topk, device=extra_topk_length.device
            ).view(1, 1, extra_topk)
            extra_invalid = extra_invalid | (
                extra_range >= extra_topk_length.view(B, 1, 1)
            )
        extra_kv = _gather_and_dequant(extra_k_cache, extra_safe, extra_page_size)
        gathered_kv = torch.cat([gathered_kv, extra_kv], dim=2)
        invalid_mask = torch.cat([invalid_mask, extra_invalid], dim=2)

    gathered_kv[invalid_mask] = 0.0

    q_f = q.float()
    kv_f = gathered_kv.float()
    kv_d = kv_f.shape[-1]
    if D_qk != kv_d:
        q_f = q_f[..., :kv_d]

    scores = torch.einsum("bshd,bstd->bsht", q_f, kv_f) * softmax_scale
    scores.masked_fill_(invalid_mask.unsqueeze(2).expand_as(scores), float("-inf"))

    lse = torch.logsumexp(scores, dim=-1)

    if attn_sink is not None:
        lse_for_out = torch.logsumexp(
            torch.stack([lse, attn_sink.view(1, 1, H_q).expand_as(lse)], dim=0), dim=0
        )
    else:
        lse_for_out = lse.clone()

    lonely = lse == float("-inf")
    lse_for_out[lonely] = float("inf")
    weights = torch.exp(scores - lse_for_out.unsqueeze(-1))
    out = torch.einsum("bsht,bstv->bshv", weights, kv_f[..., :head_dim_v])
    out[lonely.unsqueeze(-1).expand_as(out)] = 0.0

    return out.to(torch.bfloat16), lse.permute(0, 2, 1)


# SM120 FlashMLA: default FlashInfer (CUTLASS SM120 sparse MLA decode).
# Override with SGLANG_SM120_FLASHMLA_BACKEND=triton|torch to force fallback.
_sm120_default_backend = envs.SGLANG_SM120_FLASHMLA_BACKEND.get()


SM120_DECODE_MAX_TOKENS = 64
# Empirical SM120 (188-SM) FlashInfer sparse MLA crossover thresholds:
# - B in [48, 64]: 1-wave prefill_mg[_dual] (~67us dual / ~21us single) beats
#   decode_dsv4 auto (~94us dual / ~32us single) by ~25% even after a single
#   ~2-3us fused pad-to-65 launch (and saves ~42-59 MB mid_out scratch).
# - B in [95, 104] (dual, H=64): 2*B > 188 SMs triggers a 2-wave prefill cliff
#   (68.5 -> 134.5us); direct decode_dsv4(chunks_per_block=8) runs in 124.8-132.2us.
SM120_PREFILL_PAD_MIN_TOKENS = 48
SM120_2WAVE_CLIFF_MIN_TOKENS = 95
SM120_2WAVE_CLIFF_MAX_TOKENS = 104


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _sm120_mla_prefill_pad_mode() -> str:
    raw = os.environ.get("SGLANG_OPT_SM120_MLA_PREFILL_PAD_MODE", "pad65")
    mode = raw.strip().lower()
    return mode if mode in ("pad65", "decode_cpb", "off") else "pad65"


def _sm120_mla_prefill_pad_min_tokens() -> int:
    raw = os.environ.get("SGLANG_OPT_SM120_MLA_PREFILL_MIN_TOKENS")
    if raw is None:
        return SM120_PREFILL_PAD_MIN_TOKENS
    try:
        return max(1, int(raw))
    except ValueError:
        return SM120_PREFILL_PAD_MIN_TOKENS


def _sm120_mla_2wave_decode_enabled() -> bool:
    return _env_bool("SGLANG_OPT_SM120_MLA_2WAVE_DECODE", True)


def _sm120_mla_direct_decode_enabled() -> bool:
    return _env_bool("SGLANG_OPT_SM120_MLA_DIRECT_DECODE", True)


def _sm120_cake_split_max_tokens() -> int:
    raw = os.environ.get("SGLANG_OPT_SM120_CAKE_SPLIT_MAX_TOKENS")
    if raw is None:
        return SM120_CAKE_SPLIT_MAX_TOKENS
    try:
        return max(0, int(raw))
    except ValueError:
        return SM120_CAKE_SPLIT_MAX_TOKENS


def _detect_sm120_kv_format(
    k_bpt: int,
    has_extra: bool,
    extra_bpt: int,
) -> Tuple[str, bool]:
    """Classify SM120 cache format from main/extra bytes-per-token.

    Returns ``(kv_format, extra_fp4)``:
    - ``("v4", False)``: V4 584B main (+ optional 584B extra)
    - ``("v41", True)``: footer V41 528B main + footer V41_FP4 288B extra
    - ``("v41", False)``: footer V41 528B main (+ None or 528B V41 extra)
    """
    if k_bpt == _V41_FP8_BPT:
        if has_extra:
            if extra_bpt == _V41_FP4_BPT:
                return ("v41", True)
            if extra_bpt == _V41_FP8_BPT:
                return ("v41", False)
            raise ValueError(
                f"Unsupported SM120 V41 extra cache bytes_per_token={extra_bpt} "
                "(expected 288 for V41_FP4 or 528 for V41)"
            )
        return ("v41", False)
    return ("v4", False)


def _select_sm120_v41_route(
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    head_dim_v: int,
    has_extra: bool,
    extra_fp4: bool,
    *,
    has_cake: bool,
) -> str:
    """Route SM120 footer V41 (528B) attention calls.

    - Single cache (``V41 + None``) and mixed dual cache (``V41 + V41_FP4``):
      always route to ``cake_dsv41_mixed`` (2.02-5.17x faster, 10x better
      accuracy, zero page-split copy; never the slower sparse extra_fp4 path).
    - Dual FP8 cache (``V41 + V41``): route to ``v41_paged_fp8``
      (``_sparse_mla_sm120_paged_attention`` with ``kv_scale_format="ue8m0_g32"``).
    """
    del num_tokens  # CakeMix supports B=1..8192+ directly
    if (
        has_cake
        and (not has_extra or extra_fp4)
        and head_dim == 512
        and head_dim_v == 512
        and num_heads in _CAKE_SUPPORTED_HEADS
    ):
        return "cake_dsv41_mixed"
    return "v41_paged_fp8"


def _cake_split_plan(
    num_tokens: int,
    topk: int,
    extra_topk: int,
    *,
    split_max_tokens: int,
) -> Tuple[Optional[int], int]:
    """Return ``(num_splits_arg, scratch_splits)`` for ``cake_sparse_mla_sm120_dsv41_mixed_decode``.

    - For ``B > split_max_tokens`` with ``num_chunks <= 16`` (e.g. ``128+512 -> 10``):
      ``(1, 0)`` uses single-split with zero ``mid_out``/``mid_lse`` scratch.
    - For ``B <= split_max_tokens``: ``(None, num_chunks)`` lets FlashInfer's
      auto-planner pick the optimal split count while sizing scratch to
      ``num_chunks`` (>= any resolved split count).
    """
    num_chunks = (topk + 63) // 64 + (
        (extra_topk + 63) // 64 if extra_topk > 0 else 0
    )
    if num_chunks <= 1:
        return (1, 0)
    if num_tokens > split_max_tokens:
        if num_chunks <= _CAKE_MAX_CHUNKS_PER_BLOCK:
            return (1, 0)
        min_splits = (
            num_chunks + _CAKE_MAX_CHUNKS_PER_BLOCK - 1
        ) // _CAKE_MAX_CHUNKS_PER_BLOCK
        return (min_splits, min_splits)
    return (None, num_chunks)


@lru_cache(maxsize=1)
def _get_flashinfer_cake_dsv41_mixed():
    """Return ``flashinfer.mla.cake_sparse_mla_sm120_dsv41_mixed_decode`` if present."""
    try:
        from flashinfer.mla import cake_sparse_mla_sm120_dsv41_mixed_decode

        return cake_sparse_mla_sm120_dsv41_mixed_decode
    except (AttributeError, ImportError):
        return None


def sm120_supports_native_heads(
    kv_bytes_per_token: int,
    num_heads: int,
    extra_bytes_per_token: int = 0,
) -> bool:
    """Whether SM120 CakeMix can run ``num_heads`` directly without 64-head padding.

    Matches ``_select_sm120_v41_route``: only single-cache V41 (``extra=0``) and
    mixed V41 + V41_FP4 (``extra=288``) take CakeMix; dual-FP8 V41+V41 (``extra=528``)
    stays on ``_sparse_mla_sm120_paged_attention`` and keeps the caller's head pad.
    """
    return (
        kv_bytes_per_token == _V41_FP8_BPT
        and extra_bytes_per_token in (0, _V41_FP4_BPT)
        and num_heads in _CAKE_SUPPORTED_HEADS
        and _get_flashinfer_cake_dsv41_mixed() is not None
    )


def _sm120_decode_cpb(
    num_tokens: int,
    num_splits: int,
    *,
    is_dual: bool,
) -> Optional[int]:
    """Select optimal ``chunks_per_block`` for ``sparse_mla_sm120_decode_dsv4``.

    Must return the exact same value during eager warmup and CUDA Graph capture
    because FlashInfer's ``_functional_plan`` cache keys on ``chunks_per_block``.
    - Dual 2-wave cliff (B in [95, 104]): cpb=8 beats 2-wave prefill_mg_dual.
    - Mid-batch fallback (B in [48, 64] when decode_cpb mode is selected):
      c4 (B<=56) / c8 (B<=64) dual, c2 single.
    - Small decode (B <= 47): ``min(num_splits, ceil(B / 4))`` matches FlashInfer's
      optimal schedule (c1/c2/c3/c4/c5/c8/c10 for B=1/5/10/16/20/32/40) while
      bypassing ~25-65us of Python ``_resolve_cpb`` eager host overhead.
    """
    if num_splits <= 0:
        return None
    if SM120_2WAVE_CLIFF_MIN_TOKENS <= num_tokens <= SM120_2WAVE_CLIFF_MAX_TOKENS and is_dual:
        return min(num_splits, 8)
    if num_tokens >= SM120_PREFILL_PAD_MIN_TOKENS:
        if is_dual:
            return min(num_splits, 4 if num_tokens <= 56 else 8)
        return min(num_splits, 2)
    return min(num_splits, max(1, (num_tokens + 3) // 4))


def _select_sm120_flashinfer_route(
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    head_dim_v: int,
    has_extra: bool,
    *,
    decode_max_tokens: int,
    supported_heads: FrozenSet[int],
    has_decode_dsv4: bool,
    prefill_pad_mode: str,
    prefill_pad_min_tokens: int,
    enable_2wave_decode: bool,
    enable_direct_decode: bool,
) -> str:
    """Pure routing selector for SM120 FlashInfer sparse MLA."""
    if num_tokens > decode_max_tokens:
        if (
            enable_2wave_decode
            and has_decode_dsv4
            and has_extra
            and SM120_2WAVE_CLIFF_MIN_TOKENS <= num_tokens <= SM120_2WAVE_CLIFF_MAX_TOKENS
            and num_heads == 64
            and head_dim == 512
            and head_dim_v == 512
        ):
            return "decode_dsv4_2wave"
        return "prefill"

    if (
        prefill_pad_mode == "pad65"
        and prefill_pad_min_tokens <= num_tokens <= decode_max_tokens
        and decode_max_tokens > 0
        and head_dim % 4 == 0
    ):
        return "prefill_pad65"

    if (
        has_decode_dsv4
        and head_dim == 512
        and head_dim_v == 512
        and num_heads in supported_heads
        and (
            enable_direct_decode
            or (
                prefill_pad_mode == "decode_cpb"
                and prefill_pad_min_tokens <= num_tokens <= decode_max_tokens
            )
        )
    ):
        return "decode_dsv4"

    return "paged_attention_decode"


@lru_cache(maxsize=1)
def _get_flashinfer_decode_dsv4():
    """Return ``flashinfer.mla._sparse_mla_sm120.sparse_mla_sm120_decode_dsv4`` if present."""
    try:
        from flashinfer.mla._sparse_mla_sm120 import sparse_mla_sm120_decode_dsv4

        return sparse_mla_sm120_decode_dsv4
    except (AttributeError, ImportError):
        return None


@triton.jit
def _pad_mla_inputs_kernel(
    q_src_ptr,
    q_dst_ptr,
    idx_src_ptr,
    idx_dst_ptr,
    topk_len_src_ptr,
    topk_len_dst_ptr,
    extra_idx_src_ptr,
    extra_idx_dst_ptr,
    extra_len_src_ptr,
    extra_len_dst_ptr,
    B,
    q_row_u64,
    q_chunk_u64,
    topk,
    extra_topk,
    HAS_TOPK_LEN: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    HAS_EXTRA_TOPK_LEN: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_IDX: tl.constexpr,
):
    """Fused 1-launch pad of MLA inputs from ``B`` rows to ``target`` rows (e.g. 65).

    Padded rows ``[B, target)`` receive zeroed ``q``, ``-1`` indices, and ``0``
    ``topk_length`` so 1-wave ``prefill_mg[_dual]`` exits dummy CTAs immediately
    without touching KV memory or altering rows ``[0, B)``.
    """
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    in_bounds = row < B

    q_src_u64 = q_src_ptr.to(tl.pointer_type(tl.uint64))
    q_dst_u64 = q_dst_ptr.to(tl.pointer_type(tl.uint64))
    c_start = chunk * q_chunk_u64
    c_end = tl.minimum(c_start + q_chunk_u64, q_row_u64)
    row_base = row.to(tl.int64) * q_row_u64
    for off in tl.range(c_start, c_end, BLOCK_Q):
        offs = off + tl.arange(0, BLOCK_Q)
        mask = offs < c_end
        if in_bounds:
            vals = tl.load(q_src_u64 + row_base + offs, mask=mask, other=0)
        else:
            vals = tl.zeros((BLOCK_Q,), dtype=tl.uint64)
        tl.store(q_dst_u64 + row_base + offs, vals, mask=mask)

    if chunk != 0:
        return

    idx_base = row.to(tl.int64) * topk
    for off in tl.range(0, topk, BLOCK_IDX):
        offs = off + tl.arange(0, BLOCK_IDX)
        mask = offs < topk
        if in_bounds:
            vals = tl.load(idx_src_ptr + idx_base + offs, mask=mask, other=-1)
        else:
            vals = tl.full((BLOCK_IDX,), -1, dtype=tl.int32)
        tl.store(idx_dst_ptr + idx_base + offs, vals, mask=mask)

    if HAS_TOPK_LEN:
        tlen = tl.load(topk_len_src_ptr + row, mask=in_bounds, other=0).to(tl.int32)
    else:
        tlen = tl.where(in_bounds, topk, 0).to(tl.int32)
    tl.store(topk_len_dst_ptr + row, tlen)

    if HAS_EXTRA:
        e_base = row.to(tl.int64) * extra_topk
        for off in tl.range(0, extra_topk, BLOCK_IDX):
            offs = off + tl.arange(0, BLOCK_IDX)
            mask = offs < extra_topk
            if in_bounds:
                vals = tl.load(extra_idx_src_ptr + e_base + offs, mask=mask, other=-1)
            else:
                vals = tl.full((BLOCK_IDX,), -1, dtype=tl.int32)
            tl.store(extra_idx_dst_ptr + e_base + offs, vals, mask=mask)
        if HAS_EXTRA_TOPK_LEN:
            elen = tl.load(extra_len_src_ptr + row, mask=in_bounds, other=0).to(tl.int32)
        else:
            elen = tl.where(in_bounds, extra_topk, 0).to(tl.int32)
        tl.store(extra_len_dst_ptr + row, elen)


def _get_persistent_buffer(
    key: str,
    shape: Tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    from sglang.srt.runtime_context import get_resources

    buffers = get_resources().buffers
    buf = buffers.get(key)
    if buf is not None and tuple(buf.shape) == shape and buf.dtype == dtype:
        return buf
    # Never cache a CUDA-Graph private-pool allocation into global resources:
    # subsequent eager calls or graphs with a different pool would alias/UAF it.
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return torch.empty(shape, dtype=dtype, device=device)
    with torch.inference_mode(False):
        buf = torch.empty(shape, dtype=dtype, device=device)
    buffers[key] = buf
    return buf


def _get_persistent_flat_buffer(
    key: str,
    min_numel: int,
    reserve_numel: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return a 1D global buffer with at least ``min_numel`` elements.

    Reuses pre-warmed global scratch during CUDA Graph capture (0 B graph-pool
    allocation) and never caches capture-pool tensors into global resources.
    """
    from sglang.srt.runtime_context import get_resources

    buffers = get_resources().buffers
    buf = buffers.get(key)
    if buf is not None and buf.dtype == dtype and buf.numel() >= min_numel:
        return buf[:min_numel]
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return torch.empty((min_numel,), dtype=dtype, device=device)
    alloc_numel = max(min_numel, reserve_numel)
    with torch.inference_mode(False):
        new_buf = torch.empty((alloc_numel,), dtype=dtype, device=device)
    # Pin any replaced buffer so an earlier CUDA Graph that captured its address
    # can never hit a use-after-free on replay.
    if buf is not None:
        buffers.setdefault(f"{key}:retired", []).append(buf)
    buffers[key] = new_buf
    return new_buf[:min_numel]


def _ensure_v41_split_scratch(
    device: torch.device,
    scratch_heads: int,
    head_dim_v: int,
    max_chunks: int,
    max_tokens: int,
) -> None:
    """Pre-allocate one shared flat V41 split-K scratch pair outside CUDA Graph
    capture so every B <= max_tokens graph bucket reuses it with 0 B overhead."""
    if max_tokens <= 0 or max_chunks <= 0:
        return
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return
    mid_out_numel = max_tokens * scratch_heads * max_chunks * head_dim_v
    mid_lse_numel = max_tokens * scratch_heads * max_chunks
    _get_persistent_flat_buffer(
        f"flash_mla_sm120_v41_mid_out:{device}:{torch.bfloat16}",
        mid_out_numel,
        mid_out_numel,
        torch.bfloat16,
        device,
    )
    _get_persistent_flat_buffer(
        f"flash_mla_sm120_v41_mid_lse:{device}",
        mid_lse_numel,
        mid_lse_numel,
        torch.float32,
        device,
    )


def _flash_mla_sm120_cake_dsv41_mixed(
    q2: torch.Tensor,
    kv_u8: torch.Tensor,
    idx: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    attn_sink: Optional[torch.Tensor],
    head_dim_v: int,
    softmax_scale: float,
    extra_kv_u8: Optional[torch.Tensor],
    extra_idx: Optional[torch.Tensor],
    extra_topk_length: Optional[torch.Tensor],
):
    """Run FlashInfer SM120 CakeMix sparse MLA over footer V41 (528B) + optional
    footer V41_FP4 (288B) caches directly (no 256->64 page-split copy)."""
    cake_fn = _get_flashinfer_cake_dsv41_mixed()
    assert cake_fn is not None

    q2 = q2.contiguous()
    if q2.dtype != torch.bfloat16:
        q2 = q2.to(torch.bfloat16)
    idx = idx.contiguous()
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    if topk_length is not None:
        topk_length = topk_length.contiguous()
        if topk_length.dtype != torch.int32:
            topk_length = topk_length.to(torch.int32)

    has_extra = extra_kv_u8 is not None and extra_idx is not None
    if has_extra:
        extra_idx = extra_idx.contiguous()
        if extra_idx.dtype != torch.int32:
            extra_idx = extra_idx.to(torch.int32)
        if extra_topk_length is not None:
            extra_topk_length = extra_topk_length.contiguous()
            if extra_topk_length.dtype != torch.int32:
                extra_topk_length = extra_topk_length.to(torch.int32)
    else:
        extra_kv_u8 = None
        extra_idx = None
        extra_topk_length = None

    B, H, _ = q2.shape
    dev = q2.device
    topk = idx.shape[-1]
    extra_topk = extra_idx.shape[-1] if has_extra else 0
    split_max = _sm120_cake_split_max_tokens()
    num_splits_arg, scratch_splits = _cake_split_plan(
        B, topk, extra_topk, split_max_tokens=split_max
    )

    # Pre-warm the single shared flat decode/CG scratch (<= split_max tokens) on
    # any eager call so every B <= split_max CG bucket costs 0 B graph-pool VRAM.
    reserve_chunks = max(scratch_splits if B <= split_max else 0, 10)
    if (
        split_max > 0
        and (dev.type != "cuda" or not torch.cuda.is_current_stream_capturing())
    ):
        _ensure_v41_split_scratch(dev, H, head_dim_v, reserve_chunks, split_max)

    if scratch_splits > 0:
        if B <= split_max:
            mid_out = _get_persistent_flat_buffer(
                f"flash_mla_sm120_v41_mid_out:{dev}:{torch.bfloat16}",
                B * H * scratch_splits * head_dim_v,
                split_max * H * reserve_chunks * head_dim_v,
                torch.bfloat16,
                dev,
            ).view(B, H, scratch_splits, head_dim_v)
            mid_lse = _get_persistent_flat_buffer(
                f"flash_mla_sm120_v41_mid_lse:{dev}",
                B * H * scratch_splits,
                split_max * H * reserve_chunks,
                torch.float32,
                dev,
            ).view(B, H, scratch_splits)
        else:
            # Rare num_chunks > 16 large prefill: use transient scratch so we
            # never pin multi-GB prefill buffers into global resources.
            mid_out = torch.empty(
                (B, H, scratch_splits, head_dim_v), dtype=torch.bfloat16, device=dev
            )
            mid_lse = torch.empty(
                (B, H, scratch_splits), dtype=torch.float32, device=dev
            )
    else:
        mid_out = None
        mid_lse = None

    output = torch.empty((B, H, head_dim_v), dtype=torch.bfloat16, device=dev)
    out_lse = torch.empty((B, H), dtype=torch.float32, device=dev)
    cake_fn(
        q2,
        kv_u8,
        idx,
        output,
        out_lse,
        float(softmax_scale),
        topk_length=topk_length,
        attn_sink=attn_sink,
        extra_kv_cache=extra_kv_u8,
        extra_indices=extra_idx,
        extra_topk_length=extra_topk_length,
        mid_out=mid_out,
        mid_lse=mid_lse,
        lse_scale=1.0,
        num_splits=num_splits_arg,
    )
    return (output.unsqueeze(1), None)


def _flash_mla_sm120_v41_paged_fp8(
    q2: torch.Tensor,
    kv_u8: torch.Tensor,
    idx: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    attn_sink: Optional[torch.Tensor],
    head_dim_v: int,
    softmax_scale: float,
    extra_kv_u8: Optional[torch.Tensor],
    extra_idx: Optional[torch.Tensor],
    extra_topk_length: Optional[torch.Tensor],
    *,
    extra_fp4: bool = False,
):
    """Run FlashInfer SM120 paged attention over footer V41 (528B) + V41 (528B)
    dual-FP8 caches (or fallback when CakeMix is unavailable)."""
    from flashinfer.mla._sparse_mla_sm120 import _sparse_mla_sm120_paged_attention

    q2 = q2.contiguous()
    idx = idx.contiguous()
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    if topk_length is not None:
        topk_length = topk_length.contiguous()
        if topk_length.dtype != torch.int32:
            topk_length = topk_length.to(torch.int32)

    has_extra = extra_kv_u8 is not None and extra_idx is not None
    if has_extra:
        extra_idx = extra_idx.contiguous()
        if extra_idx.dtype != torch.int32:
            extra_idx = extra_idx.to(torch.int32)
        if extra_topk_length is not None:
            extra_topk_length = extra_topk_length.contiguous()
            if extra_topk_length.dtype != torch.int32:
                extra_topk_length = extra_topk_length.to(torch.int32)
    else:
        extra_kv_u8 = None
        extra_idx = None
        extra_topk_length = None

    B, H, _ = q2.shape
    dev = q2.device
    output = torch.empty((B, H, head_dim_v), dtype=torch.bfloat16, device=dev)
    out_lse = torch.empty((B, H), dtype=torch.float32, device=dev)

    fi_decode_max, _ = _flashinfer_dsv4_decode_capabilities()
    decode_max = fi_decode_max if fi_decode_max > 0 else SM120_DECODE_MAX_TOKENS
    if B <= decode_max:
        topk = idx.shape[-1]
        extra_topk = extra_idx.shape[-1] if has_extra else 0
        num_splits = (topk + 63) // 64 + (
            (extra_topk + 63) // 64 if extra_topk > 0 else 0
        )
        scratch_h = 8 if H == 8 else ((H + 15) // 16) * 16
        reserve_chunks = max(num_splits, 10)
        if dev.type != "cuda" or not torch.cuda.is_current_stream_capturing():
            _ensure_v41_split_scratch(
                dev, scratch_h, head_dim_v, reserve_chunks, decode_max
            )
        mid_out = _get_persistent_flat_buffer(
            f"flash_mla_sm120_v41_mid_out:{dev}:{torch.bfloat16}",
            B * scratch_h * num_splits * head_dim_v,
            decode_max * scratch_h * reserve_chunks * head_dim_v,
            torch.bfloat16,
            dev,
        ).view(B, scratch_h, num_splits, head_dim_v)
        mid_lse = _get_persistent_flat_buffer(
            f"flash_mla_sm120_v41_mid_lse:{dev}",
            B * scratch_h * num_splits,
            decode_max * scratch_h * reserve_chunks,
            torch.float32,
            dev,
        ).view(B, scratch_h, num_splits)
    else:
        mid_out = None
        mid_lse = None

    _sparse_mla_sm120_paged_attention(
        q2,
        kv_u8,
        idx,
        output,
        out_lse,
        float(softmax_scale),
        d_v=head_dim_v,
        kv_scale_format="ue8m0_g32",
        topk_length=topk_length,
        attn_sink=attn_sink,
        extra_kv_cache=extra_kv_u8,
        extra_indices=extra_idx,
        extra_topk_length=extra_topk_length,
        mid_out=mid_out,
        mid_lse=mid_lse,
        extra_fp4=extra_fp4,
    )
    return (output.unsqueeze(1), None)


def _ensure_pad_buffers(
    device: torch.device,
    target_tokens: int,
    num_heads: int,
    head_dim: int,
    q_dtype: torch.dtype,
    topk: int,
    extra_topk: int,
) -> None:
    """Pre-allocate shared static pad65 buffers outside CUDA Graph capture so
    every captured graph bucket reuses them with 0 B graph-pool overhead."""
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return
    _get_persistent_buffer(
        f"flash_mla_sm120_pad_q:{device}:{target_tokens}:{num_heads}:{head_dim}:{q_dtype}",
        (target_tokens, num_heads, head_dim),
        q_dtype,
        device,
    )
    _get_persistent_buffer(
        f"flash_mla_sm120_pad_idx:{device}:{target_tokens}:{topk}",
        (target_tokens, topk),
        torch.int32,
        device,
    )
    _get_persistent_buffer(
        f"flash_mla_sm120_pad_tlen:{device}:{target_tokens}",
        (target_tokens,),
        torch.int32,
        device,
    )
    if extra_topk > 0:
        _get_persistent_buffer(
            f"flash_mla_sm120_pad_eidx:{device}:{target_tokens}:{extra_topk}",
            (target_tokens, extra_topk),
            torch.int32,
            device,
        )
        _get_persistent_buffer(
            f"flash_mla_sm120_pad_elen:{device}:{target_tokens}",
            (target_tokens,),
            torch.int32,
            device,
        )


def _flash_mla_sm120_prefill_padded(
    q2: torch.Tensor,
    kv_64: torch.Tensor,
    idx: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    attn_sink: Optional[torch.Tensor],
    head_dim_v: int,
    softmax_scale: float,
    extra_kv_u8: Optional[torch.Tensor],
    extra_idx: Optional[torch.Tensor],
    extra_topk_length: Optional[torch.Tensor],
    target_tokens: int,
):
    """Pad ``B <= 64`` batch to ``target_tokens`` (65) in one fused Triton launch
    and run FlashInfer's 1-wave ``prefill_mg[_dual]`` kernel."""
    from flashinfer.mla._sparse_mla_sm120 import _sparse_mla_sm120_paged_attention

    q2 = q2.contiguous()
    idx = idx.contiguous()
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    B, H, D = q2.shape
    topk = idx.shape[-1]
    dev = q2.device

    has_topk_len = topk_length is not None
    if has_topk_len:
        topk_length = topk_length.contiguous()
        if topk_length.dtype != torch.int32:
            topk_length = topk_length.to(torch.int32)

    has_extra = extra_kv_u8 is not None and extra_idx is not None
    extra_topk = 0
    has_extra_topk_len = False
    if has_extra:
        extra_idx = extra_idx.contiguous()
        if extra_idx.dtype != torch.int32:
            extra_idx = extra_idx.to(torch.int32)
        extra_topk = extra_idx.shape[-1]
        has_extra_topk_len = extra_topk_length is not None
        if has_extra_topk_len:
            extra_topk_length = extra_topk_length.contiguous()
            if extra_topk_length.dtype != torch.int32:
                extra_topk_length = extra_topk_length.to(torch.int32)

    q_pad = _get_persistent_buffer(
        f"flash_mla_sm120_pad_q:{dev}:{target_tokens}:{H}:{D}:{q2.dtype}",
        (target_tokens, H, D),
        q2.dtype,
        dev,
    )
    idx_pad = _get_persistent_buffer(
        f"flash_mla_sm120_pad_idx:{dev}:{target_tokens}:{topk}",
        (target_tokens, topk),
        torch.int32,
        dev,
    )
    topk_len_pad = _get_persistent_buffer(
        f"flash_mla_sm120_pad_tlen:{dev}:{target_tokens}",
        (target_tokens,),
        torch.int32,
        dev,
    )
    if has_extra:
        extra_idx_pad = _get_persistent_buffer(
            f"flash_mla_sm120_pad_eidx:{dev}:{target_tokens}:{extra_topk}",
            (target_tokens, extra_topk),
            torch.int32,
            dev,
        )
        extra_len_pad = _get_persistent_buffer(
            f"flash_mla_sm120_pad_elen:{dev}:{target_tokens}",
            (target_tokens,),
            torch.int32,
            dev,
        )
    else:
        extra_idx_pad = None
        extra_len_pad = None

    q_row_bytes = H * D * q2.element_size()
    assert q_row_bytes % 8 == 0 and q2.data_ptr() % 8 == 0 and q_pad.data_ptr() % 8 == 0
    q_row_u64 = q_row_bytes // 8
    q_chunks = 8
    q_chunk_u64 = triton.cdiv(q_row_u64, q_chunks)

    _pad_mla_inputs_kernel[(target_tokens, q_chunks)](
        q2,
        q_pad,
        idx,
        idx_pad,
        topk_length if has_topk_len else idx,
        topk_len_pad,
        extra_idx if has_extra else idx,
        extra_idx_pad if has_extra else idx_pad,
        extra_topk_length if has_extra_topk_len else idx,
        extra_len_pad if has_extra else topk_len_pad,
        B,
        q_row_u64,
        q_chunk_u64,
        topk,
        extra_topk,
        HAS_TOPK_LEN=has_topk_len,
        HAS_EXTRA=has_extra,
        HAS_EXTRA_TOPK_LEN=has_extra_topk_len,
        BLOCK_Q=256,
        BLOCK_IDX=256,
        num_warps=4,
    )

    output_pad = q2.new_empty((target_tokens, H, head_dim_v), dtype=torch.bfloat16)
    out_lse_pad = torch.empty((target_tokens, H), dtype=torch.float32, device=dev)
    _sparse_mla_sm120_paged_attention(
        q_pad,
        kv_64,
        idx_pad,
        output_pad,
        out_lse_pad,
        softmax_scale,
        d_v=head_dim_v,
        topk_length=topk_len_pad,
        attn_sink=attn_sink,
        extra_kv_cache=extra_kv_u8 if has_extra else None,
        extra_indices=extra_idx_pad,
        extra_topk_length=extra_len_pad,
        mid_out=None,
        mid_lse=None,
    )
    return (output_pad[:B].unsqueeze(1), None)


def _flash_mla_sm120_decode_dsv4_direct(
    q2: torch.Tensor,
    kv_64: torch.Tensor,
    idx: torch.Tensor,
    topk_length: Optional[torch.Tensor],
    attn_sink: Optional[torch.Tensor],
    head_dim_v: int,
    softmax_scale: float,
    extra_kv_u8: Optional[torch.Tensor],
    extra_idx: Optional[torch.Tensor],
    extra_topk_length: Optional[torch.Tensor],
    *,
    chunks_per_block: Optional[int],
):
    """Direct call to ``sparse_mla_sm120_decode_dsv4`` with exact contiguous scratch."""
    decode_dsv4 = _get_flashinfer_decode_dsv4()
    assert decode_dsv4 is not None

    B, H, _ = q2.shape
    dev = q2.device
    topk = idx.shape[-1]
    extra_topk = extra_idx.shape[-1] if extra_idx is not None else 0
    _BI = 64
    num_splits = (topk + _BI - 1) // _BI + (
        (extra_topk + _BI - 1) // _BI if extra_topk > 0 else 0
    )
    # Exact contiguous [B, H, num_splits, d_v] and [B, H, num_splits] scratch
    # avoids FlashInfer's internal view-slice copy (~5us).
    mid_out = torch.empty(
        B, H, num_splits, head_dim_v, dtype=torch.bfloat16, device=dev
    )
    mid_lse = torch.empty(B, H, num_splits, dtype=torch.float32, device=dev)
    output = torch.empty(B, H, head_dim_v, dtype=torch.bfloat16, device=dev)
    out_lse = torch.empty(B, H, dtype=torch.float32, device=dev)
    decode_dsv4(
        q2,
        kv_64,
        idx,
        mid_out,
        mid_lse,
        output,
        out_lse,
        softmax_scale,
        topk_length=topk_length,
        attn_sink=attn_sink,
        extra_kv_cache=extra_kv_u8,
        extra_indices=extra_idx,
        extra_topk_length=extra_topk_length,
        chunks_per_block=chunks_per_block,
    )
    return (output.unsqueeze(1), None)


def _flash_mla_sm120_prefill(
    q,
    k_cache,
    indices,
    topk_length,
    attn_sink,
    head_dim_v,
    softmax_scale,
    extra_k_cache,
    extra_indices,
    extra_topk_length,
):
    from flashinfer.mla._sparse_mla_sm120 import _sparse_mla_sm120_paged_attention

    q2 = q.squeeze(1) if q.ndim == 4 else q
    num_tokens, num_heads, _ = q2.shape
    dev = q2.device
    kv_u8 = k_cache.view(torch.uint8) if k_cache.dtype != torch.uint8 else k_cache
    src_pbs = k_cache.shape[1] if k_cache.ndim >= 3 else _PBS_SRC
    idx = indices.squeeze(1) if indices.dim() == 3 else indices
    kv_64 = (
        _split_kv_pages_to_64(kv_u8, src_pbs, touched_indices=idx)
        if src_pbs != _PBS_DST
        else kv_u8
    )
    extra_kv_u8 = (
        extra_k_cache.view(torch.uint8)
        if extra_k_cache is not None and extra_k_cache.dtype != torch.uint8
        else extra_k_cache
    )
    extra_idx = (
        extra_indices.squeeze(1)
        if extra_indices is not None and extra_indices.dim() == 3
        else extra_indices
    )
    output = q2.new_empty((num_tokens, num_heads, head_dim_v), dtype=torch.bfloat16)
    out_lse = torch.empty((num_tokens, num_heads), dtype=torch.float32, device=dev)
    _sparse_mla_sm120_paged_attention(
        q2,
        kv_64,
        idx,
        output,
        out_lse,
        softmax_scale,
        d_v=head_dim_v,
        topk_length=topk_length,
        attn_sink=attn_sink,
        extra_kv_cache=extra_kv_u8,
        extra_indices=extra_idx,
        extra_topk_length=extra_topk_length,
        mid_out=None,
        mid_lse=None,
    )
    return (output.unsqueeze(1), None)


@lru_cache(maxsize=1)
def _flashinfer_dsv4_decode_capabilities() -> Tuple[int, FrozenSet[int]]:
    """Read the installed FlashInfer DSV4 decode capabilities once."""
    try:
        from flashinfer.mla._sparse_mla_sm120 import (
            _DECODE_DSV4_DISPATCH,
            _DECODE_MAX_TOKENS,
        )
    except (AttributeError, ImportError):
        return 0, frozenset()

    return int(_DECODE_MAX_TOKENS), frozenset(
        heads for heads, _ in _DECODE_DSV4_DISPATCH
    )


def flashinfer_dsv4_decode_supports_num_heads(num_heads: int, num_tokens: int) -> bool:
    """Return whether FlashInfer supports this DSV4 decode head count.

    Keep this capability check fail-closed because SGLang can be used with a
    locally installed FlashInfer even though the release dependency is pinned.
    The padded 64-head decode path remains the safe fallback for older builds.
    Prefill head selection is handled separately by the caller.
    """
    decode_max_tokens, supported_heads = _flashinfer_dsv4_decode_capabilities()
    return num_tokens <= decode_max_tokens and num_heads in supported_heads


def flash_mla_with_kvcache_sm120(**kwargs):
    """SM120 FlashMLA sparse decode entry point.

    Dispatches to FlashInfer (default if available), Triton, or PyTorch fallback.
    """
    q = kwargs["q"]
    k_cache = kwargs["k_cache"]
    indices = kwargs["indices"]
    topk_length = kwargs.get("topk_length")
    attn_sink = kwargs.get("attn_sink")
    head_dim_v = kwargs["head_dim_v"]
    softmax_scale = kwargs.get("softmax_scale")
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    extra_k_cache = kwargs.get("extra_k_cache")
    extra_indices = kwargs.get("extra_indices_in_kvcache")
    extra_topk_length = kwargs.get("extra_topk_length")

    if _sm120_default_backend == "flashinfer":
        return _flash_mla_flashinfer(
            q,
            k_cache,
            indices,
            topk_length,
            attn_sink,
            head_dim_v,
            softmax_scale,
            extra_k_cache,
            extra_indices,
            extra_topk_length,
        )

    if _sm120_default_backend == "triton":
        from sglang.kernels.ops.attention.flash_mla_sm120_triton import (
            flash_mla_sparse_decode_triton,
        )

        out, lse = flash_mla_sparse_decode_triton(
            q,
            k_cache,
            indices,
            topk_length,
            attn_sink,
            head_dim_v,
            softmax_scale,
            extra_k_cache,
            extra_indices,
            extra_topk_length,
        )
        return (out, lse)

    out, lse = _sm120_sparse_decode_fwd(
        q,
        k_cache,
        indices,
        topk_length,
        attn_sink,
        head_dim_v,
        softmax_scale,
        extra_k_cache,
        extra_indices,
        extra_topk_length,
    )
    return (out, lse)


# --- Page-split utilities: pbs=256 → pbs=64 ---
# SGLang SWA KV cache footer layout per 256-token page:
#   [data: 256 * 576 bytes] [scale: 256 * 8 bytes] [padding]
# FlashInfer decode_dsv4 expects per 64-token page:
#   [data: 64 * 576 bytes] [scale: 64 * 8 bytes] [padding to 37440]
_PBS_SRC = 256  # SGLang physical page size
_PBS_DST = 64  # FlashInfer page_block_size
_NOPE_ROPE_STRIDE = 576  # bytes per token for nope+rope
_SCALE_STRIDE = 8  # bytes per token for scale (7 + 1 pad)
_BYTES_PER_DST_PAGE = (
    _PBS_DST * _NOPE_ROPE_STRIDE + _PBS_DST * _SCALE_STRIDE
)  # 64*576 + 64*8 = 37376 + 512 = 37888
# Padded to 576 alignment

_BYTES_PER_DST_PAGE_PADDED = math.ceil(_BYTES_PER_DST_PAGE / 576) * 576  # 37440


@triton.jit
def _page_split_kernel(
    src_ptr,
    dst_ptr,
    N_pages,
    src_stride0: tl.constexpr,
    dst_stride0: tl.constexpr,
    DATA_PER_SUB: tl.constexpr,  # 64 * 576 = 36864
    SCALE_PER_SUB: tl.constexpr,  # 64 * 8 = 512
    SRC_SCALE_OFF: tl.constexpr,  # 256 * 576 = 147456
    DST_SCALE_OFF: tl.constexpr,  # 64 * 576 = 36864
    RATIO: tl.constexpr,  # 4
    BLOCK_SIZE: tl.constexpr,
    mask_ptr,
    HAS_MASK: tl.constexpr,
):
    """Fused page-split: copy data+scale for all sub-pages in one kernel.

    When HAS_MASK is set, only pages flagged in ``mask_ptr`` (int8, 1=touched)
    are copied; untouched pages are skipped so the kernel no longer rewrites the
    entire KV pool every decode step.
    """
    pid = tl.program_id(0)
    page_idx = pid // RATIO
    sub = pid % RATIO

    if page_idx >= N_pages:
        return

    if HAS_MASK:
        if tl.load(mask_ptr + page_idx) == 0:
            return

    # All layout strides/offsets are 8-byte aligned (asserted at the call
    # site), so copy in u64 lanes instead of single bytes.
    src_u64 = src_ptr.to(tl.pointer_type(tl.uint64))
    dst_u64 = dst_ptr.to(tl.pointer_type(tl.uint64))
    src_base = src_u64 + page_idx * (src_stride0 // 8)
    dst_base = dst_u64 + (page_idx * RATIO + sub) * (dst_stride0 // 8)

    DATA_U64: tl.constexpr = DATA_PER_SUB // 8
    SCALE_U64: tl.constexpr = SCALE_PER_SUB // 8

    # Copy data region: DATA_U64 u64 lanes from src offset sub*DATA_U64
    data_src_off = sub * DATA_U64
    for start in tl.range(0, DATA_U64, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < DATA_U64
        vals = tl.load(src_base + data_src_off + offs, mask=mask)
        tl.store(dst_base + offs, vals, mask=mask)

    # Copy scale region: SCALE_U64 u64 lanes
    scale_src_off = SRC_SCALE_OFF // 8 + sub * SCALE_U64
    for start in tl.range(0, SCALE_U64, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < SCALE_U64
        vals = tl.load(src_base + scale_src_off + offs, mask=mask)
        tl.store(dst_base + DST_SCALE_OFF // 8 + offs, vals, mask=mask)


@triton.jit
def _page_mark_kernel(
    indices_ptr,
    mask_ptr,
    N_idx,
    SRC_PBS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Mark touched source pages (1 byte each) from token-level indices.

    ``indices`` are token indices into the pbs=SRC_PBS SWA pool; -1 = invalid.
    Each valid token marks ``mask[token // SRC_PBS] = 1``. Concurrent stores of
    the same value 1 are safe (no atomic needed).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    valid = offs < N_idx
    idx = tl.load(indices_ptr + offs, mask=valid, other=-1)
    keep = valid & (idx >= 0)
    page = idx // SRC_PBS
    tl.store(mask_ptr + page, tl.full((BLOCK,), 1, tl.int8), mask=keep)


def _split_kv_pages_to_64(
    kv_u8: torch.Tensor,
    src_pbs: int,
    touched_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Split pbs=N footer-format pages into pbs=64 footer-format pages.

    When ``touched_indices`` (token-level int32 indices into the pbs=src_pbs
    SWA pool, -1 = invalid) is provided, only the source pages that actually
    contain a referenced token are copied. This avoids rewriting the entire KV
    pool on every decode step (only ~2*batch pages are touched vs the full
    pool). The output buffer is persistent and reused across steps; untouched
    dst pages simply retain their (unreferenced) stale data.
    """
    assert src_pbs % _PBS_DST == 0 and src_pbs >= _PBS_DST
    if src_pbs == _PBS_DST:
        return kv_u8

    N = kv_u8.shape[0]
    ratio = src_pbs // _PBS_DST
    num_dst_pages = N * ratio

    from sglang.srt.runtime_context import get_resources

    # Pre-allocated grow-only buffer for page-split output per device.
    dev = kv_u8.device
    buffers = get_resources().buffers
    key = f"flash_mla_sm120_split:{dev}"
    buf = buffers.get(key)
    if buf is None or buf.shape[0] < num_dst_pages:
        # The first allocation can happen under inference mode (autotune), but
        # the buffer is written again during CUDA graph capture outside
        # inference mode, where an inference tensor cannot be mutated.
        with torch.inference_mode(False):
            buf = torch.empty(
                num_dst_pages,
                _BYTES_PER_DST_PAGE_PADDED,
                dtype=torch.uint8,
                device=dev,
            )
        buffers[key] = buf
    out = buf[:num_dst_pages]

    # Get raw 2D view of source
    src_2d = kv_u8
    if src_2d.ndim == 4:
        src_stride0 = src_2d.stride(0)
        src_2d = torch.as_strided(src_2d, (N, src_stride0), (src_stride0, 1))
    else:
        src_stride0 = src_2d.stride(0)

    use_mask = touched_indices is not None and touched_indices.numel() > 0
    mask_ptr = src_2d  # dummy, never dereferenced when HAS_MASK is False
    if use_mask:
        # Persistent per-device int8 mask, zeroed each call (cheap memset,
        # captured cleanly by CUDA graph). 1 = page is referenced this step.
        mkey = f"flash_mla_sm120_mask:{dev}"
        mbuf = buffers.get(mkey)
        if mbuf is None or mbuf.shape[0] < N:
            # The first allocation can happen under inference mode (autotune),
            # but the buffer is zeroed again later during CUDA graph capture
            # outside inference mode -- an inference tensor cannot be mutated
            # there, so force a normal tensor.
            with torch.inference_mode(False):
                mbuf = torch.empty(N, dtype=torch.int8, device=dev)
            buffers[mkey] = mbuf
        mask = mbuf[:N]
        mask.zero_()
        idx_flat = touched_indices.reshape(-1).contiguous()
        if idx_flat.dtype != torch.int32:
            idx_flat = idx_flat.to(torch.int32)
        _MARK_BLOCK = 1024
        _page_mark_kernel[(triton.cdiv(idx_flat.numel(), _MARK_BLOCK),)](
            idx_flat,
            mask,
            idx_flat.numel(),
            src_pbs,  # SRC_PBS
            _MARK_BLOCK,
        )
        mask_ptr = mask

    assert src_stride0 % 8 == 0 and _BYTES_PER_DST_PAGE_PADDED % 8 == 0
    grid = (N * ratio,)
    _page_split_kernel[grid](
        src_2d,
        out,
        N,
        src_stride0,
        _BYTES_PER_DST_PAGE_PADDED,
        _PBS_DST * _NOPE_ROPE_STRIDE,  # DATA_PER_SUB = 36864
        _PBS_DST * _SCALE_STRIDE,  # SCALE_PER_SUB = 512
        src_pbs * _NOPE_ROPE_STRIDE,  # SRC_SCALE_OFF = 147456
        _PBS_DST * _NOPE_ROPE_STRIDE,  # DST_SCALE_OFF = 36864
        ratio,  # RATIO = 4
        1024,  # BLOCK_SIZE
        mask_ptr,
        use_mask,  # HAS_MASK
    )

    bpt = _NOPE_ROPE_STRIDE + _SCALE_STRIDE  # 584
    return out.as_strided(
        (num_dst_pages, _PBS_DST, 1, bpt),
        (_BYTES_PER_DST_PAGE_PADDED, bpt, bpt, 1),
    )


def _flash_mla_flashinfer(
    q,
    k_cache,
    indices,
    topk_length,
    attn_sink,
    head_dim_v,
    softmax_scale,
    extra_k_cache,
    extra_indices,
    extra_topk_length,
):
    """FlashInfer SM120 sparse MLA via the paged-attention dispatcher.

    SGLang SWA pool uses page_size=256 (footer format: 256*576 bytes data + 256*8 bytes scale).
    FlashInfer decode_dsv4 fast path requires page_block_size=64 (footer: 64*576 + 64*8).
    We split 256-token pages into 4 virtual 64-token pages.
    Token indices are invariant under page-split (identity mapping).
    """
    from flashinfer.mla._sparse_mla_sm120 import (
        _sparse_mla_sm120_paged_attention,
    )

    q2 = q.squeeze(1) if q.ndim == 4 else q
    B, H, D = q2.shape  # (batch, num_heads, head_dim)
    dev = q2.device
    if B == 0:
        return (q2.new_empty((0, 1, H, head_dim_v), dtype=torch.bfloat16), None)

    # Indices: no remapping needed (page-split preserves token addressing).
    idx = indices.squeeze(1) if indices.dim() == 3 else indices

    kv_u8 = k_cache.view(torch.uint8) if k_cache.dtype != torch.uint8 else k_cache
    extra_kv_u8 = (
        extra_k_cache.view(torch.uint8)
        if extra_k_cache is not None and extra_k_cache.dtype != torch.uint8
        else extra_k_cache
    )
    extra_idx = (
        extra_indices.squeeze(1)
        if extra_indices is not None and extra_indices.dim() == 3
        else extra_indices
    )
    has_extra = extra_kv_u8 is not None and extra_idx is not None

    # Footer V4.1 caches (528B main + optional 288B V41_FP4 or 528B V41 extra):
    # FlashInfer SM120 CakeMix / V41 kernels support runtime main=256 / extra=64..256
    # page sizes natively — bypass the V4 256->64 page-split copy and pad65 entirely.
    kv_format, extra_fp4 = _detect_sm120_kv_format(
        kv_u8.shape[-1],
        has_extra,
        extra_kv_u8.shape[-1] if has_extra else 0,
    )
    if kv_format == "v41":
        cake_fn = _get_flashinfer_cake_dsv41_mixed()
        v41_route = _select_sm120_v41_route(
            B, H, D, head_dim_v, has_extra, extra_fp4, has_cake=cake_fn is not None
        )
        if v41_route == "cake_dsv41_mixed":
            return _flash_mla_sm120_cake_dsv41_mixed(
                q2,
                kv_u8,
                idx,
                topk_length,
                attn_sink,
                head_dim_v,
                softmax_scale,
                extra_kv_u8,
                extra_idx,
                extra_topk_length,
            )
        return _flash_mla_sm120_v41_paged_fp8(
            q2,
            kv_u8,
            idx,
            topk_length,
            attn_sink,
            head_dim_v,
            softmax_scale,
            extra_kv_u8,
            extra_idx,
            extra_topk_length,
            extra_fp4=extra_fp4,
        )

    # --- V4 (584B) page-split: convert pbs=N kv_cache to pbs=64 view ---
    # Only the SWA pages actually referenced by `idx` are copied (the rest of
    # the persistent dst buffer is left untouched and never read).
    src_pbs = k_cache.shape[1] if k_cache.ndim >= 3 else _PBS_SRC
    kv_64 = (
        _split_kv_pages_to_64(kv_u8, src_pbs, touched_indices=idx)
        if src_pbs != _PBS_DST
        else kv_u8
    )
    extra_kv_64 = extra_kv_u8

    fi_decode_max, supported_heads = _flashinfer_dsv4_decode_capabilities()
    decode_max_tokens = fi_decode_max if fi_decode_max > 0 else SM120_DECODE_MAX_TOKENS
    decode_dsv4 = _get_flashinfer_decode_dsv4()
    prefill_pad_mode = _sm120_mla_prefill_pad_mode()
    # During eager warmup (at any B), pre-allocate the shared 4.4 MiB static pad65
    # buffers in the global pool so subsequent CUDA Graph captures cost 0 B.
    if (
        prefill_pad_mode == "pad65"
        and decode_max_tokens > 0
        and D % 4 == 0
        and (dev.type != "cuda" or not torch.cuda.is_current_stream_capturing())
    ):
        _ensure_pad_buffers(
            dev,
            decode_max_tokens + 1,
            H,
            D,
            q2.dtype,
            idx.shape[-1],
            extra_idx.shape[-1] if has_extra else 0,
        )
    route = _select_sm120_flashinfer_route(
        B,
        H,
        D,
        head_dim_v,
        has_extra,
        decode_max_tokens=decode_max_tokens,
        supported_heads=supported_heads,
        has_decode_dsv4=decode_dsv4 is not None,
        prefill_pad_mode=prefill_pad_mode,
        prefill_pad_min_tokens=_sm120_mla_prefill_pad_min_tokens(),
        enable_2wave_decode=_sm120_mla_2wave_decode_enabled(),
        enable_direct_decode=_sm120_mla_direct_decode_enabled(),
    )

    if route == "prefill_pad65":
        return _flash_mla_sm120_prefill_padded(
            q2,
            kv_64,
            idx,
            topk_length,
            attn_sink,
            head_dim_v,
            softmax_scale,
            extra_kv_64,
            extra_idx,
            extra_topk_length,
            target_tokens=decode_max_tokens + 1,
        )

    if route in ("decode_dsv4", "decode_dsv4_2wave"):
        topk = idx.shape[-1]
        extra_topk = extra_idx.shape[-1] if has_extra else 0
        _BI = 64
        num_splits = (topk + _BI - 1) // _BI + (
            (extra_topk + _BI - 1) // _BI if extra_topk > 0 else 0
        )
        cpb = _sm120_decode_cpb(
            B,
            num_splits,
            is_dual=has_extra,
        )
        return _flash_mla_sm120_decode_dsv4_direct(
            q2,
            kv_64,
            idx,
            topk_length,
            attn_sink,
            head_dim_v,
            softmax_scale,
            extra_kv_64,
            extra_idx,
            extra_topk_length,
            chunks_per_block=cpb,
        )

    output = torch.empty(B, H, head_dim_v, dtype=torch.bfloat16, device=dev)
    out_lse = torch.empty(B, H, dtype=torch.float32, device=dev)

    if route == "paged_attention_decode":
        topk = idx.shape[-1]
        extra_topk = extra_idx.shape[-1] if has_extra else 0
        _BI = 64
        num_splits = (topk + _BI - 1) // _BI + (
            (extra_topk + _BI - 1) // _BI if extra_topk > 0 else 0
        )
        mid_out = torch.empty(
            B, H, num_splits, head_dim_v, dtype=torch.bfloat16, device=dev
        )
        mid_lse = torch.empty(B, H, num_splits, dtype=torch.float32, device=dev)
    else:
        mid_out = None
        mid_lse = None

    _sparse_mla_sm120_paged_attention(
        q2,
        kv_64,
        idx,
        output,
        out_lse,
        softmax_scale,
        d_v=head_dim_v,
        topk_length=topk_length,
        attn_sink=attn_sink,
        extra_kv_cache=extra_kv_64,
        extra_indices=extra_idx,
        extra_topk_length=extra_topk_length,
        mid_out=mid_out,
        mid_lse=mid_lse,
    )

    return (output.unsqueeze(1), None)


def _validate_flashinfer_sparse_mla_backend(
    *,
    model_arch: str,
    device_sm_major: int,
    kv_cache_dtype: torch.dtype,
    prefill_impl: str,
    decode_impl: str,
) -> bool:
    selected = {prefill_impl, decode_impl}
    uses_flashinfer_sparse_mla = "flashinfer_sparse_mla" in selected
    is_glm_sm12_fp8 = (
        model_arch in _GLM_DSA_MODEL_ARCHS
        and device_sm_major == 12
        and kv_cache_dtype == torch.float8_e4m3fn
        and not _is_hip
    )
    if uses_flashinfer_sparse_mla and not is_glm_sm12_fp8:
        raise ValueError(
            "flashinfer_sparse_mla supports only GLM DSA with FP8 KV cache "
            "on NVIDIA SM120/SM121; "
            f"got model_arch={model_arch!r}, sm_major={device_sm_major}, "
            f"kv_cache_dtype={kv_cache_dtype}, prefill_impl={prefill_impl!r}, "
            f"decode_impl={decode_impl!r}."
        )
    if is_glm_sm12_fp8:
        # flashinfer_sparse_mla stays the auto-selected default on this
        # platform; triton_sparse_mla is a validated alternative prefill
        # implementation that the user may select explicitly.
        unsupported = selected - {"flashinfer_sparse_mla", "triton_sparse_mla"}
        if unsupported:
            raise ValueError(
                "GLM DSA with FP8 KV cache on NVIDIA SM120/SM121 supports "
                "only flashinfer_sparse_mla (default) or triton_sparse_mla "
                f"(prefill), but got {sorted(unsupported)}."
            )
    return uses_flashinfer_sparse_mla


def flashinfer_sparse_mla_forward(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    workspace_buffer: torch.Tensor,
    *,
    page_size: int,
    kv_cache_dim: int,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    sm_scale: float,
    skip_softmax_threshold_scale_factor: float | None,
) -> torch.Tensor:
    """Run FlashInfer's SM120 sparse MLA kernel on SGLang's packed DSA cache."""
    from flashinfer.mla import trtllm_batch_decode_with_kv_cache_mla

    topk = indices.shape[1]
    result = trtllm_batch_decode_with_kv_cache_mla(
        query=q.unsqueeze(1),
        kv_cache=kv_cache.view(torch.uint8)
        .view(-1, page_size, kv_cache_dim)
        .unsqueeze(1),
        workspace_buffer=workspace_buffer,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        block_tables=indices.unsqueeze(1),
        seq_lens=seq_lens,
        max_seq_len=topk,
        sparse_mla_top_k=topk,
        bmm1_scale=float(sm_scale),
        bmm2_scale=1.0,
        kv_scale_format="arbitrary_fp32",
        skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
    )
    return result.squeeze(1)
