"""SM120 (Blackwell GeForce / RTX PRO) Triton swap-AB ``tl.dot_scaled`` MXFP8
``wo_a`` batched GEMM with optional fused inverse RoPE and fused downstream
``wo_b`` 128x4 swizzled MXFP8 quantization epilogue.

Replaces the BF16 ``wo_a`` BMM (67.1 MB/layer weights across G=8, R=1024, D=4096),
the standalone ``fused_rope_inplace(..., inverse=True)`` launch, and the
subsequent standalone ``mxfp8_quantize`` for ``wo_b`` with native checkpoint-layout
FP8 E4M3 + UE8M0 weights (34.6 MB/layer, freeing ~1.28 GiB/GPU across 40 layers)
and zero input/output transposes.

Empirical SM120 tile tiers (Phase 4, tuned via #50 silicon sweep):
  - ``T <= 16``:    single-kernel inline inverse-RoPE + quant + swap-AB
                    ``tl.dot_scaled`` + fused epilogue (BM=16, BN=64, BK=128, 128 CTAs)
  - ``17..32``:     single-kernel inline (BM=32, BN=64, BK=128, 128 CTAs)
  - ``33..255``:    group-major fused-RoPE pre-quant + swap-AB (BM=64, BN=64, BK=128, Dual-TMA)
  - ``256..4096``:  prefill compute tier: Dual-TMA (BM=128, BN=64, BK=128, warps=4, stages=3, gm1)
  - ``T > 4096``:   large prefill tier: Dual-TMA (BM=128, BN=128, BK=128, warps=8, stages=2, gm1)
"""

from __future__ import annotations

import os
from typing import Any, Optional, Tuple, Union

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.mxfp8_epilogue import ue8m0_scale

try:
    from triton.tools.tensor_descriptor import TensorDescriptor as _TensorDescriptor
except Exception:
    _TensorDescriptor = None

# Bounded cache of static weight TMA descriptors keyed by (data_ptr, rows, cols, BN, BK)
# so CUDA Graph capture sees static descriptor objects with zero per-step host work.
_TMA_DESC_CACHE: dict[tuple[int, int, int, int, int], Any] = {}
_TMA_CACHE_MAX = 512

# Optional prefill tile override for 1-GPU SM120 silicon sweeps:
#   "128x128x2" (default, 8 warps, 2 stages),
#   "128x64x3"  (4 warps, 3 stages),
#   "64x128x3"  (4 warps, 3 stages).
_PREFILL_TILE_PRESETS: dict[str, tuple[int, int, int, int]] = {
    "128x128x2": (128, 128, 8, 2),
    "128x64x3": (128, 64, 4, 3),
    "64x128x3": (64, 128, 4, 3),
}
# Default prefill L2 supergroup size: 1 = unswizzled (baseline 3D order).
# Note: #276/#279 showed GROUP_M=8 regressed wo_a because 34.6 MB weights already
# fit SM120's 128 MB L2; keep default 1 and allow env/kwarg A/B sweeps (e.g. 4).
_SM120_WOA_GROUP_M = int(os.environ.get("SGLANG_SM120_WOA_GROUP_M", "1"))
_SM120_WOA_PREFILL_TILE = os.environ.get("SGLANG_SM120_WOA_PREFILL_TILE", "").strip()
# Default inline cutoff = 32: live SM120 sweep (#50) showed inline wins +10-12us
# at T<=32, while T=64..128 regresses 2.0-3.8x due to redundant inline quant across
# n_blk (must route T>32 to prequant Dual-TMA).
_SM120_WOA_INLINE_MAX_T = int(os.environ.get("SGLANG_SM120_WOA_INLINE_MAX_T", "32"))
# Warp count for the 512-wide vectorized row prequant kernel:
# 2 warps (64 threads) = 8 elems/thread -> 128-bit BF16 loads, 64-bit FP8 stores,
# 0 shared-memory transpose on tl.split/tl.join, and 2 warp-shuffle reduction steps.
_SM120_WOA_QUANT_WARPS = int(os.environ.get("SGLANG_SM120_WOA_QUANT_WARPS", "2"))


def _has_tma() -> bool:
    return _TensorDescriptor is not None


def _get_weight_tma_descriptor(
    w_fp8_2d: torch.Tensor, bn: int, bk: int
) -> Any:
    key = (int(w_fp8_2d.data_ptr()), int(w_fp8_2d.shape[0]), int(w_fp8_2d.shape[1]), bn, bk)
    desc = _TMA_DESC_CACHE.get(key)
    if desc is None:
        if len(_TMA_DESC_CACHE) >= _TMA_CACHE_MAX:
            _TMA_DESC_CACHE.clear()
        desc = _TensorDescriptor.from_tensor(w_fp8_2d, [bn, bk])
        _TMA_DESC_CACHE[key] = desc
    return desc


def _prepare_freqs_real(
    freqs_cis: Optional[torch.Tensor],
    positions: Optional[torch.Tensor],
    num_tokens: int,
    head_dim: int,
    rope_dim: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], int]:
    """Validate and normalize optional inverse-RoPE tensors to contiguous float32
    ``[max_pos, rope_dim]`` with zero copies when already contiguous."""
    if freqs_cis is None:
        return None, None, 0
    if positions is None:
        raise ValueError("positions must be provided when freqs_cis is set")
    if head_dim <= 0 or head_dim % 128 != 0:
        raise ValueError(f"head_dim must be a positive multiple of 128, got {head_dim}")
    if rope_dim < 0 or rope_dim > 128 or rope_dim % 2 != 0:
        raise ValueError(f"rope_dim must be even and in [0, 128], got {rope_dim}")
    if positions.ndim != 1 or positions.shape[0] != num_tokens:
        raise ValueError(
            f"positions must have shape ({num_tokens},), got {tuple(positions.shape)}"
        )
    if rope_dim == 0:
        return None, None, 0
    if freqs_cis.is_complex():
        freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
    else:
        freqs_real = freqs_cis
    if freqs_real.dtype != torch.float32:
        freqs_real = freqs_real.to(torch.float32)
    if freqs_real.stride(-1) != 1:
        freqs_real = freqs_real.contiguous()
    if freqs_real.ndim != 2 or freqs_real.shape[1] != rope_dim:
        raise ValueError(
            f"freqs_cis flattened shape must be [max_pos, {rope_dim}], got {tuple(freqs_real.shape)}"
        )
    if not positions.is_contiguous():
        positions = positions.contiguous()
    return freqs_real, positions, int(freqs_real.stride(0))


def select_sm120_wo_a_triton_config(
    num_tokens: int,
    o_lora_rank: int,
    head_group_dim: int,
    *,
    tma_available: bool = True,
    prefill_tile: Optional[str] = None,
) -> tuple[str, int, int, int, int, int, bool]:
    """Select ``(mode, BM, BN, BK, num_warps, num_stages, use_tma)`` for SM120 ``wo_a``.

    - ``T <= 16``:    inline (BM=16, BN=64, BK=128, warps=4, stages=3, TMA) -> 128 CTAs @ G=8
    - ``17..32``:     inline (BM=32, BN=64, BK=128, warps=4, stages=3, TMA) -> 128 CTAs @ G=8
    - ``33..255``:    prequant + (BM=64, BN=64, BK=128, warps=4, stages=3, Dual-TMA)
    - ``256..4096``:  prequant + (BM=128, BN=64, BK=128, warps=4, stages=3, Dual-TMA, gm1)
    - ``T > 4096``:   prequant + (BM=128, BN=128, BK=128, warps=8, stages=2, Dual-TMA, gm1)
    """
    bk = 128
    assert head_group_dim % bk == 0 and o_lora_rank % 64 == 0
    inline_max = max(32, _SM120_WOA_INLINE_MAX_T)
    if num_tokens <= 16:
        return ("inline", 16, 64, bk, 4, 3, bool(tma_available))
    if num_tokens <= 32:
        return ("inline", 32, 64, bk, 4, 3, bool(tma_available))
    if num_tokens <= inline_max:
        bn = 128 if o_lora_rank % 128 == 0 else 64
        return ("inline", 32, bn, bk, 4, 3, bool(tma_available))
    if num_tokens <= 255:
        return ("prequant", 64, 64, bk, 4, 3, bool(tma_available))
    preset_name = prefill_tile if prefill_tile is not None else _SM120_WOA_PREFILL_TILE
    if preset_name in _PREFILL_TILE_PRESETS:
        bm, bn_p, nw, ns = _PREFILL_TILE_PRESETS[preset_name]
        bn = bn_p if o_lora_rank % bn_p == 0 else 64
        return ("prequant", bm, bn, bk, nw, ns, bool(tma_available))
    if num_tokens <= 4096:
        return ("prequant", 128, 64, bk, 4, 3, bool(tma_available))
    bn = 128 if o_lora_rank % 128 == 0 else 64
    return ("prequant", 128, bn, bk, 8, 2, bool(tma_available))


@triton.jit
def _apply_inv_rope_1d_128(
    x_f32,
    FREQS_ptr,
    pos_i64,
    stride_f_pos,
    ROPE_DIM: tl.constexpr,
):
    """Apply exact inverse RoPE to the trailing ``ROPE_DIM`` channels of a 128-wide
    float32 slice, rounding rotated outputs through BF16 (matches ``rope.cuh``)."""
    HALF_ROPE: tl.constexpr = ROPE_DIM // 2
    NOPE_PAIRS: tl.constexpr = 64 - HALF_ROPE
    xr, xi = tl.split(tl.reshape(x_f32, (64, 2)))
    p = tl.arange(0, 64)
    is_rope = p >= NOPE_PAIRS
    rp = tl.where(is_rope, p - NOPE_PAIRS, 0)
    f_base = FREQS_ptr + pos_i64 * stride_f_pos
    fr = tl.load(f_base + 2 * rp, mask=is_rope, other=1.0)
    fi = tl.load(f_base + 2 * rp + 1, mask=is_rope, other=0.0)
    rot_r = (xr * fr + xi * fi).to(tl.bfloat16).to(tl.float32)
    rot_i = (xi * fr - xr * fi).to(tl.bfloat16).to(tl.float32)
    out_r = tl.where(is_rope, rot_r, xr)
    out_i = tl.where(is_rope, rot_i, xi)
    return tl.reshape(tl.join(out_r, out_i), (128,))


@triton.jit
def _apply_inv_rope_2d_128(
    x_f32,
    FREQS_ptr,
    pos_i64,
    stride_f_pos,
    rmask,
    BM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
):
    """Apply exact inverse RoPE to the trailing ``ROPE_DIM`` channels of a ``[BM, 128]``
    float32 tile, rounding rotated outputs through BF16 (matches ``rope.cuh``)."""
    HALF_ROPE: tl.constexpr = ROPE_DIM // 2
    NOPE_PAIRS: tl.constexpr = 64 - HALF_ROPE
    xr, xi = tl.split(tl.reshape(x_f32, (BM, 64, 2)))
    p = tl.arange(0, 64)
    is_rope = p >= NOPE_PAIRS
    rp = tl.where(is_rope, p - NOPE_PAIRS, 0)
    f_mask = rmask[:, None] & is_rope[None, :]
    f_base = FREQS_ptr + pos_i64[:, None] * stride_f_pos
    fr = tl.load(f_base + (2 * rp)[None, :], mask=f_mask, other=1.0)
    fi = tl.load(f_base + (2 * rp + 1)[None, :], mask=f_mask, other=0.0)
    rot_r = (xr * fr + xi * fi).to(tl.bfloat16).to(tl.float32)
    rot_i = (xi * fr - xr * fi).to(tl.bfloat16).to(tl.float32)
    out_r = tl.where(is_rope[None, :], rot_r, xr)
    out_i = tl.where(is_rope[None, :], rot_i, xi)
    return tl.reshape(tl.join(out_r, out_i), (BM, 128))


@triton.jit
def _quant_o_token_major_kernel(
    O_ptr,
    Q_ptr,
    S_ptr,
    FREQS_ptr,
    POS_ptr,
    stride_o_t,
    stride_o_g,
    stride_f_pos,
    T,
    T_stride,
    G: tl.constexpr,
    D: tl.constexpr,
    CHUNK_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    APPLY_INV_ROPE: tl.constexpr,
    GROUP_MAJOR_OUT: tl.constexpr,
    GROUP_OUTER: tl.constexpr,
):
    """Vectorized 1-CTA-per-(t, g)-row BF16->MXFP8 quantizer with optional fused
    inverse RoPE on the last ``ROPE_DIM`` channels of each ``CHUNK_DIM`` head.

    Design for SM120 GDDR7 roofline (~1,550+ GB/s, zero smem transpose):
      - ``CHUNK_DIM = HEAD_DIM`` (512 on V4.1) with ``num_warps=2`` (64 threads,
        8 elems/thread) gives 128-bit BF16 loads, 64-bit FP8 stores, and keeps
        ``tl.split``/``tl.join`` strictly in registers (0 B shared memory vs
        512 B smem + byte stores in the 4x128 loop).
      - 1 CTA owns all ``D // CHUNK_DIM`` heads of one ``(t, g)`` row: hoists
        ``pos`` & ``freqs_cis`` loads ONCE across all 8 heads and writes the
        entire 128 B scale cache line contiguously from one CTA (0 L2 RMW).
      - ``GROUP_OUTER=True`` streams consecutive CTAs across ``t`` inside each
        group ``g`` so 4 KB ``Q`` and 128 B ``S`` writes are 100% contiguous
        (eliminating 32 MiB power-of-2 strided write TLB/bank conflicts).
    """
    pid = tl.program_id(0).to(tl.int64)
    if GROUP_MAJOR_OUT:
        if GROUP_OUTER:
            g = pid // T_stride
            t = pid - g * T_stride
            out_row_idx = pid
        else:
            t = pid // G
            g = pid - t * G
            out_row_idx = g * T_stride + t
    else:
        t = pid // G
        g = pid - t * G
        out_row_idx = pid

    q_row_base = Q_ptr + out_row_idx * D
    s_row_base = S_ptr + out_row_idx * (D // 32)

    NUM_CHUNKS: tl.constexpr = D // CHUNK_DIM
    GP: tl.constexpr = CHUNK_DIM // 32
    HALF_CHUNK: tl.constexpr = CHUNK_DIM // 2
    NOPE_PAIRS: tl.constexpr = HALF_CHUNK - (ROPE_DIM // 2)
    offs = tl.arange(0, CHUNK_DIM)
    g_offs = tl.arange(0, GP)

    if t < T:
        in_row_base = O_ptr + t * stride_o_t + g * stride_o_g
        if APPLY_INV_ROPE:
            pos_i64 = tl.load(POS_ptr + t, eviction_policy="evict_last").to(tl.int64)
            p = tl.arange(0, HALF_CHUNK)
            is_rope = p >= NOPE_PAIRS
            rp = tl.where(is_rope, p - NOPE_PAIRS, 0)
            f_base = FREQS_ptr + pos_i64 * stride_f_pos
            fr = tl.load(
                f_base + 2 * rp, mask=is_rope, other=1.0, eviction_policy="evict_last"
            )
            fi = tl.load(
                f_base + 2 * rp + 1, mask=is_rope, other=0.0, eviction_policy="evict_last"
            )
            for h in range(0, NUM_CHUNKS):
                d0 = h * CHUNK_DIM
                x = tl.load(
                    in_row_base + d0 + offs, eviction_policy="evict_first"
                ).to(tl.float32)
                xr, xi = tl.split(tl.reshape(x, (HALF_CHUNK, 2)))
                rot_r = (xr * fr + xi * fi).to(tl.bfloat16).to(tl.float32)
                rot_i = (xi * fr - xr * fi).to(tl.bfloat16).to(tl.float32)
                out_r = tl.where(is_rope, rot_r, xr)
                out_i = tl.where(is_rope, rot_i, xi)
                x = tl.reshape(tl.join(out_r, out_i), (CHUNK_DIM,))
                xg = tl.reshape(x, (GP, 32))
                amax = tl.max(tl.abs(xg), axis=1)
                sf, inv = ue8m0_scale(amax)
                q = tl.minimum(tl.maximum(xg * inv[:, None], -448.0), 448.0).to(
                    tl.float8e4nv
                )
                tl.store(q_row_base + d0 + offs, tl.reshape(q, (CHUNK_DIM,)))
                tl.store(s_row_base + h * GP + g_offs, sf.to(tl.uint8))
        else:
            for h in range(0, NUM_CHUNKS):
                d0 = h * CHUNK_DIM
                x = tl.load(
                    in_row_base + d0 + offs, eviction_policy="evict_first"
                ).to(tl.float32)
                xg = tl.reshape(x, (GP, 32))
                amax = tl.max(tl.abs(xg), axis=1)
                sf, inv = ue8m0_scale(amax)
                q = tl.minimum(tl.maximum(xg * inv[:, None], -448.0), 448.0).to(
                    tl.float8e4nv
                )
                tl.store(q_row_base + d0 + offs, tl.reshape(q, (CHUNK_DIM,)))
                tl.store(s_row_base + h * GP + g_offs, sf.to(tl.uint8))
    else:
        zero_q = tl.zeros((CHUNK_DIM,), dtype=tl.float32).to(tl.float8e4nv)
        zero_s = tl.zeros((GP,), dtype=tl.uint8)
        for h in range(0, NUM_CHUNKS):
            d0 = h * CHUNK_DIM
            tl.store(q_row_base + d0 + offs, zero_q)
            tl.store(s_row_base + h * GP + g_offs, zero_s)


@triton.jit
def _quant_o_strided_head_kernel(
    O_ptr,
    Q_ptr,
    S_ptr,
    FREQS_ptr,
    POS_ptr,
    stride_o_t,
    stride_o_g,
    stride_f_pos,
    T,
    T_stride,
    G: tl.constexpr,
    D: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    APPLY_INV_ROPE: tl.constexpr,
    GROUP_MAJOR_OUT: tl.constexpr,
):
    """Fallback prequant kernel for non-power-of-2 ``HEAD_DIM`` multiples of 128."""
    pid = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    if GROUP_MAJOR_OUT:
        g = pid // T_stride
        t = pid - g * T_stride
        out_row_idx = pid
    else:
        t = pid // G
        g = pid - t * G
        out_row_idx = pid
    q_row_base = Q_ptr + out_row_idx * D
    s_row_base = S_ptr + out_row_idx * (D // 32)

    CHUNKS_PER_HEAD: tl.constexpr = HEAD_DIM // 128
    head_d0 = h_blk * HEAD_DIM
    offs128 = tl.arange(0, 128)
    g4 = tl.arange(0, 4)

    if t < T:
        in_row_base = O_ptr + t * stride_o_t + g * stride_o_g
        for c in tl.static_range(0, CHUNKS_PER_HEAD):
            d0 = head_d0 + c * 128
            x = tl.load(
                in_row_base + d0 + offs128, eviction_policy="evict_first"
            ).to(tl.float32)
            if APPLY_INV_ROPE and (c == CHUNKS_PER_HEAD - 1):
                pos_i64 = tl.load(POS_ptr + t, eviction_policy="evict_last").to(
                    tl.int64
                )
                x = _apply_inv_rope_1d_128(
                    x, FREQS_ptr, pos_i64, stride_f_pos, ROPE_DIM
                )
            x4 = tl.reshape(x, (4, 32))
            amax = tl.max(tl.abs(x4), axis=1)
            sf, inv = ue8m0_scale(amax)
            q = tl.minimum(tl.maximum(x4 * inv[:, None], -448.0), 448.0).to(
                tl.float8e4nv
            )
            tl.store(q_row_base + d0 + offs128, tl.reshape(q, (128,)))
            tl.store(s_row_base + (d0 // 32) + g4, sf.to(tl.uint8))
    else:
        zero_q = tl.zeros((128,), dtype=tl.float32).to(tl.float8e4nv)
        zero_s = tl.zeros((4,), dtype=tl.uint8)
        for c in tl.static_range(0, CHUNKS_PER_HEAD):
            d0 = head_d0 + c * 128
            tl.store(q_row_base + d0 + offs128, zero_q)
            tl.store(s_row_base + (d0 // 32) + g4, zero_s)


def _quant_o_prequant(
    o: torch.Tensor,
    *,
    group_major: bool = True,
    t_pad_m: Optional[int] = None,
    freqs_real: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
    stride_f_pos: int = 0,
    head_dim: int = 512,
    rope_dim: int = 64,
    group_outer: bool = True,
    num_warps: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    T, G, D = o.shape
    t_stride = t_pad_m if (group_major and t_pad_m is not None) else T
    if group_major:
        q = torch.empty((G, t_stride, D), dtype=torch.float8_e4m3fn, device=o.device)
        s = torch.empty((G, t_stride, D // 32), dtype=torch.uint8, device=o.device)
    else:
        q = torch.empty((T, G, D), dtype=torch.float8_e4m3fn, device=o.device)
        s = torch.empty((T, G, D // 32), dtype=torch.uint8, device=o.device)
    apply_inv_rope = freqs_real is not None and rope_dim > 0
    if apply_inv_rope:
        assert D % head_dim == 0, f"D={D} must be divisible by head_dim={head_dim} for fused RoPE"
        chunk_dim = head_dim
    else:
        chunk_dim = 512 if (D % 512 == 0) else (256 if (D % 256 == 0) else 128)
    grid_rows = t_stride if group_major else T
    is_pow2_chunk = chunk_dim > 0 and (chunk_dim & (chunk_dim - 1)) == 0
    if is_pow2_chunk:
        eff_warps = _SM120_WOA_QUANT_WARPS if num_warps is None else int(num_warps)
        if chunk_dim < 256:
            eff_warps = min(eff_warps, 1)
        elif chunk_dim < 512:
            eff_warps = min(eff_warps, 2)
        eff_warps = max(1, eff_warps)
        _quant_o_token_major_kernel[(grid_rows * G,)](
            o,
            q,
            s,
            freqs_real if apply_inv_rope else o,
            positions if apply_inv_rope else o,
            o.stride(0),
            o.stride(1),
            stride_f_pos,
            T,
            t_stride,
            G,
            D,
            chunk_dim,
            rope_dim if apply_inv_rope else 0,
            apply_inv_rope,
            group_major,
            group_outer,
            num_warps=eff_warps,
        )
    else:
        _quant_o_strided_head_kernel[(grid_rows * G, D // chunk_dim)](
            o,
            q,
            s,
            freqs_real if apply_inv_rope else o,
            positions if apply_inv_rope else o,
            o.stride(0),
            o.stride(1),
            stride_f_pos,
            T,
            t_stride,
            G,
            D,
            chunk_dim,
            rope_dim if apply_inv_rope else 0,
            apply_inv_rope,
            group_major,
            num_warps=1,
        )
    return q, s, t_stride


@triton.jit
def _swizzle_mn(pid, num_m_blks, num_n_blks, GROUP_M: tl.constexpr):
    """L2-friendly 2D tile swizzle (GROUP_M <= 1 preserves baseline M-fastest order)."""
    if GROUP_M <= 1:
        m_blk = pid % num_m_blks
        n_blk = pid // num_m_blks
        return m_blk, n_blk
    num_pid_in_group = GROUP_M * num_n_blks
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_m_blks - first_pid_m, GROUP_M)
    rem = pid - group_id * num_pid_in_group
    m_blk = first_pid_m + (rem % group_size_m)
    n_blk = rem // group_size_m
    return m_blk, n_blk


@triton.jit
def _store_fused_wob_mxfp8_epilogue(
    acc,
    YQ_ptr,
    YS_ptr,
    rows,
    rmask,
    cols,
    m_blk,
    num_m_blks,
    n_blk,
    g,
    T,
    G: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """Round GEMM accumulator via BF16 -> quantize to MXFP8 E4M3 + FlashInfer
    128x4 swizzled UE8M0 scales, and zero padding scale rows [T, T_pad) in-kernel."""
    GP_N: tl.constexpr = BN // 32
    TOTAL_K: tl.constexpr = G * R
    TOTAL_GROUPS: tl.constexpr = TOTAL_K // 32
    TILE_ROW_STRIDE: tl.constexpr = ((TOTAL_GROUPS + 3) // 4) * 512

    y_bf16_f32 = tl.trans(acc).to(tl.bfloat16).to(tl.float32).reshape((BM, GP_N, 32))
    amax = tl.max(tl.abs(y_bf16_f32), axis=2)
    sf, inv = ue8m0_scale(amax)
    yq = tl.minimum(tl.maximum(y_bf16_f32 * inv[:, :, None], -448.0), 448.0).to(
        tl.float8e4nv
    ).reshape((BM, BN))

    tl.store(
        YQ_ptr + rows[:, None] * TOTAL_K + (g * R + cols)[None, :],
        yq,
        mask=rmask[:, None],
    )

    grp_ids = g * (R // 32) + n_blk * GP_N + tl.arange(0, GP_N).to(tl.int64)
    r64 = rows[:, None]
    g64 = grp_ids[None, :]
    tile = (r64 // 128) * TILE_ROW_STRIDE
    off = tile + (g64 // 4) * 512 + ((r64 % 32) * 4 + ((r64 // 32) % 4)) * 4 + (g64 % 4)
    tl.store(YS_ptr + off, sf.to(tl.uint8), mask=rmask[:, None])

    # Zero trailing padding rows [T, T_pad) in the swizzled scale buffer with
    # zero extra memset kernel launch (each (n_blk, g) owns disjoint columns).
    if m_blk == num_m_blks - 1:
        t_pad = ((T + 127) // 128) * 128
        zero_sf = tl.zeros((BM, GP_N), dtype=tl.uint8)
        for pad_iter in tl.static_range(0, 128 // BM):
            pr = (m_blk + pad_iter) * BM + tl.arange(0, BM).to(tl.int64)
            pmask = (pr >= T) & (pr < t_pad)
            pr64 = pr[:, None]
            ptile = (pr64 // 128) * TILE_ROW_STRIDE
            poff = (
                ptile
                + (g64 // 4) * 512
                + ((pr64 % 32) * 4 + ((pr64 // 32) % 4)) * 4
                + (g64 % 4)
            )
            tl.store(YS_ptr + poff, zero_sf, mask=pmask[:, None])


@triton.jit
def _wo_a_mxfp8_swapab_prequant_kernel(
    XQ_ptr,
    XS_ptr,
    WQ_ptr,
    WS_ptr,
    YQ_ptr,
    YS_ptr,
    T,
    T_stride,
    num_m_blks,
    num_n_blks,
    G: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    USE_W_TMA: tl.constexpr,
    USE_X_TMA: tl.constexpr,
    FUSE_MXFP8_QUANT: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Group-major prequant swap-AB MXFP8 ``wo_a`` kernel with Dual-TMA (W + X) and
    L2 supergroup tile swizzle."""
    pid_mn = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    m_blk, n_blk = _swizzle_mn(pid_mn, num_m_blks, num_n_blks, GROUP_M)

    row0 = m_blk * BM
    rows = row0 + tl.arange(0, BM).to(tl.int64)
    rmask = rows < T
    col0 = n_blk * BN
    cols = col0 + tl.arange(0, BN).to(tl.int64)

    acc = tl.zeros((BN, BM), dtype=tl.float32)
    stride_w_g: tl.constexpr = R * D
    stride_ws_g: tl.constexpr = R * (D // 32)
    D32: tl.constexpr = D // 32
    BK32: tl.constexpr = BK // 32
    x_g_row0 = g * T_stride + row0

    for k0 in range(0, D, BK):
        k_offs = k0 + tl.arange(0, BK)
        s_offs = (k0 // 32) + tl.arange(0, BK32)

        if USE_W_TMA:
            w = WQ_ptr.load([(g * R + col0).to(tl.int32), k0])
        else:
            w = tl.load(WQ_ptr + g * stride_w_g + cols[:, None] * D + k_offs[None, :])
        ws = tl.load(WS_ptr + g * stride_ws_g + cols[:, None] * D32 + s_offs[None, :])

        if USE_X_TMA:
            x = XQ_ptr.load([x_g_row0.to(tl.int32), k0])
        else:
            x = tl.load(
                XQ_ptr + (g * T_stride + rows)[:, None] * D + k_offs[None, :],
                mask=rmask[:, None],
                other=0.0,
            )
        xs = tl.load(
            XS_ptr + (g * T_stride + rows)[:, None] * D32 + s_offs[None, :],
            mask=rmask[:, None],
            other=0,
        )
        acc = tl.dot_scaled(w, ws, "e4m3", tl.trans(x), xs, "e4m3", acc)

    if FUSE_MXFP8_QUANT:
        _store_fused_wob_mxfp8_epilogue(
            acc, YQ_ptr, YS_ptr, rows, rmask, cols, m_blk, num_m_blks, n_blk, g, T, G, R, BM, BN
        )
    else:
        out_tile = tl.trans(acc).to(tl.bfloat16)
        tl.store(
            YQ_ptr + rows[:, None] * (G * R) + g * R + cols[None, :],
            out_tile,
            mask=rmask[:, None],
        )


@triton.jit
def _wo_a_mxfp8_inline_quant_fused_wob_kernel(
    O_ptr,
    WQ_ptr,
    WS_ptr,
    YQ_ptr,
    YS_ptr,
    FREQS_ptr,
    POS_ptr,
    stride_o_t,
    stride_o_g,
    stride_f_pos,
    T,
    num_m_blks,
    G: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    USE_TMA: tl.constexpr,
    FUSE_MXFP8_QUANT: tl.constexpr,
    APPLY_INV_ROPE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
):
    m_blk = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    g = tl.program_id(2).to(tl.int64)

    rows = m_blk * BM + tl.arange(0, BM).to(tl.int64)
    rmask = rows < T
    cols = n_blk * BN + tl.arange(0, BN).to(tl.int64)
    col0 = n_blk * BN

    acc = tl.zeros((BN, BM), dtype=tl.float32)
    stride_w_g: tl.constexpr = R * D
    stride_ws_g: tl.constexpr = R * (D // 32)
    D32: tl.constexpr = D // 32
    BK32: tl.constexpr = BK // 32

    for k0 in range(0, D, BK):
        k_offs = k0 + tl.arange(0, BK)
        s_offs = (k0 // 32) + tl.arange(0, BK32)

        if USE_TMA:
            w = WQ_ptr.load([(g * R + col0).to(tl.int32), k0])
        else:
            w = tl.load(WQ_ptr + g * stride_w_g + cols[:, None] * D + k_offs[None, :])
        ws = tl.load(WS_ptr + g * stride_ws_g + cols[:, None] * D32 + s_offs[None, :])

        x_raw = tl.load(
            O_ptr + rows[:, None] * stride_o_t + g * stride_o_g + k_offs[None, :],
            mask=rmask[:, None],
            other=0.0,
        ).to(tl.float32)

        if APPLY_INV_ROPE:
            if (k0 % HEAD_DIM) == (HEAD_DIM - BK):
                pos_i64 = tl.load(POS_ptr + rows, mask=rmask, other=0).to(tl.int64)
                x_raw = _apply_inv_rope_2d_128(
                    x_raw, FREQS_ptr, pos_i64, stride_f_pos, rmask, BM, ROPE_DIM
                )

        x_bf = tl.reshape(x_raw, (BM, BK32, 32))
        x_amax = tl.max(tl.abs(x_bf), axis=2)
        xs_i32, x_inv = ue8m0_scale(x_amax)
        xq = (
            tl.minimum(tl.maximum(x_bf * x_inv[:, :, None], -448.0), 448.0)
            .to(tl.float8e4nv)
            .reshape((BM, BK))
        )
        xs = xs_i32.to(tl.uint8)

        acc = tl.dot_scaled(w, ws, "e4m3", tl.trans(xq), xs, "e4m3", acc)

    if FUSE_MXFP8_QUANT:
        _store_fused_wob_mxfp8_epilogue(
            acc, YQ_ptr, YS_ptr, rows, rmask, cols, m_blk, num_m_blks, n_blk, g, T, G, R, BM, BN
        )
    else:
        out_tile = tl.trans(acc).to(tl.bfloat16)
        tl.store(
            YQ_ptr + rows[:, None] * (G * R) + g * R + cols[None, :],
            out_tile,
            mask=rmask[:, None],
        )


def sm120_wo_a_mxfp8_triton(
    o: torch.Tensor,
    w_fp8: torch.Tensor,
    w_sf_u8: torch.Tensor,
    num_groups: int,
    o_lora_rank: int,
    *,
    fuse_mxfp8_quant: bool = False,
    freqs_cis: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
    head_dim: int = 512,
    rope_dim: int = 64,
    prefill_tile: Optional[str] = None,
    group_m: Optional[int] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Compute ``einsum('tgd,grd->tgr', o, w)`` on SM120 via Triton ``tl.dot_scaled``.

    Parameters
    ----------
    o : torch.Tensor
        ``[T, G, D]`` BF16 attention output (arbitrary ``stride(0)``, ``stride(1)``).
    w_fp8 : torch.Tensor
        ``[G * R, D]`` (or ``[G, R, D]``) contiguous ``float8_e4m3fn`` weight.
    w_sf_u8 : torch.Tensor
        ``[G, R, D // 32]`` contiguous ``uint8`` UE8M0 weight block scales.
    fuse_mxfp8_quant : bool
        When True, returns ``(q_out, sf_swizzled_1d)`` directly in FlashInfer's
        ``128x4`` swizzled MXFP8 layout for ``wo_b`` (eliminating ``wo_b``'s
        standalone ``mxfp8_quantize`` launch). When False, returns ``[T, G, R]``
        contiguous BF16.
    freqs_cis : Optional[torch.Tensor]
        Optional rotary table ``[max_pos, rope_dim // 2]`` complex64 or
        ``[max_pos, rope_dim]`` float32. When provided with ``positions``,
        applies bit-exact inverse RoPE to the last ``rope_dim`` channels of each
        ``head_dim``-wide head on the fly (without mutating ``o`` in place).
    positions : Optional[torch.Tensor]
        ``[T]`` int32 or int64 token positions into ``freqs_cis``.
    head_dim : int
        Attention head width (default 512; must divide ``D`` and be a multiple of 128).
    rope_dim : int
        Trailing rotary channel count per head (default 64; even and ``<= 128``).
    prefill_tile : Optional[str]
        Optional preset name (``"128x128x2"``, ``"128x64x3"``, ``"64x128x3"``)
        overriding the ``T >= 256`` prefill tile shape for benchmarking.
    """
    T, G, D = o.shape
    assert G == num_groups, f"Expected {num_groups} groups, got {G}"
    assert o.dtype == torch.bfloat16, f"Expected bfloat16 activation, got {o.dtype}"
    assert w_fp8.dtype == torch.float8_e4m3fn, f"Expected float8_e4m3fn weight, got {w_fp8.dtype}"
    assert w_sf_u8.dtype == torch.uint8, f"Expected uint8 UE8M0 weight scale, got {w_sf_u8.dtype}"
    if T == 0:
        if fuse_mxfp8_quant:
            return (
                torch.empty((0, G * o_lora_rank), dtype=torch.float8_e4m3fn, device=o.device),
                torch.empty((0,), dtype=torch.uint8, device=o.device),
            )
        return o.new_empty((0, G, o_lora_rank))
    if o.stride(2) != 1:
        o = o.contiguous()

    freqs_real, pos_contig, stride_f_pos = _prepare_freqs_real(
        freqs_cis, positions, T, head_dim, rope_dim
    )
    apply_inv_rope = freqs_real is not None

    w_2d = w_fp8.view(G * o_lora_rank, D)
    assert w_2d.is_contiguous() and w_sf_u8.is_contiguous()

    tma_ok = _has_tma() and (w_2d.data_ptr() % 16 == 0)
    mode, bm, bn, bk, nw, ns, use_w_tma = select_sm120_wo_a_triton_config(
        T, o_lora_rank, D, tma_available=tma_ok, prefill_tile=prefill_tile
    )
    if apply_inv_rope:
        assert D % head_dim == 0, f"D={D} must be divisible by head_dim={head_dim} for fused RoPE"

    w_arg = _get_weight_tma_descriptor(w_2d, bn, bk) if use_w_tma else w_2d
    num_m_blks = triton.cdiv(T, bm)
    num_n_blks = o_lora_rank // bn

    if fuse_mxfp8_quant:
        t_pad = ((T + 127) // 128) * 128
        total_k = G * o_lora_rank
        total_groups = total_k // 32
        groups_pad = ((total_groups + 3) // 4) * 4
        yq = torch.empty((T, total_k), dtype=torch.float8_e4m3fn, device=o.device)
        if groups_pad == total_groups:
            ys = torch.empty((t_pad * groups_pad,), dtype=torch.uint8, device=o.device)
        else:
            ys = torch.zeros((t_pad * groups_pad,), dtype=torch.uint8, device=o.device)
    else:
        yq = torch.empty((T, G, o_lora_rank), dtype=torch.bfloat16, device=o.device)
        ys = yq  # unused placeholder when FUSE_MXFP8_QUANT=False

    if mode == "inline":
        grid = (num_m_blks, num_n_blks, G)
        _wo_a_mxfp8_inline_quant_fused_wob_kernel[grid](
            o,
            w_arg,
            w_sf_u8,
            yq,
            ys,
            freqs_real if apply_inv_rope else o,
            pos_contig if apply_inv_rope else o,
            o.stride(0),
            o.stride(1),
            stride_f_pos,
            T,
            num_m_blks,
            G,
            o_lora_rank,
            D,
            bm,
            bn,
            bk,
            use_w_tma,
            fuse_mxfp8_quant,
            apply_inv_rope,
            head_dim,
            rope_dim if apply_inv_rope else 0,
            num_warps=nw,
            num_stages=ns,
        )
    else:
        t_pad_m = num_m_blks * bm
        xq, xs, t_stride = _quant_o_prequant(
            o,
            group_major=True,
            t_pad_m=t_pad_m,
            freqs_real=freqs_real,
            positions=pos_contig,
            stride_f_pos=stride_f_pos,
            head_dim=head_dim,
            rope_dim=rope_dim if apply_inv_rope else 0,
        )
        xq_2d = xq.view(G * t_stride, D)
        use_x_tma = _has_tma() and (xq_2d.data_ptr() % 16 == 0)
        x_arg = _TensorDescriptor.from_tensor(xq_2d, [bm, bk]) if use_x_tma else xq_2d
        eff_group_m = max(1, _SM120_WOA_GROUP_M if group_m is None else int(group_m))
        grid_2d = (num_m_blks * num_n_blks, G)
        _wo_a_mxfp8_swapab_prequant_kernel[grid_2d](
            x_arg,
            xs,
            w_arg,
            w_sf_u8,
            yq,
            ys,
            T,
            t_stride,
            num_m_blks,
            num_n_blks,
            G,
            o_lora_rank,
            D,
            bm,
            bn,
            bk,
            use_w_tma,
            use_x_tma,
            fuse_mxfp8_quant,
            eff_group_m,
            num_warps=nw,
            num_stages=ns,
        )

    return (yq, ys) if fuse_mxfp8_quant else yq
