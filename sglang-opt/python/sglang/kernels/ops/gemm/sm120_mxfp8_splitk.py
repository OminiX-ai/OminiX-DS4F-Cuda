"""SM120 (Blackwell RTX PRO 6000 / RTX 5090) Skinny-M Split-K MXFP8 Dense GEMM.

Targets decode skinny-(M, N) dense MXFP8 projections (default ``M <= 32``,
``N <= 5120``, with wide-K ``wo_b`` ``N >= 5120, K >= 8192`` capped at ``M <= 16``,
covering DeepSeek-V4.1 ``wqkv_a`` N=1792/K=5120, ``indexer.wq_b`` N=4096/K=1280,
``se.gate_up`` N=4608/K=5120, ``se.down`` N=5120/K=2304, ``wo_b`` N=5120/K=8192)
where FlashInfer's non-split-K ``b12xDenseGemmKernel`` launches only 28–80 CTAs
(15%–43% of SM120's 188 SMs) and stalls at ~850–960 GB/s (~50% GDDR7 peak).

Design:
  - Swap-AB Triton ``tl.dot_scaled`` (``[BN, BK] @ [BK, BM]``) emitting native
    SM120 ``mma.sync.aligned.kind::mxf8f6f4.block_scale`` instructions.
  - Reads FlashInfer's 128x4 swizzled UE8M0 weight scales DIRECTLY in place
    (zero extra weight VRAM copy!).
  - Supports BOTH:
      1. BF16 activation input (``input_scale=None``): inline MXFP8 quantization
         inside the GEMM loop (eliminates standalone ``mxfp8_quantize`` launch!).
      2. Pre-quantized ``Mxfp8SwizzledInput`` (``input_scale != None``): reads
         128x4 swizzled UE8M0 activation scales directly.
  - Deterministic fixed-order FP32 split-K reduction (100% bit-exact across CUDA
    Graph replays; single-pass with zero scratch when ``split_k == 1``).
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.mxfp8_epilogue import ue8m0_scale

try:
    from triton.tools.tensor_descriptor import TensorDescriptor as _TensorDescriptor
except Exception:
    _TensorDescriptor = None

# Static weight TMA descriptor cache keyed by (data_ptr, N, K, BN, BK).
_SPLITK_TMA_CACHE: dict[tuple[int, int, int, int, int], Any] = {}
_SPLITK_TMA_CACHE_MAX = 512
_SM_COUNT_CACHE: dict[int, int] = {}

_DEFAULT_SM_COUNT = 188
_DEFAULT_MAX_SKINNY_M = 32
_DEFAULT_SKINNY_N_MAX_M = 80
_DEFAULT_SKINNY_N_MAX_N = 2048
_DEFAULT_WIDE_K_MAX_M = 16
_MAX_SKINNY_M = 128
_MAX_SKINNY_N = 5120


def _get_cached_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else -1
    sm_cnt = _SM_COUNT_CACHE.get(idx)
    if sm_cnt is None:
        try:
            sm_cnt = int(torch.cuda.get_device_properties(device).multi_processor_count)
        except Exception:
            sm_cnt = _DEFAULT_SM_COUNT
        _SM_COUNT_CACHE[idx] = sm_cnt
    return sm_cnt


def _has_tma() -> bool:
    return _TensorDescriptor is not None


def _get_weight_tma_descriptor(w_2d: torch.Tensor, bn: int, bk: int) -> Any:
    key = (int(w_2d.data_ptr()), int(w_2d.shape[0]), int(w_2d.shape[1]), bn, bk)
    desc = _SPLITK_TMA_CACHE.get(key)
    if desc is None:
        if len(_SPLITK_TMA_CACHE) >= _SPLITK_TMA_CACHE_MAX:
            _SPLITK_TMA_CACHE.clear()
        desc = _TensorDescriptor.from_tensor(w_2d, [bn, bk])
        _SPLITK_TMA_CACHE[key] = desc
    return desc


def select_sm120_mxfp8_splitk_config(
    m: int,
    n: int,
    k: int,
    *,
    num_sms: int = _DEFAULT_SM_COUNT,
    bn: int = 64,
    bk: int = 128,
    split_k_override: Optional[int] = None,
) -> tuple[int, int, int, int, int, int]:
    """Return ``(BM, BN, BK, SPLIT_K, num_warps, num_stages)`` saturating ``num_sms``.

    Caps ``BM <= 32`` and tiles ``M > 32`` across a 3D ``(num_m_blks, N//BN, sk)``
    grid so ``M=40..80`` avoids ``BM=64`` register spilling while sharing weights in L2.
    """
    assert n % bn == 0 and k % bk == 0
    bm = 16 if m <= 16 else 32

    num_m_blks = (m + bm - 1) // bm if m > 0 else 1
    num_n_blks = n // bn
    base_ctas = num_m_blks * num_n_blks
    k_tiles = k // bk
    if split_k_override is not None:
        sk = max(1, min(int(split_k_override), k_tiles))
    else:
        target_ctas = int(num_sms * 0.95)
        sk = 1
        for cand in (1, 2, 3, 4, 5, 6, 8, 10):
            if cand > k_tiles // 2 and cand > 1:
                break
            sk = cand
            if base_ctas * cand >= target_ctas:
                break
    num_warps = 4
    num_stages = 3
    return (bm, bn, bk, sk, num_warps, num_stages)


def can_use_sm120_mxfp8_splitk(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    input_scale: Optional[torch.Tensor] = None,
    max_m: int = _DEFAULT_MAX_SKINNY_M,
    max_n: int = _MAX_SKINNY_N,
    wide_k_max_m: int = _DEFAULT_WIDE_K_MAX_M,
    skinny_n_max_m: Optional[int] = _DEFAULT_SKINNY_N_MAX_M,
    skinny_n_max_n: int = _DEFAULT_SKINNY_N_MAX_N,
) -> bool:
    """Whether ``(x, weight, weight_scale)`` satisfies the SM120 split-K contract."""
    if x.ndim != 2 or weight.ndim != 2:
        return False
    m, k = x.shape
    n, wk = weight.shape
    eff_max_m = max_m
    if skinny_n_max_m is not None and n <= skinny_n_max_n:
        eff_max_m = max(eff_max_m, skinny_n_max_m)
    eff_max_m = min(eff_max_m, _MAX_SKINNY_M)
    if n >= 5120 and k >= 8192:
        eff_max_m = min(eff_max_m, wide_k_max_m)
    if m <= 0 or m > eff_max_m or n <= 0 or n > max_n or k != wk:
        return False
    if n % 64 != 0 or k % 128 != 0 or k < 256:
        return False
    if weight.dtype != torch.float8_e4m3fn or not weight.is_contiguous():
        return False
    if input_scale is None:
        if x.dtype != torch.bfloat16 or x.stride(-1) != 1:
            return False
    else:
        if (
            x.dtype != torch.float8_e4m3fn
            or not x.is_contiguous()
            or not input_scale.is_contiguous()
            or input_scale.element_size() != 1
        ):
            return False
        m_pad = ((m + 127) // 128) * 128
        if input_scale.numel() < m_pad * (k // 32):
            return False
    n_pad = ((n + 127) // 128) * 128
    if (
        not weight_scale.is_contiguous()
        or weight_scale.element_size() != 1
        or weight_scale.numel() < n_pad * (k // 32)
    ):
        return False
    return True


@triton.jit
def _swizzled_128x4_offset(rows, k_blk, n_col_blocks):
    """Byte offset into FlashInfer 128x4 swizzled UE8M0 scale table for
    ``rows[:, None]`` and the 4 consecutive scale groups in ``k_blk`` (``BK=128``)."""
    tile = (rows // 128) * n_col_blocks + k_blk
    g4 = tl.arange(0, 4).to(tl.int64)
    return (
        tile[:, None] * 512
        + (rows % 32)[:, None] * 16
        + ((rows % 128) // 32)[:, None] * 4
        + g4[None, :]
    )


@triton.jit
def _mxfp8_splitk_gemm_kernel(
    X_ptr,
    XS_ptr,
    W_ptr,
    WS_ptr,
    OUT_ptr,
    BIAS_ptr,
    stride_x_m,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    USE_TMA: tl.constexpr,
    INLINE_QUANT_X: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    OUT_IS_FP16: tl.constexpr,
):
    m_blk = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    sk_id = tl.program_id(2).to(tl.int64)

    col0 = n_blk * BN
    cols = col0 + tl.arange(0, BN).to(tl.int64)
    rows = m_blk * BM + tl.arange(0, BM).to(tl.int64)
    rmask = rows < M

    K_TILES: tl.constexpr = K // BK
    N_COL_BLOCKS: tl.constexpr = K // 128
    BK32: tl.constexpr = BK // 32

    tile_start = (sk_id * K_TILES) // SPLIT_K
    tile_end = ((sk_id + 1) * K_TILES) // SPLIT_K

    acc = tl.zeros((BN, BM), dtype=tl.float32)

    for kt in range(tile_start, tile_end):
        k0 = kt * BK
        k_offs = k0 + tl.arange(0, BK)

        if USE_TMA:
            w = W_ptr.load([col0.to(tl.int32), k0.to(tl.int32)])
        else:
            w = tl.load(W_ptr + cols[:, None] * K + k_offs[None, :])

        ws = tl.load(WS_ptr + _swizzled_128x4_offset(cols, kt, N_COL_BLOCKS))

        if INLINE_QUANT_X:
            x_bf = (
                tl.load(
                    X_ptr + rows[:, None] * stride_x_m + k_offs[None, :],
                    mask=rmask[:, None],
                    other=0.0,
                )
                .to(tl.float32)
                .reshape((BM, BK32, 32))
            )
            x_amax = tl.max(tl.abs(x_bf), axis=2)
            xs_i32, x_inv = ue8m0_scale(x_amax)
            xq = (
                tl.minimum(tl.maximum(x_bf * x_inv[:, :, None], -448.0), 448.0)
                .to(tl.float8e4nv)
                .reshape((BM, BK))
            )
            xs = xs_i32.to(tl.uint8)
        else:
            xq = tl.load(
                X_ptr + rows[:, None] * stride_x_m + k_offs[None, :],
                mask=rmask[:, None],
                other=0.0,
            )
            xs = tl.load(
                XS_ptr + _swizzled_128x4_offset(rows, kt, N_COL_BLOCKS),
                mask=rmask[:, None],
                other=0,
            )

        acc = tl.dot_scaled(w, ws, "e4m3", tl.trans(xq), xs, "e4m3", acc)

    out_tile = tl.trans(acc)  # [BM, BN] fp32
    if SPLIT_K == 1:
        if HAS_BIAS:
            b = tl.load(BIAS_ptr + cols).to(tl.float32)
            out_tile = out_tile + b[None, :]
        cast_tile = out_tile.to(tl.float16) if OUT_IS_FP16 else out_tile.to(tl.bfloat16)
        tl.store(
            OUT_ptr + rows[:, None] * N + cols[None, :],
            cast_tile,
            mask=rmask[:, None],
        )
    else:
        base_sk = sk_id * (M * N)
        tl.store(
            OUT_ptr + base_sk + rows[:, None] * N + cols[None, :],
            out_tile,
            mask=rmask[:, None],
        )


@triton.jit
def _mxfp8_splitk_reduce_kernel(
    PARTIAL_ptr,
    OUT_ptr,
    BIAS_ptr,
    M,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    OUT_IS_FP16: tl.constexpr,
):
    """Fixed-order FP32 reduction across ``SPLIT_K`` slices (100% deterministic)."""
    row = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    cols = n_blk * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    cmask = cols < N
    mn = M * N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for sk in tl.static_range(0, SPLIT_K):
        acc += tl.load(
            PARTIAL_ptr + sk * mn + row * N + cols,
            mask=cmask,
            other=0.0,
        )
    if HAS_BIAS:
        acc += tl.load(BIAS_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
    out_val = acc.to(tl.float16) if OUT_IS_FP16 else acc.to(tl.bfloat16)
    tl.store(OUT_ptr + row * N + cols, out_val, mask=cmask)


def sm120_mxfp8_splitk_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    split_k: Optional[int] = None,
    bn: int = 64,
    num_stages: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_sms: Optional[int] = None,
) -> torch.Tensor:
    """Compute ``x @ weight.T (+ bias)`` on SM120 using swap-AB split-K ``tl.dot_scaled``.

    Parameters
    ----------
    x : torch.Tensor
        ``[M, K]`` BF16 (when ``input_scale is None``) or ``float8_e4m3fn``
        (when ``input_scale`` carries FlashInfer 128x4 swizzled UE8M0 scales).
    weight : torch.Tensor
        ``[N, K]`` contiguous ``float8_e4m3fn`` weight (``N % 64 == 0, K % 128 == 0``).
    weight_scale : torch.Tensor
        Contiguous 128x4 swizzled UE8M0 weight scales (1D or 2D, ``uint8`` or ``float8_e8m0fnu``).
    """
    m, k = x.shape
    n, wk = weight.shape
    assert wk == k and n % bn == 0 and k % 128 == 0
    assert out_dtype in (torch.bfloat16, torch.float16)
    if m == 0:
        return torch.empty((0, n), dtype=out_dtype, device=x.device)

    sm_cnt = _get_cached_sm_count(x.device) if num_sms is None else num_sms

    bm, bn_cfg, bk, sk, nw, ns = select_sm120_mxfp8_splitk_config(
        m, n, k, num_sms=sm_cnt, bn=bn, bk=128, split_k_override=split_k
    )
    assert 0 < m <= _MAX_SKINNY_M and bm in (16, 32), (
        f"sm120_mxfp8_splitk_gemm requires 0 < M <= {_MAX_SKINNY_M} with BM in (16, 32), "
        f"got M={m}, BM={bm}"
    )
    if num_warps is not None:
        nw = num_warps
    if num_stages is not None:
        ns = num_stages

    inline_quant_x = input_scale is None
    ws_1d = weight_scale.contiguous().view(torch.uint8).reshape(-1)
    xs_1d = (
        input_scale.contiguous().view(torch.uint8).reshape(-1)
        if not inline_quant_x
        else ws_1d
    )

    use_tma = _has_tma() and (weight.data_ptr() % 16 == 0)
    w_arg = _get_weight_tma_descriptor(weight, bn_cfg, bk) if use_tma else weight
    has_bias = bias is not None
    bias_arg = bias.contiguous() if has_bias else ws_1d
    out_is_fp16 = out_dtype == torch.float16

    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    grid = (triton.cdiv(m, bm), n // bn_cfg, sk)

    if sk == 1:
        _mxfp8_splitk_gemm_kernel[grid](
            x,
            xs_1d,
            w_arg,
            ws_1d,
            out,
            bias_arg,
            x.stride(0),
            m,
            n,
            k,
            bm,
            bn_cfg,
            bk,
            1,
            use_tma,
            inline_quant_x,
            has_bias,
            out_is_fp16,
            num_warps=nw,
            num_stages=ns,
        )
        return out

    partial = torch.empty((sk, m, n), dtype=torch.float32, device=x.device)
    _mxfp8_splitk_gemm_kernel[grid](
        x,
        xs_1d,
        w_arg,
        ws_1d,
        partial,
        bias_arg,
        x.stride(0),
        m,
        n,
        k,
        bm,
        bn_cfg,
        bk,
        sk,
        use_tma,
        inline_quant_x,
        False,
        False,
        num_warps=nw,
        num_stages=ns,
    )
    block_n = 256
    _mxfp8_splitk_reduce_kernel[(m, triton.cdiv(n, block_n))](
        partial,
        out,
        bias_arg,
        m,
        n,
        sk,
        block_n,
        has_bias,
        out_is_fp16,
        num_warps=4,
    )
    return out


__all__ = [
    "can_use_sm120_mxfp8_splitk",
    "select_sm120_mxfp8_splitk_config",
    "sm120_mxfp8_splitk_gemm",
]
