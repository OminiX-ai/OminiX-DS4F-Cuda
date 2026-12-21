"""SM120 (Blackwell GeForce / RTX PRO) Triton swap-AB ``tl.dot_scaled`` MXFP8
``wo_a`` batched GEMM with fused downstream ``wo_b`` 128x4 swizzled MXFP8
quantization epilogue.

Replaces the BF16 ``wo_a`` BMM (67.1 MB/layer weights across G=8, R=1024, D=4096)
and the subsequent standalone ``mxfp8_quantize`` for ``wo_b`` with native
checkpoint-layout FP8 E4M3 + UE8M0 weights (34.6 MB/layer, freeing ~1.28 GiB/GPU
across 40 layers) and zero input/output transposes.

Three empirical SM120 tile tiers:
  - ``T <= 64``:   single-kernel inline activation quant + swap-AB ``tl.dot_scaled``
                   + fused ``wo_b`` 128x4 swizzled epilogue (BM=32, BN=128, BK=128, TMA)
  - ``65..255``:   token-major pre-quant + swap-AB ``tl.dot_scaled`` + fused epilogue
                   (BM=64, BN=64, BK=128)
  - ``T >= 256``:  prefill compute tier: token-major pre-quant + swap-AB
                   ``tl.dot_scaled`` + fused epilogue (BM=128, BN=128, BK=128, warps=8, stages=2, TMA)
"""

from __future__ import annotations

from typing import Any, Tuple, Union

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.mxfp8_epilogue import ue8m0_scale

try:
    from triton.tools.tensor_descriptor import TensorDescriptor as _TensorDescriptor
except Exception:
    _TensorDescriptor = None

# Bounded cache of TMA descriptors keyed by (data_ptr, rows, cols, BN, BK) so
# CUDA Graph capture sees static descriptor objects with zero per-step host work.
_TMA_DESC_CACHE: dict[tuple[int, int, int, int, int], Any] = {}
_TMA_CACHE_MAX = 512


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


def select_sm120_wo_a_triton_config(
    num_tokens: int,
    o_lora_rank: int,
    head_group_dim: int,
    *,
    tma_available: bool = True,
) -> tuple[str, int, int, int, int, int, bool]:
    """Select (mode, BM, BN, BK, num_warps, num_stages, use_tma) for SM120 wo_a.

    - ``T <= 64``:  single-kernel inline quant (BM=32, BN=128, BK=128, warps=4, stages=3, TMA)
    - ``65..255``:  pre-quant + (BM=64, BN=64, BK=128, warps=4, stages=3, regular load)
    - ``T >= 256``: pre-quant + (BM=128, BN=128, BK=128, warps=8, stages=2, TMA; 66 KiB smem <= 99 KiB SM120 cap)
    """
    bk = 128
    assert head_group_dim % bk == 0 and o_lora_rank % 64 == 0
    if num_tokens <= 64:
        bn = 128 if o_lora_rank % 128 == 0 else 64
        return ("inline", 32, bn, bk, 4, 3, bool(tma_available))
    if num_tokens <= 255:
        return ("prequant", 64, 64, bk, 4, 3, False)
    bn = 128 if o_lora_rank % 128 == 0 else 64
    return ("prequant", 128, bn, bk, 8, 2, bool(tma_available))


@triton.jit
def _quant_o_token_major_kernel(
    O_ptr,
    Q_ptr,
    S_ptr,
    stride_o_t,
    stride_o_g,
    T,
    G: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tg = tl.program_id(0).to(tl.int64)
    d_blk = tl.program_id(1).to(tl.int64)
    t = tg // G
    g = tg - t * G
    d_offs = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
    GP: tl.constexpr = BLOCK_D // 32
    x = tl.load(O_ptr + t * stride_o_t + g * stride_o_g + d_offs).to(tl.float32).reshape(
        (GP, 32)
    )
    amax = tl.max(tl.abs(x), axis=1)
    sf, inv = ue8m0_scale(amax)
    q = tl.minimum(tl.maximum(x * inv[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(Q_ptr + tg * D + d_offs, q.reshape((BLOCK_D,)))
    g_offs = d_blk * GP + tl.arange(0, GP)
    tl.store(S_ptr + tg * (D // 32) + g_offs, sf.to(tl.uint8))


def _quant_o_token_major(o: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    T, G, D = o.shape
    q = torch.empty((T, G, D), dtype=torch.float8_e4m3fn, device=o.device)
    s = torch.empty((T, G, D // 32), dtype=torch.uint8, device=o.device)
    block_d = 512 if D % 512 == 0 else 128
    _quant_o_token_major_kernel[(T * G, D // block_d)](
        o,
        q,
        s,
        o.stride(0),
        o.stride(1),
        T,
        G,
        D,
        block_d,
        num_warps=4,
    )
    return q, s


@triton.jit
def _wo_a_mxfp8_swapab_bf16_kernel(
    XQ_ptr,
    XS_ptr,
    WQ_ptr,
    WS_ptr,
    Y_ptr,
    T,
    G: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    USE_TMA: tl.constexpr,
):
    m_blk = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    g = tl.program_id(2).to(tl.int64)

    rows = m_blk * BM + tl.arange(0, BM).to(tl.int64)
    rmask = rows < T
    cols = n_blk * BN + tl.arange(0, BN).to(tl.int64)
    col0 = n_blk * BN

    acc = tl.zeros((BN, BM), dtype=tl.float32)
    stride_xq_t: tl.constexpr = G * D
    stride_xs_t: tl.constexpr = G * (D // 32)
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

        x = tl.load(
            XQ_ptr + rows[:, None] * stride_xq_t + g * D + k_offs[None, :],
            mask=rmask[:, None],
            other=0.0,
        )
        xs = tl.load(
            XS_ptr + rows[:, None] * stride_xs_t + g * D32 + s_offs[None, :],
            mask=rmask[:, None],
            other=0,
        )
        acc = tl.dot_scaled(w, ws, "e4m3", tl.trans(x), xs, "e4m3", acc)

    out_tile = tl.trans(acc).to(tl.bfloat16)
    tl.store(
        Y_ptr + rows[:, None] * (G * R) + g * R + cols[None, :],
        out_tile,
        mask=rmask[:, None],
    )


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
def _wo_a_mxfp8_swapab_fused_wob_quant_kernel(
    XQ_ptr,
    XS_ptr,
    WQ_ptr,
    WS_ptr,
    YQ_ptr,
    YS_ptr,
    T,
    num_m_blks,
    G: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    USE_TMA: tl.constexpr,
):
    m_blk = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    g = tl.program_id(2).to(tl.int64)

    rows = m_blk * BM + tl.arange(0, BM).to(tl.int64)
    rmask = rows < T
    cols = n_blk * BN + tl.arange(0, BN).to(tl.int64)
    col0 = n_blk * BN

    acc = tl.zeros((BN, BM), dtype=tl.float32)
    stride_xq_t: tl.constexpr = G * D
    stride_xs_t: tl.constexpr = G * (D // 32)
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

        x = tl.load(
            XQ_ptr + rows[:, None] * stride_xq_t + g * D + k_offs[None, :],
            mask=rmask[:, None],
            other=0.0,
        )
        xs = tl.load(
            XS_ptr + rows[:, None] * stride_xs_t + g * D32 + s_offs[None, :],
            mask=rmask[:, None],
            other=0,
        )
        acc = tl.dot_scaled(w, ws, "e4m3", tl.trans(x), xs, "e4m3", acc)

    _store_fused_wob_mxfp8_epilogue(
        acc, YQ_ptr, YS_ptr, rows, rmask, cols, m_blk, num_m_blks, n_blk, g, T, G, R, BM, BN
    )


@triton.jit
def _wo_a_mxfp8_inline_quant_fused_wob_kernel(
    O_ptr,
    WQ_ptr,
    WS_ptr,
    YQ_ptr,
    YS_ptr,
    stride_o_t,
    stride_o_g,
    T,
    num_m_blks,
    G: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    USE_TMA: tl.constexpr,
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

        x_bf = (
            tl.load(
                O_ptr + rows[:, None] * stride_o_t + g * stride_o_g + k_offs[None, :],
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

        acc = tl.dot_scaled(w, ws, "e4m3", tl.trans(xq), xs, "e4m3", acc)

    _store_fused_wob_mxfp8_epilogue(
        acc, YQ_ptr, YS_ptr, rows, rmask, cols, m_blk, num_m_blks, n_blk, g, T, G, R, BM, BN
    )


def sm120_wo_a_mxfp8_triton(
    o: torch.Tensor,
    w_fp8: torch.Tensor,
    w_sf_u8: torch.Tensor,
    num_groups: int,
    o_lora_rank: int,
    *,
    fuse_mxfp8_quant: bool = False,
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

    w_2d = w_fp8.view(G * o_lora_rank, D)
    assert w_2d.is_contiguous() and w_sf_u8.is_contiguous()

    tma_ok = _has_tma() and (w_2d.data_ptr() % 16 == 0)
    mode, bm, bn, bk, nw, ns, use_tma = select_sm120_wo_a_triton_config(
        T, o_lora_rank, D, tma_available=tma_ok
    )
    w_arg = _get_weight_tma_descriptor(w_2d, bn, bk) if use_tma else w_2d
    num_m_blks = triton.cdiv(T, bm)
    grid = (num_m_blks, o_lora_rank // bn, G)

    if not fuse_mxfp8_quant:
        xq, xs = _quant_o_token_major(o)
        y = torch.empty((T, G, o_lora_rank), dtype=torch.bfloat16, device=o.device)
        _wo_a_mxfp8_swapab_bf16_kernel[grid](
            xq,
            xs,
            w_arg,
            w_sf_u8,
            y,
            T,
            G,
            o_lora_rank,
            D,
            bm,
            bn,
            bk,
            use_tma,
            num_warps=nw,
            num_stages=ns,
        )
        return y

    t_pad = ((T + 127) // 128) * 128
    total_k = G * o_lora_rank
    total_groups = total_k // 32
    groups_pad = ((total_groups + 3) // 4) * 4
    yq = torch.empty((T, total_k), dtype=torch.float8_e4m3fn, device=o.device)
    if groups_pad == total_groups:
        ys = torch.empty((t_pad * groups_pad,), dtype=torch.uint8, device=o.device)
    else:
        ys = torch.zeros((t_pad * groups_pad,), dtype=torch.uint8, device=o.device)

    if mode == "inline":
        _wo_a_mxfp8_inline_quant_fused_wob_kernel[grid](
            o,
            w_arg,
            w_sf_u8,
            yq,
            ys,
            o.stride(0),
            o.stride(1),
            T,
            num_m_blks,
            G,
            o_lora_rank,
            D,
            bm,
            bn,
            bk,
            use_tma,
            num_warps=nw,
            num_stages=ns,
        )
    else:
        xq, xs = _quant_o_token_major(o)
        _wo_a_mxfp8_swapab_fused_wob_quant_kernel[grid](
            xq,
            xs,
            w_arg,
            w_sf_u8,
            yq,
            ys,
            T,
            num_m_blks,
            G,
            o_lora_rank,
            D,
            bm,
            bn,
            bk,
            use_tma,
            num_warps=nw,
            num_stages=ns,
        )
    return yq, ys
