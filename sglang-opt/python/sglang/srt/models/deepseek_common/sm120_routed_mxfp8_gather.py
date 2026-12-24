"""Bit-exact SM120 CUDA routed-row MXFP8 DP gather for DeepSeek-V4.1 MXFP4 MoE.

Each DP rank routes its own local BF16 rows (exact BF16 gate + top-k; exact BF16
local shared expert) and quantizes them once via FlashInfer ``mxfp8_quantize``
(group=32, e4m3 + ue8m0) before the DP AllGather.

Wire row layout (16-byte aligned, 5328 B/row at H=5120, topk=6 vs 10240 B BF16):
  [fp8_hidden (H bytes) | e8m0_scales (H//32 bytes) | topk_ids (4*K) | topk_weights (4*K) | pad]

- MAX_LEN decode (``SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER=1``):
  Single ``all_gather_into_tensor`` on a zero-copy ``bfloat16`` view — compatible
  with FlashInfer ``PcieIpcAllGatherWorkspace`` and CUDA Graph capture/replay.
- SUM_LEN prefill (``SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER_PREFILL=1``):
  Single packed ``all_gatherv`` across ranks.
- Consumer: ``flashinfer_cutlass._fused_experts_flashinfer_mxfp4_cutlass`` receives
  ``(hidden_q, GatheredMxfp8Scale(scale))`` and only runs ``block_scale_interleave``,
  avoiding re-quantization and BF16 dequantization (100% bit-exact).
"""

import logging
from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.mxfp8_epilogue import ue8m0_scale
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import (
    _note_dp_gather_in_prefill_graph,
    dp_slot_in,
    get_dp_global_num_tokens,
    is_dp_gatherv_active,
    world_dp_gather_enabled,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopKOutputChecker
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.device import is_cuda, is_hip

logger = logging.getLogger(__name__)

_GROUP = 32
_warned: set = set()
_flashinfer_mxfp8_ok: Optional[bool] = None


class Sm120RoutedMxfp8(NamedTuple):
    hidden_q: torch.Tensor  # [rows, hidden] float8_e4m3fn
    scale: torch.Tensor  # [rows, hidden // 32] uint8 (unswizzled ue8m0)
    topk_output: StandardTopKOutput


def _row_bytes(hidden: int, topk: int) -> int:
    return ((hidden + hidden // _GROUP + 8 * topk + 15) // 16) * 16


def _has_flashinfer_mxfp8() -> bool:
    global _flashinfer_mxfp8_ok
    if _flashinfer_mxfp8_ok is None:
        try:
            from flashinfer import block_scale_interleave, mxfp8_quantize  # noqa: F401

            _flashinfer_mxfp8_ok = True
        except Exception:
            _flashinfer_mxfp8_ok = False
    return _flashinfer_mxfp8_ok


@triton.jit
def _pack_routed_rows_kernel(
    q_ptr,
    s_ptr,
    ids_ptr,
    w_ptr,
    dst_ptr,
    n_real_ptr,
    H: tl.constexpr,
    G: tl.constexpr,
    K4: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    real = row < tl.load(n_real_ptr)
    in_q = offs < H
    in_s = (offs >= H) & (offs < H + G)
    in_i = (offs >= H + G) & (offs < H + G + K4)
    in_w = (offs >= H + G + K4) & (offs < H + G + 2 * K4)
    id_byte = tl.maximum(offs - H - G, 0)
    pad_id = tl.zeros(offs.shape, dtype=tl.int32) + NUM_EXPERTS
    pad_id_u8 = ((pad_id >> ((id_byte % 4) * 8)) & 0xFF).to(tl.uint8)
    v = tl.load(q_ptr + row * H + offs, mask=in_q & real, other=0)
    v = tl.where(
        in_s, tl.load(s_ptr + row * G + (offs - H), mask=in_s & real, other=0), v
    )
    v = tl.where(
        in_i,
        tl.where(
            real,
            tl.load(ids_ptr + row * K4 + (offs - H - G), mask=in_i & real, other=0),
            pad_id_u8,
        ),
        v,
    )
    v = tl.where(
        in_w,
        tl.load(w_ptr + row * K4 + (offs - H - G - K4), mask=in_w & real, other=0),
        v,
    )
    tl.store(dst_ptr + row * ROW + offs, v, mask=offs < ROW)


@triton.jit
def _pack_routed_rows_prefix_kernel(
    q_ptr,
    s_ptr,
    ids_ptr,
    w_ptr,
    dst_ptr,
    n_real,
    H: tl.constexpr,
    G: tl.constexpr,
    K4: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    real = row < n_real
    in_q = offs < H
    in_s = (offs >= H) & (offs < H + G)
    in_i = (offs >= H + G) & (offs < H + G + K4)
    in_w = (offs >= H + G + K4) & (offs < H + G + 2 * K4)
    id_byte = tl.maximum(offs - H - G, 0)
    pad_id = tl.zeros(offs.shape, dtype=tl.int32) + NUM_EXPERTS
    pad_id_u8 = ((pad_id >> ((id_byte % 4) * 8)) & 0xFF).to(tl.uint8)
    v = tl.load(q_ptr + row * H + offs, mask=in_q & real, other=0)
    v = tl.where(
        in_s, tl.load(s_ptr + row * G + (offs - H), mask=in_s & real, other=0), v
    )
    v = tl.where(
        in_i,
        tl.where(
            real,
            tl.load(ids_ptr + row * K4 + (offs - H - G), mask=in_i & real, other=0),
            pad_id_u8,
        ),
        v,
    )
    v = tl.where(
        in_w,
        tl.load(w_ptr + row * K4 + (offs - H - G - K4), mask=in_w & real, other=0),
        v,
    )
    tl.store(dst_ptr + row * ROW + offs, v, mask=offs < ROW)


@triton.jit
def _unpack_routed_rows_kernel(
    src_ptr,
    q_ptr,
    s_ptr,
    ids_ptr,
    w_ptr,
    H: tl.constexpr,
    G: tl.constexpr,
    K4: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(src_ptr + row * ROW + offs, mask=offs < ROW, other=0)
    tl.store(q_ptr + row * H + offs, v, mask=offs < H)
    tl.store(s_ptr + row * G + (offs - H), v, mask=(offs >= H) & (offs < H + G))
    tl.store(
        ids_ptr + row * K4 + (offs - H - G),
        v,
        mask=(offs >= H + G) & (offs < H + G + K4),
    )
    tl.store(
        w_ptr + row * K4 + (offs - H - G - K4),
        v,
        mask=(offs >= H + G + K4) & (offs < H + G + 2 * K4),
    )


@triton.jit
def _quantize_and_pack_routed_rows_kernel(
    x_ptr,
    ids_ptr,
    w_ptr,
    dst_q_ptr,
    dst_u8_ptr,
    n_real_ptr,
    stride_x_row,
    H: tl.constexpr,
    G: tl.constexpr,
    K4: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK_H: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
):
    """Fused 1-pass BF16 -> MXFP8 E4M3 + UE8M0 quantization + routed-row pack
    (CUDA-Graph-safe device ``n_real_ptr``; dead pad rows emit ``NUM_EXPERTS``)."""
    row = tl.program_id(0).to(tl.int64)
    g_blk = tl.program_id(1).to(tl.int64)
    real = row < tl.load(n_real_ptr)

    GP: tl.constexpr = BLOCK_H // 32
    g_offs = g_blk * GP + tl.arange(0, GP)
    g_mask = g_offs < G
    elem_offs = g_offs[:, None] * 32 + tl.arange(0, 32)[None, :]
    e_mask = elem_offs < H

    x = tl.load(
        x_ptr + row * stride_x_row + elem_offs,
        mask=e_mask & real,
        other=0.0,
    ).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    sf, inv = ue8m0_scale(amax)
    q = tl.minimum(tl.maximum(x * inv[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(dst_q_ptr + row * ROW + elem_offs, q, mask=e_mask)
    tl.store(
        dst_u8_ptr + row * ROW + H + g_offs,
        tl.where(real, sf.to(tl.uint8), 0),
        mask=g_mask,
    )

    if g_blk == 0:
        TAIL_LEN: tl.constexpr = ROW - H - G
        t_offs = tl.arange(0, TAIL_BLOCK)
        in_tail = t_offs < TAIL_LEN
        in_i = t_offs < K4
        in_w = (t_offs >= K4) & (t_offs < 2 * K4)
        pad_id = tl.zeros((TAIL_BLOCK,), dtype=tl.int32) + NUM_EXPERTS
        pad_id_u8 = ((pad_id >> ((t_offs % 4) * 8)) & 0xFF).to(tl.uint8)
        v = tl.zeros((TAIL_BLOCK,), dtype=tl.uint8)
        v = tl.where(
            in_i,
            tl.where(
                real,
                tl.load(ids_ptr + row * K4 + t_offs, mask=in_i & real, other=0),
                pad_id_u8,
            ),
            v,
        )
        v = tl.where(
            in_w,
            tl.load(w_ptr + row * K4 + (t_offs - K4), mask=in_w & real, other=0),
            v,
        )
        tl.store(dst_u8_ptr + row * ROW + (H + G) + t_offs, v, mask=in_tail)


@triton.jit
def _quantize_and_pack_routed_rows_prefix_kernel(
    x_ptr,
    ids_ptr,
    w_ptr,
    dst_q_ptr,
    dst_u8_ptr,
    n_real,
    stride_x_row,
    H: tl.constexpr,
    G: tl.constexpr,
    K4: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK_H: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
):
    """Fused 1-pass BF16 -> MXFP8 quant + routed-row pack for varlen prefill."""
    row = tl.program_id(0).to(tl.int64)
    g_blk = tl.program_id(1).to(tl.int64)
    real = row < n_real

    GP: tl.constexpr = BLOCK_H // 32
    g_offs = g_blk * GP + tl.arange(0, GP)
    g_mask = g_offs < G
    elem_offs = g_offs[:, None] * 32 + tl.arange(0, 32)[None, :]
    e_mask = elem_offs < H

    x = tl.load(
        x_ptr + row * stride_x_row + elem_offs,
        mask=e_mask & real,
        other=0.0,
    ).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    sf, inv = ue8m0_scale(amax)
    q = tl.minimum(tl.maximum(x * inv[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(dst_q_ptr + row * ROW + elem_offs, q, mask=e_mask)
    tl.store(
        dst_u8_ptr + row * ROW + H + g_offs,
        tl.where(real, sf.to(tl.uint8), 0),
        mask=g_mask,
    )

    if g_blk == 0:
        TAIL_LEN: tl.constexpr = ROW - H - G
        t_offs = tl.arange(0, TAIL_BLOCK)
        in_tail = t_offs < TAIL_LEN
        in_i = t_offs < K4
        in_w = (t_offs >= K4) & (t_offs < 2 * K4)
        pad_id = tl.zeros((TAIL_BLOCK,), dtype=tl.int32) + NUM_EXPERTS
        pad_id_u8 = ((pad_id >> ((t_offs % 4) * 8)) & 0xFF).to(tl.uint8)
        v = tl.zeros((TAIL_BLOCK,), dtype=tl.uint8)
        v = tl.where(
            in_i,
            tl.where(
                real,
                tl.load(ids_ptr + row * K4 + t_offs, mask=in_i & real, other=0),
                pad_id_u8,
            ),
            v,
        )
        v = tl.where(
            in_w,
            tl.load(w_ptr + row * K4 + (t_offs - K4), mask=in_w & real, other=0),
            v,
        )
        tl.store(dst_u8_ptr + row * ROW + (H + G) + t_offs, v, mask=in_tail)


@triton.jit
def _unpack_and_swizzle_routed_rows_kernel(
    src_ptr,
    q_ptr,
    s_swz_ptr,
    ids_ptr,
    w_ptr,
    total,
    local_rows,
    H: tl.constexpr,
    G: tl.constexpr,
    K4: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
    TRANSPOSED_2X4: tl.constexpr,
    K_ISLAND: tl.constexpr,
):
    """Unpack routed MXFP8 rows directly into FlashInfer 128x4 swizzled scale
    layout (eliminating standalone ``block_scale_interleave``), zero trailing
    padding rows ``[total, t_pad)`` in-kernel, and optionally fuse the
    ``[K_ISLAND, 2, L, ROW] -> [2, K_ISLAND, L, ROW]`` hierarchical AG transpose."""
    row = tl.program_id(0).to(tl.int64)
    pid1 = tl.program_id(1).to(tl.int64)
    offs = pid1 * BLOCK + tl.arange(0, BLOCK)
    TILE_ROW_STRIDE: tl.constexpr = ((G + 3) // 4) * 512

    if row >= total:
        if pid1 * BLOCK < H + G:
            if (pid1 + 1) * BLOCK > H:
                in_s = (offs >= H) & (offs < H + G)
                g = tl.maximum(offs - H, 0).to(tl.int64)
                swz_off = (
                    (row // 128) * TILE_ROW_STRIDE
                    + (g // 4) * 512
                    + ((row % 32) * 4 + ((row // 32) % 4)) * 4
                    + (g % 4)
                )
                tl.store(
                    s_swz_ptr + swz_off,
                    tl.zeros((BLOCK,), dtype=tl.uint8),
                    mask=in_s,
                )
        return

    if TRANSPOSED_2X4:
        island_rows = K_ISLAND * local_rows
        isl = row // island_rows
        rem = row - isl * island_rows
        loc = rem // local_rows
        r_loc = rem - loc * local_rows
        src_row = (loc * 2 + isl) * local_rows + r_loc
    else:
        src_row = row

    v = tl.load(src_ptr + src_row * ROW + offs, mask=offs < ROW, other=0)
    if pid1 * BLOCK < H:
        tl.store(q_ptr + row * H + offs, v, mask=offs < H)

    if (pid1 + 1) * BLOCK > H:
        in_s = (offs >= H) & (offs < H + G)
        g = tl.maximum(offs - H, 0).to(tl.int64)
        swz_off = (
            (row // 128) * TILE_ROW_STRIDE
            + (g // 4) * 512
            + ((row % 32) * 4 + ((row // 32) % 4)) * 4
            + (g % 4)
        )
        tl.store(s_swz_ptr + swz_off, v, mask=in_s)

        tl.store(
            ids_ptr + row * K4 + (offs - H - G),
            v,
            mask=(offs >= H + G) & (offs < H + G + K4),
        )
        tl.store(
            w_ptr + row * K4 + (offs - H - G - K4),
            v,
            mask=(offs >= H + G + K4) & (offs < H + G + 2 * K4),
        )


def _use_fused_routed_mxfp8_pack(device: torch.device) -> bool:
    if not envs.SGLANG_SM120_ROUTED_MXFP8_FUSED_PACK.get():
        return False
    from sglang.srt.layers.quantization.batch_invariant_quant import (
        use_flashinfer_bi_quantizers,
    )

    return not use_flashinfer_bi_quantizers(device)


def _experts_support_sm120_mxfp8(moe) -> bool:
    experts = getattr(moe, "experts", None)
    if experts is None:
        return False
    dispatcher = getattr(experts, "dispatcher", None)
    backend = getattr(dispatcher, "runner_backend", None)
    if backend is None or not getattr(backend, "is_flashinfer_mxfp4", lambda: False)():
        return False
    quant_info = getattr(experts, "moe_runner_quant_info", None)
    if quant_info is not None:
        if getattr(quant_info, "mxfp4_weight_global_scale", None) is None:
            return False
        padded = getattr(quant_info, "padded_hidden", None)
        if padded is not None and padded != getattr(moe, "hidden_size", padded):
            return False
    return True


def _skip_reason(
    moe, local: torch.Tensor, forward_batch, global_rows: int, do_shared_local: bool
) -> Optional[str]:
    if not is_cuda() or is_hip():
        return None
    mode = forward_batch.dp_padding_mode
    if mode is None:
        return None
    max_len = mode.is_max_len()
    enabled = (
        envs.SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER.get()
        if max_len
        else envs.SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER_PREFILL.get()
    )
    if not enabled:
        return None
    if not _has_flashinfer_mxfp8():
        return "flashinfer mxfp8_quantize unavailable"
    if not do_shared_local:
        return "shared expert not local (need SGLANG_SHARED_EXPERT_TP1=1 SGLANG_DP_SHARED_EXPERT_LOCAL=1)"
    if getattr(moe, "is_nextn", False) and not getattr(moe, "is_deepseek_v4", False):
        return None
    parallel = get_parallel()
    if parallel.attn_tp_size != 1 or parallel.attn_cp_size > 1:
        return "attention TP / CP"
    if world_dp_gather_enabled():
        return "world DP gather"
    if local.dim() != 2 or local.dtype != torch.bfloat16 or local.shape[1] % _GROUP != 0:
        return f"local rows {tuple(local.shape)} {local.dtype}"
    min_rows = max(1, envs.SGLANG_SM120_ROUTED_MXFP8_MIN_ROWS.get())
    if global_rows < min_rows:
        return None
    if not _experts_support_sm120_mxfp8(moe):
        return "MoE runner is not SM120 flashinfer_mxfp4 with MXFP8 activations"
    if not max_len:
        if not is_dp_gatherv_active():
            return "SUM_LEN gather requires SGLANG_DP_USE_GATHERV=1"
        sizes = get_dp_global_num_tokens()
        if not sizes or sum(sizes) != global_rows:
            return f"gatherv sizes {sizes} do not fill {global_rows} rows"
        return ""
    if not isinstance(forward_batch.num_token_non_padded, torch.Tensor):
        return "no device num_token_non_padded"
    if local.shape[0] == 0:
        return None
    if global_rows != local.shape[0] * parallel.tp_size:
        return f"global rows {global_rows} != {local.shape[0]} x {parallel.tp_size}"
    return ""


def sm120_routed_mxfp8_gather_applies(
    moe, local: torch.Tensor, forward_batch, global_rows: int, do_shared_local: bool
) -> bool:
    if not (
        envs.SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER.get()
        or envs.SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER_PREFILL.get()
    ):
        return False
    reason = _skip_reason(moe, local, forward_batch, global_rows, do_shared_local)
    if reason and reason not in _warned:
        _warned.add(reason)
        logger.warning("SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER skipped: %s", reason)
    return reason == ""


def _can_use_sparse_ag_for_moe(moe, tp_group) -> bool:
    """Return True when routed experts follow exact contiguous EP=8 sharding with
    no fused shared experts, no expert_map remapping, and no EPLB recording."""
    if int(getattr(moe, "num_fused_shared_experts", 0) or 0) != 0:
        return False
    experts = getattr(moe, "experts", None)
    if experts is None:
        return False
    ep_size = int(getattr(experts, "moe_ep_size", 1) or 1)
    ep_rank = int(getattr(experts, "moe_ep_rank", 0) or 0)
    num_local = int(getattr(experts, "num_local_experts", 0) or 0)
    num_total = int(getattr(experts, "num_experts", 0) or 0)
    if (
        ep_size != 8
        or ep_size != tp_group.world_size
        or ep_rank != tp_group.rank_in_group
        or num_local <= 0
        or ep_size * num_local != num_total
    ):
        return False
    if getattr(experts, "expert_map", None) is not None:
        return False
    try:
        from sglang.srt.eplb.expert_distribution import (
            get_global_expert_distribution_recorder,
        )

        rec = get_global_expert_distribution_recorder()
        if rec is not None and getattr(rec, "recording", False):
            return False
    except Exception:
        pass
    return True


def _route_local_cuda(
    moe,
    local: torch.Tensor,
    input_ids: Optional[torch.Tensor],
    forward_batch,
) -> tuple[torch.Tensor, torch.Tensor]:
    router_logits = moe.gate(local, None)
    vl_bias = getattr(moe.gate, "e_score_correction_bias_vl", None)
    use_vision_topk = (
        vl_bias is not None
        and not getattr(moe, "is_hash", False)
        and input_ids is not None
        and forward_batch is not None
        and bool(getattr(forward_batch, "contains_image_inputs", lambda: False)())
    )
    if use_vision_topk:
        from sglang.srt.multimodal.dsv41.vl_routing import vision_topk

        topk_output = vision_topk(moe, router_logits, input_ids)
    else:
        topk_kwargs = (
            {"input_ids": input_ids} if getattr(moe, "is_hash", False) else {}
        )
        topk_output = moe.topk(local, router_logits, **topk_kwargs)
    if TopKOutputChecker.format_is_bypassed(topk_output):
        topk_output = topk_output.to_standard()
    ids = topk_output.topk_ids.to(torch.int32).contiguous()
    weights = topk_output.topk_weights.to(torch.float32).contiguous()
    return ids, weights


def _quantize_local_mxfp8(local: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    from flashinfer import mxfp8_quantize

    from sglang.srt.layers.quantization.batch_invariant_quant import (
        use_flashinfer_bi_quantizers,
    )

    q, s = mxfp8_quantize(
        local.contiguous(),
        is_sf_swizzled_layout=False,
        alignment=32,
        batch_invariant=use_flashinfer_bi_quantizers(local.device),
    )
    return q, s.view(torch.uint8)


def gather_sm120_routed_mxfp8(
    moe, local: torch.Tensor, forward_batch, input_ids: Optional[torch.Tensor]
) -> Sm120RoutedMxfp8:
    local = local.contiguous()
    ids, weights = _route_local_cuda(moe, local, input_ids, forward_batch)
    use_fused_pack = _use_fused_routed_mxfp8_pack(local.device)

    rows, hidden = local.shape
    topk = ids.shape[1]
    num_experts = max(
        topk,
        int(
            getattr(moe.experts, "num_experts", None)
            or getattr(moe, "num_experts", None)
            or moe.gate.weight.shape[0]
        ),
    )
    groups = hidden // _GROUP
    row_bytes = _row_bytes(hidden, topk)
    block = 1024
    n_real = forward_batch.num_token_non_padded
    tp_group = get_parallel().tp_group
    world = tp_group.world_size

    # Zero-copy bf16 view (row_bytes % 16 == 0) enables FlashInfer PCIe-IPC all_gather
    # and CUDA Graph capture/replay with zero allocator aliasing.
    packed_local = local.new_empty((rows, row_bytes // 2))
    packed_global = local.new_empty((rows * world, row_bytes // 2))
    if use_fused_pack:
        tail_block = triton.next_power_of_2(max(16, row_bytes - hidden - groups))
        _quantize_and_pack_routed_rows_kernel[(rows, triton.cdiv(hidden, block))](
            local,
            ids.view(torch.uint8),
            weights.view(torch.uint8),
            packed_local.view(torch.float8_e4m3fn),
            packed_local.view(torch.uint8),
            n_real,
            local.stride(0),
            H=hidden,
            G=groups,
            K4=4 * topk,
            NUM_EXPERTS=num_experts,
            ROW=row_bytes,
            BLOCK_H=block,
            TAIL_BLOCK=tail_block,
        )
    else:
        q, s = _quantize_local_mxfp8(local)
        _pack_routed_rows_kernel[(rows, triton.cdiv(row_bytes, block))](
            q.view(torch.uint8),
            s,
            ids.view(torch.uint8),
            weights.view(torch.uint8),
            packed_local.view(torch.uint8),
            n_real,
            H=hidden,
            G=groups,
            K4=4 * topk,
            TOPK=topk,
            NUM_EXPERTS=num_experts,
            ROW=row_bytes,
            BLOCK=block,
        )

    hier_comm = getattr(tp_group, "hierarchical_numa_comm", None)
    ag_transposed_2x4 = False
    used_sparse_ag = False
    if (
        envs.SGLANG_SM120_SPARSE_IPC_AG.get()
        and rows >= max(1, int(envs.SGLANG_SM120_SPARSE_IPC_AG_MIN_ROWS.get()))
        and hier_comm is not None
        and not hier_comm.disabled
        and hasattr(hier_comm, "should_sparse_routed_ag")
        and _can_use_sparse_ag_for_moe(moe, tp_group)
        and hier_comm.should_sparse_routed_ag(
            packed_global, packed_local, row_bytes=row_bytes, num_experts=num_experts
        )
    ):
        hier_comm.hierarchical_sparse_routed_ag(
            packed_global,
            packed_local,
            n_real_ptr=n_real,
            row_bytes=row_bytes,
            id_byte_off=hidden + groups,
            top_k=topk,
            num_experts=num_experts,
        )
        ag_transposed_2x4 = False
        used_sparse_ag = True
    elif (
        use_fused_pack
        and hier_comm is not None
        and not hier_comm.disabled
        and getattr(hier_comm, "supports_skip_ag_transpose", False)
        and hier_comm.island_size == 4
        and world == 8
        and hier_comm.should_hierarchical_ag(packed_global, packed_local)
    ):
        if hasattr(hier_comm, "ag_nreal_hint"):
            with hier_comm.ag_nreal_hint(
                n_real,
                rows=rows,
                row_bytes=row_bytes,
                id_byte_off=hidden + groups,
                top_k=topk,
                pad_expert_id=num_experts,
            ):
                hier_comm.hierarchical_all_gather(
                    packed_global, packed_local, skip_transpose=True
                )
        else:
            hier_comm.hierarchical_all_gather(
                packed_global, packed_local, skip_transpose=True
            )
        ag_transposed_2x4 = True
    else:
        tp_group.all_gather_into_tensor(packed_global, packed_local)

    total = rows * world
    hidden_q = torch.empty((total, hidden), dtype=torch.float8_e4m3fn, device=local.device)
    g_ids = torch.empty((total, topk), dtype=torch.int32, device=local.device)
    g_weights = torch.empty((total, topk), dtype=torch.float32, device=local.device)
    if use_fused_pack:
        t_pad = ((total + 127) // 128) * 128
        groups_pad = ((groups + 3) // 4) * 4
        if groups_pad == groups:
            scale = torch.empty((t_pad * groups_pad,), dtype=torch.uint8, device=local.device)
        else:
            scale = torch.zeros((t_pad * groups_pad,), dtype=torch.uint8, device=local.device)
        _unpack_and_swizzle_routed_rows_kernel[(t_pad, triton.cdiv(row_bytes, block))](
            packed_global.view(torch.uint8),
            hidden_q.view(torch.uint8),
            scale,
            g_ids.view(torch.uint8),
            g_weights.view(torch.uint8),
            total,
            rows,
            H=hidden,
            G=groups,
            K4=4 * topk,
            ROW=row_bytes,
            BLOCK=block,
            TRANSPOSED_2X4=ag_transposed_2x4,
            K_ISLAND=4,
        )
    else:
        scale = torch.empty((total, groups), dtype=torch.uint8, device=local.device)
        _unpack_routed_rows_kernel[(total, triton.cdiv(row_bytes, block))](
            packed_global.view(torch.uint8),
            hidden_q.view(torch.uint8),
            scale,
            g_ids.view(torch.uint8),
            g_weights.view(torch.uint8),
            H=hidden,
            G=groups,
            K4=4 * topk,
            ROW=row_bytes,
            BLOCK=block,
        )
    if (
        hier_comm is not None
        and not getattr(hier_comm, "disabled", True)
        and hasattr(hier_comm, "note_routed_ag_meta")
    ):
        hier_comm.note_routed_ag_meta(
            topk_ids=g_ids,
            topk_ids_complete=not used_sparse_ag,
            n_real_ptr=n_real,
            rows=rows,
        )
    return Sm120RoutedMxfp8(
        hidden_q, scale, StandardTopKOutput(g_weights, g_ids, router_logits=None)
    )


def _is_cuda_stream_capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _try_chunked_hier_prefill_ag(
    tp_group,
    packed_local: torch.Tensor,
    packed_global: torch.Tensor,
    sizes: list[int],
    row_bytes: int,
) -> bool:
    """Use chunked hierarchical AG (Pinned-SHM + intra-NUMA IPC) for uniform
    SUM_LEN prefill batches when SGLANG_SM120_HIER_PREFILL_AG=1."""
    if not envs.SGLANG_SM120_HIER_PREFILL_AG.get():
        return False
    hier_comm = getattr(tp_group, "hierarchical_numa_comm", None)
    if (
        hier_comm is None
        or hier_comm.disabled
        or not getattr(hier_comm, "supports_skip_ag_transpose", False)
        or not hasattr(hier_comm, "max_ag_chunk_rows")
        or hier_comm.island_size != 4
        or tp_group.world_size != 8
        or len(sizes) != 8
        or len(set(sizes)) != 1
        or sizes[0] <= 0
        or row_bytes % 16 != 0
        or not packed_local.is_contiguous()
        or not packed_global.is_contiguous()
        or packed_local.shape != (sizes[0], row_bytes)
        or packed_global.shape != (8 * sizes[0], row_bytes)
        or packed_local.data_ptr() % 16 != 0
        or packed_global.data_ptr() % 16 != 0
        or _is_cuda_stream_capturing()
    ):
        return False

    rows = sizes[0]
    width_bf16 = row_bytes // 2
    chunk_cap = hier_comm.max_ag_chunk_rows(width_bf16)
    if chunk_cap <= 0:
        return False

    local_bf16 = packed_local.view(torch.bfloat16)
    global_4d = packed_global.view(torch.bfloat16).view(2, 4, rows, width_bf16)
    chunk_rows_0 = min(chunk_cap, rows)
    chunk_out = torch.empty(
        (8 * chunk_rows_0, width_bf16),
        dtype=torch.bfloat16,
        device=packed_local.device,
    )
    if not hier_comm.should_hierarchical_ag(chunk_out, local_bf16[:chunk_rows_0]):
        return False

    for off in range(0, rows, chunk_cap):
        c = min(chunk_cap, rows - off)
        co = chunk_out[: 8 * c]
        if c == chunk_rows_0 or hier_comm.should_hierarchical_ag(
            co, local_bf16[off : off + c]
        ):
            hier_comm.hierarchical_all_gather(
                co, local_bf16[off : off + c], skip_transpose=True
            )
            global_4d[:, :, off : off + c].copy_(
                co.view(4, 2, c, width_bf16).transpose(0, 1)
            )
        else:
            tp_group.all_gather_into_tensor(co, local_bf16[off : off + c])
            global_4d[:, :, off : off + c].copy_(co.view(2, 4, c, width_bf16))
    return True


def gather_sm120_routed_mxfp8_varlen(
    moe, local: torch.Tensor, forward_batch, input_ids: Optional[torch.Tensor]
) -> Sm120RoutedMxfp8:
    _note_dp_gather_in_prefill_graph()
    sizes = get_dp_global_num_tokens()
    slot = sizes[dp_slot_in(sizes)]
    n = min(local.shape[0], slot)
    hidden = local.shape[1]
    groups = hidden // _GROUP
    topk = moe.topk.topk_config.top_k
    num_experts = max(
        topk,
        int(
            getattr(moe.experts, "num_experts", None)
            or getattr(moe, "num_experts", None)
            or moe.gate.weight.shape[0]
        ),
    )
    row_bytes = _row_bytes(hidden, topk)
    block = 1024
    device = local.device
    use_fused_pack = _use_fused_routed_mxfp8_pack(device)

    packed_local = torch.empty((slot, row_bytes), dtype=torch.uint8, device=device)
    if n > 0:
        x = local[:n].contiguous()
        ids, weights = _route_local_cuda(
            moe,
            x,
            input_ids[:n] if input_ids is not None else None,
            forward_batch,
        )
        assert ids.shape[1] == topk, f"topk width {ids.shape[1]} != {topk}"
        if use_fused_pack:
            tail_block = triton.next_power_of_2(max(16, row_bytes - hidden - groups))
            _quantize_and_pack_routed_rows_prefix_kernel[
                (slot, triton.cdiv(hidden, block))
            ](
                x,
                ids.view(torch.uint8),
                weights.view(torch.uint8),
                packed_local.view(torch.float8_e4m3fn),
                packed_local,
                n,
                x.stride(0),
                H=hidden,
                G=groups,
                K4=4 * topk,
                NUM_EXPERTS=num_experts,
                ROW=row_bytes,
                BLOCK_H=block,
                TAIL_BLOCK=tail_block,
            )
        else:
            q, s = _quantize_local_mxfp8(x)
            _pack_routed_rows_prefix_kernel[(slot, triton.cdiv(row_bytes, block))](
                q.view(torch.uint8),
                s,
                ids.view(torch.uint8),
                weights.view(torch.uint8),
                packed_local,
                n,
                H=hidden,
                G=groups,
                K4=4 * topk,
                TOPK=topk,
                NUM_EXPERTS=num_experts,
                ROW=row_bytes,
                BLOCK=block,
            )
    elif slot > 0:
        packed_local.zero_()
        pad_ids = torch.full((slot, topk), num_experts, device=device, dtype=torch.int32)
        packed_local[:, hidden + groups : hidden + groups + 4 * topk].copy_(
            pad_ids.view(torch.uint8)
        )

    total = sum(sizes)
    packed_global = torch.empty((total, row_bytes), dtype=torch.uint8, device=device)
    tp_group = get_parallel().tp_group
    hier_comm = getattr(tp_group, "hierarchical_numa_comm", None)
    is_uniform_sizes = len(sizes) == 8 and len(set(sizes)) == 1 and sizes[0] > 0
    want_p3_varlen_ag = (
        (
            (
                envs.SGLANG_SM120_VARLEN_HIER_PREFILL.get()
                or bool(getattr(hier_comm, "p4_striped_ag_enabled", False))
            )
            and not is_uniform_sizes
        )
        or (
            is_uniform_sizes
            and (
                envs.SGLANG_SM120_SPARSE_IPC_AG.get()
                or envs.SGLANG_SM120_VARLEN_HIER_PREFILL.get()
            )
        )
    )
    ag_transposed_2x4 = False
    ag_local_rows = 0
    used_sparse_ag = False
    if (
        is_uniform_sizes
        and _is_cuda_stream_capturing()
        and (
            envs.SGLANG_SM120_HIER_PREFILL_AG.get()
            or envs.SGLANG_SM120_VARLEN_HIER_PREFILL.get()
            or envs.SGLANG_SM120_SPARSE_IPC_AG.get()
        )
        and hier_comm is not None
        and not hier_comm.disabled
        and row_bytes % 16 == 0
        and packed_local.is_contiguous()
        and packed_global.is_contiguous()
        and packed_local.data_ptr() % 16 == 0
        and packed_global.data_ptr() % 16 == 0
        and hier_comm.should_hierarchical_ag(
            packed_global.view(torch.bfloat16), packed_local.view(torch.bfloat16)
        )
    ):
        # Captured uniform SUM_LEN batches (e.g. DecoderReplayTail CUDA Graph)
        # use CUDA-Graph-safe hierarchical AG instead of falling back to NCCL RING.
        can_skip_t = (
            use_fused_pack
            and getattr(hier_comm, "supports_skip_ag_transpose", False)
            and hier_comm.island_size == 4
            and tp_group.world_size == 8
        )
        hier_comm.hierarchical_all_gather(
            packed_global.view(torch.bfloat16),
            packed_local.view(torch.bfloat16),
            skip_transpose=can_skip_t,
        )
        if can_skip_t:
            ag_transposed_2x4 = True
            ag_local_rows = sizes[0]
    elif (
        want_p3_varlen_ag
        and hier_comm is not None
        and not hier_comm.disabled
        and hasattr(hier_comm, "should_varlen_routed_ag")
        and _can_use_sparse_ag_for_moe(moe, tp_group)
        and hier_comm.should_varlen_routed_ag(
            packed_global,
            packed_local,
            sizes=sizes,
            row_bytes=row_bytes,
            num_experts=num_experts,
        )
    ):
        hier_comm.hierarchical_varlen_routed_ag(
            packed_global,
            packed_local,
            sizes=sizes,
            row_bytes=row_bytes,
            id_byte_off=hidden + groups,
            top_k=topk,
            num_experts=num_experts,
        )
        used_sparse_ag = True
    elif not _try_chunked_hier_prefill_ag(
        tp_group, packed_local, packed_global, sizes, row_bytes
    ):
        tp_group.all_gatherv(
            packed_local, sizes=sizes, output=packed_global
        )

    hidden_q = torch.empty((total, hidden), dtype=torch.float8_e4m3fn, device=device)
    g_ids = torch.empty((total, topk), dtype=torch.int32, device=device)
    g_weights = torch.empty((total, topk), dtype=torch.float32, device=device)
    if use_fused_pack:
        t_pad = ((total + 127) // 128) * 128
        groups_pad = ((groups + 3) // 4) * 4
        if total == 0:
            scale = torch.empty((0,), dtype=torch.uint8, device=device)
        else:
            if groups_pad == groups:
                scale = torch.empty((t_pad * groups_pad,), dtype=torch.uint8, device=device)
            else:
                scale = torch.zeros((t_pad * groups_pad,), dtype=torch.uint8, device=device)
            _unpack_and_swizzle_routed_rows_kernel[(t_pad, triton.cdiv(row_bytes, block))](
                packed_global,
                hidden_q.view(torch.uint8),
                scale,
                g_ids.view(torch.uint8),
                g_weights.view(torch.uint8),
                total,
                ag_local_rows,
                H=hidden,
                G=groups,
                K4=4 * topk,
                ROW=row_bytes,
                BLOCK=block,
                TRANSPOSED_2X4=ag_transposed_2x4,
                K_ISLAND=4,
            )
    else:
        scale = torch.empty((total, groups), dtype=torch.uint8, device=device)
        if total > 0:
            _unpack_routed_rows_kernel[(total, triton.cdiv(row_bytes, block))](
                packed_global,
                hidden_q.view(torch.uint8),
                scale,
                g_ids.view(torch.uint8),
                g_weights.view(torch.uint8),
                H=hidden,
                G=groups,
                K4=4 * topk,
                ROW=row_bytes,
                BLOCK=block,
            )
    if (
        hier_comm is not None
        and not getattr(hier_comm, "disabled", True)
        and hasattr(hier_comm, "note_routed_ag_meta")
    ):
        hier_comm.note_routed_ag_meta(
            topk_ids=g_ids,
            topk_ids_complete=not used_sparse_ag,
            n_real_ptr=None,
            rows=slot,
        )
    return Sm120RoutedMxfp8(
        hidden_q, scale, StandardTopKOutput(g_weights, g_ids, router_logits=None)
    )
