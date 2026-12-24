"""SM120 small-M block-FP8 linear & fused SwiGLU (W8A16 / W8A8) for decode-sized batches.

``out[M, N] = x[M, K] @ (w * s)[N, K]^T`` (or fused clamped SwiGLU ``act=1`` with
``swiglu_limit`` matching ``SiluAndMulClampKernel``: ``silu(min(g, lim)) * clamp(u, -lim, lim)``)
for ``M <= max_m`` (kernel supports ``M <= 64``): BF16 activations/output, FP8 E4M3 weights,
FP32 block scales with ``(32, 32)`` (zero-copy!) or ``(128, 128)`` blocks.

Hardened for production SM120 serving & CUDA Graphs:
  - Zero-copy ``s32`` when ``block_size == (32, 32)`` (no ``.repeat_interleave(1)`` copy, 0 B extra weight VRAM).
  - Pre-allocated fixed per-device pool of 8 static ``SplitState`` slots outside CUDA Graph
    capture (0 B capture-pool allocs; ``slot=-1`` auto-assigns a distinct slot per concurrent
    CUDA stream — safe across ``_forward_prepare_multi_stream`` ``alt_streams[0..2]`` and
    ``OVERLAP_SHARED_EXPERT``, with capture-ID-scoped stream mapping and UAF-safe ``retired_ws``),
    enabling deterministic self-cleaning ``gridk > 1`` split-K safely inside CUDA Graphs.
  - Strictly opt-in (default OFF: ``SGLANG_OPT_SM120_FP8_BLOCK_GEMV=0`` and
    ``SGLANG_OPT_SM120_FP8_BLOCK_GEMV_FUSED_SWIGLU=0``) with per-shape ``N:K[:MAX_M]`` gating
    (``SGLANG_OPT_SM120_FP8_BLOCK_GEMV_SHAPES``) so only GPU-0-proven shapes/M override
    Phase 4 ``sm120_mxfp8_splitk`` / ``mm_mxfp8 auto:tun``.

Kernel sources: ``sm120_fp8_block_gemv_csrc/`` (JIT-built via ``torch.utils.cpp_extension``).
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Callable, Optional

import torch

logger = logging.getLogger(__name__)

_CSRC = Path(__file__).resolve().parent / "sm120_fp8_block_gemv_csrc"
_SUPPORTED_BLOCKS = ((32, 32), (128, 128))
_KERNEL_MAX_M = 64
_SLOT_AUTO = -1

_local = threading.local()
_PREALLOCATED_DEVICES: set[int] = set()
_PREALLOC_LOCK = threading.Lock()


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name, "")
    return int(v) if v.strip() else default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def enabled() -> bool:
    if getattr(_local, "off", False):
        return False
    return _env_bool("SGLANG_OPT_SM120_FP8_BLOCK_GEMV", False)


def swiglu_enabled() -> bool:
    if getattr(_local, "off", False):
        return False
    return _env_bool("SGLANG_OPT_SM120_FP8_BLOCK_GEMV_FUSED_SWIGLU", False)


@contextlib.contextmanager
def disabled():
    """Temporarily route calls to the fallback kernel (used for verify reference)."""
    prev = getattr(_local, "off", False)
    _local.off = True
    try:
        yield
    finally:
        _local.off = prev


@functools.lru_cache(maxsize=64)
def parse_shape_caps(
    spec: str, default_max_m: int
) -> Optional[dict[tuple[int, int], int]]:
    """Parse ``SGLANG_OPT_SM120_FP8_BLOCK_GEMV_SHAPES`` into ``{(N, K): max_m}``.

    Returns ``None`` when ``spec`` is empty or ``"all"`` (meaning every compatible
    shape is admitted up to ``default_max_m``). Entries accept ``N:K`` (uses
    ``default_max_m``) or ``N:K:MAX_M`` (per-shape M cap, clamped to ``[0, 64]``).
    """
    cleaned = spec.strip()
    if not cleaned or cleaned.lower() == "all":
        return None
    caps: dict[tuple[int, int], int] = {}
    for raw_item in cleaned.split(","):
        item = raw_item.strip()
        if not item:
            continue
        parts = [p.strip() for p in item.split(":")]
        if len(parts) == 2:
            n_val, k_val = int(parts[0]), int(parts[1])
            m_cap = default_max_m
        elif len(parts) == 3:
            n_val, k_val, m_cap = int(parts[0]), int(parts[1]), int(parts[2])
        else:
            raise ValueError(
                f"Invalid SGLANG_OPT_SM120_FP8_BLOCK_GEMV_SHAPES entry {item!r}; "
                "expected 'N:K' or 'N:K:MAX_M'"
            )
        caps[(n_val, k_val)] = max(0, min(m_cap, _KERNEL_MAX_M))
    return caps


def shape_max_m(n: int, k: int, *, for_swiglu: bool = False) -> int:
    """Return effective max M for ``(n, k)``, or ``0`` if excluded by shape gate."""
    if for_swiglu:
        base = max(0, min(_env_int("SGLANG_OPT_SM120_FP8_BLOCK_GEMV_SWIGLU_MAX_M", 16), _KERNEL_MAX_M))
        spec = os.environ.get("SGLANG_OPT_SM120_FP8_BLOCK_GEMV_SWIGLU_SHAPES", "")
    else:
        base = max(0, min(_env_int("SGLANG_OPT_SM120_FP8_BLOCK_GEMV_MAX_M", 16), _KERNEL_MAX_M))
        spec = os.environ.get("SGLANG_OPT_SM120_FP8_BLOCK_GEMV_SHAPES", "")
    caps = parse_shape_caps(spec, base)
    if caps is None:
        return base
    return caps.get((n, k), 0)


@functools.lru_cache(maxsize=None)
def _device_ok(index: int) -> bool:
    return torch.cuda.get_device_capability(index)[0] == 12


@functools.lru_cache(maxsize=1)
def _module():
    # Self-cleaning cross-block split-K (gridk > 1) is CUDA-Graph safe via
    # preallocate_split_state(); allow up to SGLANG_OPT_SM120_FP8_BLOCK_GEMV_MAX_GRIDK
    # (default 16) unless the caller explicitly pinned SM120GEMV_MAXGK.
    max_gk = max(1, _env_int("SGLANG_OPT_SM120_FP8_BLOCK_GEMV_MAX_GRIDK", 16))
    os.environ.setdefault("SM120GEMV_MAXGK", str(max_gk))
    from torch.utils.cpp_extension import load

    return load(
        name="sm120_fp8_block_gemv_120a",
        sources=[
            str(_CSRC / "binding.cpp"),
            str(_CSRC / "sm120_fp8_block_gemv.cu"),
        ],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-gencode=arch=compute_120a,code=sm_120a",
            "--expt-relaxed-constexpr",
        ],
        extra_cflags=["-O3", "-std=c++20"],
        verbose=False,
    )


def _prealloc_ws_floats() -> int:
    mb = max(1, _env_int("SGLANG_OPT_SM120_FP8_BLOCK_GEMV_PREALLOC_MB", 4))
    return (mb * 1024 * 1024) // 4


def _ensure_split_state(device_idx: int) -> None:
    """Ensure the full static per-device SplitState pool is pre-allocated outside capture."""
    if device_idx in _PREALLOCATED_DEVICES:
        return
    if torch.cuda.is_current_stream_capturing():
        return
    with _PREALLOC_LOCK:
        if device_idx in _PREALLOCATED_DEVICES:
            return
        _module().preallocate_split_state(device_idx, _prealloc_ws_floats(), _SLOT_AUTO)
        _PREALLOCATED_DEVICES.add(device_idx)


def warmup(device: Optional[int] = None) -> None:
    """Build/load the extension and preallocate the static split-K slot pool before capture."""
    if not (enabled() or swiglu_enabled()):
        return
    _module()
    if not torch.cuda.is_available():
        return
    dev = torch.cuda.current_device() if device is None else int(device)
    if not _device_ok(dev) or torch.cuda.is_current_stream_capturing():
        return
    _ensure_split_state(dev)


def _prepare(layer: torch.nn.Module, block_size) -> object:
    w = getattr(layer, "weight", None)
    s = getattr(layer, "weight_scale_inv", None)
    if (
        w is None
        or s is None
        or block_size is None
        or tuple(block_size) not in _SUPPORTED_BLOCKS
        or w.dtype != torch.float8_e4m3fn
        or w.dim() != 2
        or not w.is_contiguous()
        or not w.is_cuda
        or (w.data_ptr() % 32) != 0
        or not _device_ok(w.device.index)
        or s.dtype != torch.float32
        or s.dim() != 2
    ):
        return False
    n, k = w.shape
    bn, bk = int(block_size[0]), int(block_size[1])
    if n % 16 or k % 32 or s.shape[0] != -(-n // bn) or s.shape[1] != -(-k // bk):
        return False
    # Hardening (#176 1a): zero-copy when block_size == (32, 32) and contiguous
    # (0 B extra weight-scale VRAM, 0 extra launches across 40 layers).
    if bn == 32 and bk == 32:
        s32 = s if s.is_contiguous() else s.contiguous()
    else:
        s32 = (
            s.repeat_interleave(bn // 32, 0)
            .repeat_interleave(bk // 32, 1)[: -(-n // 32), : k // 32]
            .contiguous()
        )
    in_range = bool(((s32 >= 2.0**-117) & (s32 <= 2.0**7)).all().item())
    if _env_bool("SGLANG_OPT_SM120_FP8_BLOCK_GEMV_EXACT", False) or not in_range:
        mant, _ = torch.frexp(s32)
        exact = not (in_range and bool((mant == 0.5).all().item()))
    else:
        # Power-of-two (UE8M0) scales fold exactly into e4m3x2_to_bf16x2.
        exact = False
    return (s32, exact)


def _get_or_prepare_state(layer: torch.nn.Module, block_size) -> object:
    state = getattr(layer, "_sm120_fp8_block_gemv", None)
    if state is None:
        if torch.cuda.is_current_stream_capturing():
            return False  # never prepare inside capture (syncs); eager warmup runs first
        state = _prepare(layer, block_size)
        layer._sm120_fp8_block_gemv = state
        layer._sm120_fp8_block_gemv_checks = 0
    return state


def maybe_apply(
    layer: torch.nn.Module,
    x,
    block_size,
    bias: Optional[torch.Tensor],
    fallback: Optional[Callable[[], torch.Tensor]] = None,
) -> Optional[torch.Tensor]:
    """Run the SM120 FP8 block GEMV when ``(layer, x)`` satisfies the opt-in contract."""
    if (
        not enabled()
        or type(x) is not torch.Tensor
        or x.dtype != torch.bfloat16
        or x.dim() < 1
    ):
        return None
    w = getattr(layer, "weight", None)
    if w is None or w.dim() != 2:
        return None
    n, wk = w.shape
    k = x.shape[-1]
    if k != wk:
        return None
    m = x.numel() // k if k else 0
    max_m = shape_max_m(n, k, for_swiglu=False)
    if m < 1 or m > max_m:
        return None

    state = _get_or_prepare_state(layer, block_size)
    if state is False:
        return None
    s32, exact = state

    _ensure_split_state(w.device.index)
    x2 = x.reshape(m, k)
    if x2.stride(-1) != 1 or x2.stride(0) % 8 or (x2.data_ptr() % 16):
        x2 = x2.contiguous()
    path = _env_int("SGLANG_OPT_SM120_FP8_BLOCK_GEMV_PATH", 1)
    y = _module().fp8_block_linear(
        x2, w, s32, 0, 0.0, -1, -1, -1, -1, -1, exact, path, None, None, _SLOT_AUTO
    )
    if bias is not None:
        y = y + bias
    y = y.view(*x.shape[:-1], n)

    n_verify = _env_int("SGLANG_OPT_SM120_FP8_BLOCK_GEMV_VERIFY", 0)
    if (
        fallback is not None
        and getattr(layer, "_sm120_fp8_block_gemv_checks", 0) < n_verify
        and not torch.cuda.is_current_stream_capturing()
    ):
        layer._sm120_fp8_block_gemv_checks = (
            getattr(layer, "_sm120_fp8_block_gemv_checks", 0) + 1
        )
        ref = fallback().float()
        rel = ((y.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()
        msg = (
            f"SM120 FP8 block GEMV verify: M={m} N={n} K={k} exact={exact} "
            f"rel_max={rel:.3e}"
        )
        logger.info(msg)
        print(msg, file=sys.stderr, flush=True)
    return y


def maybe_apply_swiglu(
    gate_up_layer: torch.nn.Module,
    x,
    block_size,
    *,
    swiglu_limit: Optional[float] = None,
) -> Optional[torch.Tensor]:
    """Run fused ``gate_up_proj + (clamped) SwiGLU`` (``act=1``) on SM120.

    Matches ``SiluAndMulClampKernel`` when ``swiglu_limit`` is positive:
    ``g = min(gate, limit); u = clamp(up, -limit, limit); out = silu(g) * u``.
    Uses automatic per-stream split-K slot resolution (``slot=-1``) so concurrent
    multi-stream execution (``_forward_prepare_multi_stream``, ``OVERLAP_SHARED_EXPERT``)
    never shares workspace or counters across streams.
    """
    if (
        not swiglu_enabled()
        or type(x) is not torch.Tensor
        or x.dtype != torch.bfloat16
        or x.dim() < 1
    ):
        return None
    if swiglu_limit is not None and float(swiglu_limit) <= 0.0:
        return None
    if getattr(gate_up_layer, "bias", None) is not None:
        return None
    w = getattr(gate_up_layer, "weight", None)
    if w is None or w.dim() != 2:
        return None
    n, wk = w.shape
    k = x.shape[-1]
    if k != wk or (n % 32) != 0:
        return None
    m = x.numel() // k if k else 0
    max_m = shape_max_m(n, k, for_swiglu=True)
    if m < 1 or m > max_m:
        return None

    state = _get_or_prepare_state(gate_up_layer, block_size)
    if state is False:
        return None
    s32, exact = state

    _ensure_split_state(w.device.index)
    x2 = x.reshape(m, k)
    if x2.stride(-1) != 1 or x2.stride(0) % 8 or (x2.data_ptr() % 16):
        x2 = x2.contiguous()
    limit_f = 0.0 if swiglu_limit is None else float(swiglu_limit)
    path = _env_int("SGLANG_OPT_SM120_FP8_BLOCK_GEMV_PATH", 1)
    y = _module().fp8_block_linear(
        x2,
        w,
        s32,
        1,
        limit_f,
        -1,
        -1,
        -1,
        -1,
        -1,
        exact,
        path,
        None,
        None,
        _SLOT_AUTO,
    )
    return y.view(*x.shape[:-1], n // 2)
