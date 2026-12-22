"""SM120 small-M block-FP8 linear (W8A16) for decode-sized batches.

``out[M, N] = x[M, K] @ (w * s)[N, K]^T`` for M <= SGLANG_OPT_SM120_FP8_BLOCK_GEMV_MAX_M (default 16):
bf16 activations and output, e4m3 weights, fp32 block scales with 32x32 or 128x128 blocks
(128x128 scales are expanded once per layer to 32x32, which is exact). The FP8 -> BF16
weight dequantization is exact and the block scale is folded into it: power-of-two (UE8M0)
scales exactly, other fp32 scales rounded to BF16 (<= ~2^-7 relative error per weight; set
SGLANG_OPT_SM120_FP8_BLOCK_GEMV_EXACT=1 for fp32 scales applied per 32-wide K block, slower).
Activations are not quantized.

Opt-in: SGLANG_OPT_SM120_FP8_BLOCK_GEMV=1 (SM120 / SM121 only). Every call that does not
match the contract returns None and the caller keeps its existing kernel.
SGLANG_OPT_SM120_FP8_BLOCK_GEMV_VERIFY=N compares the first N eager (non-graph) calls per
layer against the caller's kernel and logs the relative error.

Kernel sources: sm120_fp8_block_gemv_csrc/ (JIT-built with torch.utils.cpp_extension).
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
_PATH_BF16 = 1


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name, "")
    return int(v) if v.strip() else default


_local = threading.local()


def enabled() -> bool:
    if getattr(_local, "off", False):
        return False
    return os.environ.get("SGLANG_OPT_SM120_FP8_BLOCK_GEMV", "0") == "1"


@contextlib.contextmanager
def disabled():
    """Temporarily route calls to the existing kernel (used for the verify reference)."""
    prev = getattr(_local, "off", False)
    _local.off = True
    try:
        yield
    finally:
        _local.off = prev


@functools.lru_cache(maxsize=None)
def _device_ok(index: int) -> bool:
    return torch.cuda.get_device_capability(index)[0] == 12


@functools.lru_cache(maxsize=1)
def _module():
    # Cross-block split-K uses a persistent workspace that must not be (re)allocated
    # during CUDA-graph capture; decode runs without it (SM120GEMV_MAXGK=1).
    os.environ.setdefault("SM120GEMV_MAXGK", "1")
    from torch.utils.cpp_extension import load

    return load(
        name="sm120_fp8_block_gemv_120a",
        sources=[str(_CSRC / "binding.cpp"), str(_CSRC / "sm120_fp8_block_gemv.cu")],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "--expt-relaxed-constexpr"],
        extra_cflags=["-O3", "-std=c++20"],
        verbose=False,
    )


def warmup() -> None:
    """Build/load the extension ahead of time (e.g. before CUDA-graph capture)."""
    if enabled():
        _module()


def _prepare(layer: torch.nn.Module, block_size) -> object:
    w = layer.weight
    s = layer.weight_scale_inv
    if (
        block_size is None
        or tuple(block_size) not in _SUPPORTED_BLOCKS
        or w.dtype != torch.float8_e4m3fn
        or w.dim() != 2
        or not w.is_contiguous()
        or not w.is_cuda
        or not _device_ok(w.device.index)
        or s.dtype != torch.float32
        or s.dim() != 2
    ):
        return False
    n, k = w.shape
    bn, bk = block_size
    if n % 16 or k % 32 or s.shape[0] != -(-n // bn) or s.shape[1] != -(-k // bk):
        return False
    s32 = s.repeat_interleave(bn // 32, 0).repeat_interleave(bk // 32, 1)[: -(-n // 32), : k // 32].contiguous()
    in_range = bool(((s32 >= 2.0**-117) & (s32 <= 2.0**7)).all().item())
    if os.environ.get("SGLANG_OPT_SM120_FP8_BLOCK_GEMV_EXACT", "0") == "1" or not in_range:
        mant, _ = torch.frexp(s32)
        exact = not (in_range and bool((mant == 0.5).all().item()))
    else:
        # Fast path for any scale in range: the scale is folded into the exact FP8 -> BF16 dequant
        # multiplier. Power-of-two (UE8M0) scales stay exact; other fp32 scales are rounded to BF16,
        # so each dequantized weight carries <= ~2^-7 relative error (the stock W8A8 path quantizes
        # activations to E4M3, up to 2^-4). SGLANG_OPT_SM120_FP8_BLOCK_GEMV_EXACT=1 applies fp32
        # scales after each 32-wide K block instead (slower).
        exact = False
    return (s32, exact)


def maybe_apply(
    layer: torch.nn.Module,
    x,
    block_size,
    bias: Optional[torch.Tensor],
    fallback: Optional[Callable[[], torch.Tensor]] = None,
) -> Optional[torch.Tensor]:
    """Run the SM120 kernel when the call fits its contract, else return None."""
    if not enabled() or not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16 or x.dim() < 1:
        return None
    k = x.shape[-1]
    m = x.numel() // k if k else 0
    if m < 1 or m > _env_int("SGLANG_OPT_SM120_FP8_BLOCK_GEMV_MAX_M", 16):
        return None
    state = getattr(layer, "_sm120_fp8_block_gemv", None)
    if state is None:
        if torch.cuda.is_current_stream_capturing():
            return None  # never prepare inside a capture (it syncs); eager warmup runs first
        state = _prepare(layer, block_size)
        layer._sm120_fp8_block_gemv = state
        layer._sm120_fp8_block_gemv_checks = 0
    if state is False:
        return None
    s32, exact = state
    w = layer.weight
    if k != w.shape[1]:
        return None
    x2 = x.reshape(m, k)
    if x2.stride(-1) != 1 or x2.stride(0) % 8:
        x2 = x2.contiguous()
    y = _module().fp8_block_linear(x2, w, s32, 0, 0.0, -1, -1, -1, -1, -1, exact, _PATH_BF16, None, None)
    if bias is not None:
        y = y + bias
    y = y.view(*x.shape[:-1], w.shape[0])
    n_verify = _env_int("SGLANG_OPT_SM120_FP8_BLOCK_GEMV_VERIFY", 0)
    if (
        fallback is not None
        and layer._sm120_fp8_block_gemv_checks < n_verify
        and not torch.cuda.is_current_stream_capturing()
    ):
        layer._sm120_fp8_block_gemv_checks += 1
        ref = fallback().float()
        rel = ((y.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()
        msg = f"SM120 FP8 block GEMV verify: M={m} N={w.shape[0]} K={k} exact={exact} rel_max={rel:.3e}"
        logger.info(msg)
        print(msg, file=sys.stderr, flush=True)
    return y
