"""Two-phase all-reduce for large (prefill-size) bf16 messages over PCIe:
bf16 reduce-scatter (NCCL, exact) followed by an int8 all-gather with per-128-element
absmax scales.  The all-gather phase moves ~0.52x the bytes of the bf16 one, so the
whole all-reduce moves ~0.76x the bytes of a ring all-reduce.

LOSSY: every reduced element is rounded once to int8 relative to the absmax of its
128-element block (max abs error = amax / 254).  All ranks dequantize the same bytes
(including their own shard), so the result is bitwise identical on every rank.

Enabled with SGLANG_INT8_AG_ALLREDUCE_MIN_TOKENS=<rows> (0/unset = off): bf16 all-reduces
with at least that many rows of the TP group take this path (decode stays on PCIe-IPC).
Not CUDA-graph aware; it is meant for eager prefill forwards.
"""

from typing import Callable, Optional

import torch
import triton
import triton.language as tl

QBLOCK = 128


@triton.jit
def _quant_int8_kernel(x_ptr, q_ptr, s_ptr, NB, QB: tl.constexpr, BPP: tl.constexpr):
    pid = tl.program_id(0)
    blk = pid * BPP + tl.arange(0, BPP)
    offs = blk[:, None] * QB + tl.arange(0, QB)[None, :]
    m = blk[:, None] < NB
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    scale = amax / 127.0
    inv = tl.where(amax > 0, 127.0 / amax, 0.0)
    q = x * inv[:, None]
    q = tl.where(q >= 0, q + 0.5, q - 0.5).to(tl.int32)  # round half away from zero
    q = tl.minimum(tl.maximum(q, -127), 127).to(tl.int8)
    tl.store(q_ptr + offs, q, mask=m)
    tl.store(s_ptr + blk, scale, mask=blk < NB)


@triton.jit
def _dequant_int8_kernel(
    g_ptr,  # uint8 [world, packed]
    out_ptr,  # bf16 [world * shard]
    NB_SHARD,  # blocks per shard
    packed_stride,  # bytes per rank row
    scale_off,  # byte offset of the scales inside a rank row
    QB: tl.constexpr,
    BPP: tl.constexpr,
):
    pid = tl.program_id(0)
    r = tl.program_id(1)
    blk = pid * BPP + tl.arange(0, BPP)
    mb = blk < NB_SHARD
    row = g_ptr + r.to(tl.int64) * packed_stride
    q = tl.load(
        row + blk[:, None] * QB + tl.arange(0, QB)[None, :], mask=mb[:, None], other=0
    ).to(tl.int8, bitcast=True)
    s = tl.load((row + scale_off).to(tl.pointer_type(tl.float32)) + blk, mask=mb, other=0.0)
    y = q.to(tl.float32) * s[:, None]
    o = out_ptr + r.to(tl.int64) * NB_SHARD * QB
    tl.store(
        o + blk[:, None] * QB + tl.arange(0, QB)[None, :],
        y.to(tl.bfloat16),
        mask=mb[:, None],
    )


_BPP = 8


def int8_ag_all_reduce(
    x: torch.Tensor,
    world: int,
    reduce_scatter: Callable[[torch.Tensor, torch.Tensor], None],
    all_gather: Callable[[torch.Tensor, torch.Tensor], None],
) -> torch.Tensor:
    """Out-of-place sum of bf16 x over `world` ranks.

    reduce_scatter(out_shard, inp_full) and all_gather(out_full, inp_shard) are
    NCCL-style tensor collectives over the group (dim-0 flat buffers).
    """
    assert x.dtype == torch.bfloat16
    n = x.numel()
    unit = world * QBLOCK
    padded = (n + unit - 1) // unit * unit
    flat = x.reshape(-1)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    if padded != n:
        buf = torch.zeros(padded, dtype=x.dtype, device=x.device)
        buf[:n].copy_(flat)
        flat = buf
    shard = padded // world
    nb = shard // QBLOCK
    red = torch.empty(shard, dtype=x.dtype, device=x.device)
    reduce_scatter(red, flat)
    # packed row: [shard int8 | nb fp32 scales], padded to 16 bytes
    scale_off = shard
    packed = (shard + 4 * nb + 15) // 16 * 16
    send = torch.empty(packed, dtype=torch.uint8, device=x.device)
    q = send[:shard].view(torch.int8)
    s = send[scale_off : scale_off + 4 * nb].view(torch.float32)
    grid = (triton.cdiv(nb, _BPP),)
    _quant_int8_kernel[grid](red, q, s, nb, QB=QBLOCK, BPP=_BPP, num_warps=4)
    gathered = torch.empty(world * packed, dtype=torch.uint8, device=x.device)
    all_gather(gathered, send)
    out = torch.empty(padded, dtype=x.dtype, device=x.device)
    _dequant_int8_kernel[(triton.cdiv(nb, _BPP), world)](
        gathered, out, nb, packed, scale_off, QB=QBLOCK, BPP=_BPP, num_warps=4
    )
    if padded != n:
        out = out[:n]
    return out.view(x.shape)


class Int8AgAllReduce:
    """Holds the group-specific collectives; see module docstring."""

    def __init__(
        self,
        world: int,
        min_rows: int,
        reduce_scatter: Callable[[torch.Tensor, torch.Tensor], None],
        all_gather: Callable[[torch.Tensor, torch.Tensor], None],
    ):
        self.world = world
        self.min_rows = min_rows
        self._rs = reduce_scatter
        self._ag = all_gather

    def should_use(self, x: torch.Tensor) -> bool:
        return (
            x.dtype == torch.bfloat16
            and x.dim() >= 2
            and x.shape[0] >= self.min_rows
            and x.is_cuda
        )

    def all_reduce(self, x: torch.Tensor, pynccl_comm=None) -> torch.Tensor:
        """Eager: torch.distributed collectives. Under CUDA-graph capture (breakable
        prefill graphs) torch.distributed is not capture-safe here, so the two
        collectives go through the group's PyNccl communicator instead."""
        if not torch.cuda.is_current_stream_capturing():
            return int8_ag_all_reduce(x, self.world, self._rs, self._ag)
        assert pynccl_comm is not None
        with pynccl_comm.change_state(enable=True):
            return int8_ag_all_reduce(
                x,
                self.world,
                lambda out, inp: pynccl_comm.reduce_scatter(out, inp),
                lambda out, inp: pynccl_comm.all_gather(out, inp),
            )


class FiPcieIpcRsAg:
    """FlashInfer PCIe-IPC reduce-scatter / all-gather over flat buffers, in the
    reduce_scatter(out, inp) / all_gather(out, inp) form int8_ag_all_reduce takes.
    Workspaces are built on the first call; every rank reaches it in the same order."""

    # Row widths of the 2-D views the FI kernels take; arbitrary, they only key tuning.
    _RS_HIDDEN = 128
    _AG_HIDDEN = 8

    def __init__(self, *, world: int, device_group, max_numel: int):
        self.world = world
        self.group = device_group
        self.max_numel = max_numel
        self.rs_ws = None
        self.ag_ws = None
        self.stream = None

    def fits(self, numel: int) -> bool:
        return numel <= self.max_numel

    def _ensure(self) -> None:
        if self.rs_ws is not None:
            return
        from flashinfer.comm.pcie_ipc_collectives.all_gather import (
            PcieIpcAllGatherWorkspace,
        )
        from flashinfer.comm.pcie_ipc_collectives.reduce_scatter import (
            PcieIpcReduceScatterWorkspace,
        )

        shard = self.max_numel // self.world
        packed_bf16 = (shard + 4 * (shard // QBLOCK) + 15) // 16 * 16 // 2
        self.rs_ws = PcieIpcReduceScatterWorkspace(self.group, max_numel=shard)
        self.ag_ws = PcieIpcAllGatherWorkspace(self.group, max_numel=packed_bf16)

    def _bind(self) -> None:
        stream = torch.cuda.current_stream()
        if stream != self.stream:
            self.rs_ws.rebind_stream()
            self.ag_ws.rebind_stream()
            self.stream = stream

    def reduce_scatter(self, out: torch.Tensor, inp: torch.Tensor) -> None:
        self._ensure()
        self._bind()
        self.rs_ws.reduce_scatter(
            inp.view(-1, self._RS_HIDDEN), out=out.view(-1, self._RS_HIDDEN)
        )

    def all_gather(self, out: torch.Tensor, inp: torch.Tensor) -> None:
        # The packed int8+scale rows travel as bf16 bit patterns; AG only copies.
        self._ensure()
        self._bind()
        self.ag_ws.all_gather(
            inp.view(torch.bfloat16).view(-1, self._AG_HIDDEN),
            out=out.view(torch.bfloat16).view(-1, self._AG_HIDDEN),
        )


class _Int8AgAllReduceFi(Int8AgAllReduce):
    """FI PCIe-IPC transport for eager reductions within the workspace; NCCL otherwise."""

    def __init__(self, *, world, min_rows, nccl_rs, nccl_ag, fi: FiPcieIpcRsAg):
        super().__init__(world, min_rows, nccl_rs, nccl_ag)
        self._fi = fi

    def all_reduce(self, x: torch.Tensor, pynccl_comm=None) -> torch.Tensor:
        if torch.cuda.is_current_stream_capturing() or not self._fi.fits(x.numel()):
            return super().all_reduce(x, pynccl_comm)
        return int8_ag_all_reduce(
            x, self.world, self._fi.reduce_scatter, self._fi.all_gather
        )


def maybe_create(world: int, device_group, pynccl_comm=None) -> Optional[Int8AgAllReduce]:
    from sglang.srt.environ import envs

    min_rows = envs.SGLANG_INT8_AG_ALLREDUCE_MIN_TOKENS.get()
    if not min_rows or world <= 1:
        return None
    import torch.distributed as dist

    def rs(out, inp):
        dist.reduce_scatter_tensor(out, inp, group=device_group)

    def ag(out, inp):
        dist.all_gather_into_tensor(out, inp, group=device_group)

    backend = envs.SGLANG_INT8_AG_ALLREDUCE_BACKEND.get()
    if backend == "fi":
        # 5120 = DeepSeek-V4 hidden; only sizes the workspace, larger inputs use NCCL.
        max_numel = envs.SGLANG_INT8_AG_ALLREDUCE_FI_MAX_TOKENS.get() * 5120
        fi = FiPcieIpcRsAg(world=world, device_group=device_group, max_numel=max_numel)
        return _Int8AgAllReduceFi(
            world=world, min_rows=min_rows, nccl_rs=rs, nccl_ag=ag, fi=fi
        )
    if backend != "nccl":
        raise ValueError(f"SGLANG_INT8_AG_ALLREDUCE_BACKEND={backend!r}: use nccl or fi")
    return Int8AgAllReduce(world, min_rows, rs, ag)


@triton.jit
def _dequant_sum_int8_kernel(
    g_ptr,  # uint8 [world, packed]; rank r's row holds its partial of this shard
    out_ptr,  # bf16 [shard]
    NB_SHARD,
    packed_stride,
    scale_off,
    WORLD: tl.constexpr,
    QB: tl.constexpr,
    BPP: tl.constexpr,
):
    pid = tl.program_id(0)
    blk = pid * BPP + tl.arange(0, BPP)
    mb = blk < NB_SHARD
    acc = tl.zeros([BPP, QB], dtype=tl.float32)
    for r in tl.static_range(WORLD):
        row = g_ptr + r * packed_stride
        q = tl.load(
            row + blk[:, None] * QB + tl.arange(0, QB)[None, :],
            mask=mb[:, None],
            other=0,
        ).to(tl.int8, bitcast=True)
        s = tl.load(
            (row + scale_off).to(tl.pointer_type(tl.float32)) + blk, mask=mb, other=0.0
        )
        acc += q.to(tl.float32) * s[:, None]
    tl.store(
        out_ptr + blk[:, None] * QB + tl.arange(0, QB)[None, :],
        acc.to(tl.bfloat16),
        mask=mb[:, None],
    )


def _pack_int8(x_flat: torch.Tensor, parts: int):
    """Quantize x_flat (parts equal shards) into [parts, packed] uint8 rows."""
    shard = x_flat.numel() // parts
    nb = shard // QBLOCK
    packed = (shard + 4 * nb + 15) // 16 * 16
    buf = torch.empty((parts, packed), dtype=torch.uint8, device=x_flat.device)
    for p in range(parts):
        q = buf[p, :shard].view(torch.int8)
        s = buf[p, shard : shard + 4 * nb].view(torch.float32)
        _quant_int8_kernel[(triton.cdiv(nb, _BPP),)](
            x_flat[p * shard : (p + 1) * shard], q, s, nb, QB=QBLOCK, BPP=_BPP, num_warps=4
        )
    return buf, shard, nb, packed


def int8_a2a_ag_all_reduce(x, world, all_to_all, all_gather):
    """Both phases in int8: all-to-all of quantized partials, local fp32 sum, int8 all-gather."""
    n = x.numel()
    unit = world * QBLOCK
    assert n % unit == 0
    flat = x.reshape(-1).contiguous()
    send, shard, nb, packed = _pack_int8(flat, world)
    recv = torch.empty_like(send)
    all_to_all(recv.view(-1), send.view(-1))
    red = torch.empty(shard, dtype=x.dtype, device=x.device)
    _dequant_sum_int8_kernel[(triton.cdiv(nb, _BPP),)](
        recv, red, nb, packed, shard, WORLD=world, QB=QBLOCK, BPP=_BPP, num_warps=4
    )
    send2, _, _, _ = _pack_int8(red, 1)
    gathered = torch.empty(world * packed, dtype=torch.uint8, device=x.device)
    all_gather(gathered, send2.view(-1))
    out = torch.empty(n, dtype=x.dtype, device=x.device)
    _dequant_int8_kernel[(triton.cdiv(nb, _BPP), world)](
        gathered, out, nb, packed, shard, QB=QBLOCK, BPP=_BPP, num_warps=4
    )
    return out.view(x.shape)
