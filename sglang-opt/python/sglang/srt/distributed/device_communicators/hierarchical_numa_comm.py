"""2-Stage Hierarchical NUMA DP8 Collectives (Zero Cross-UPI PCIe P2P).

On dual-socket PCIe-only 8-GPU hosts (e.g. 2 NUMA sockets x 4 GPUs: {0,1,2,3}
and {4,5,6,7} with NCCL_P2P_LEVEL=NODE), standard 8-rank NCCL ring AllGather
and ReduceScatter cross the host SHM/UPI link across 7 ring hops.

This communicator splits both fixed-size collectives into two stages:

1. **Hierarchical AllGather** (Dispatch, e.g. BF16 5120 or routed-MXFP8 2664):
   - Stage 1 (Cross-NUMA paired twins {k, k+4}, 2-rank NCCL NODE SHM):
     Each rank sends ONLY 1x local shard across UPI (information-theoretic
     minimum, 1 hop instead of 7). Output ``pair_buf`` has shape ``[2*L, D]``.
   - Stage 2 (Intra-NUMA 4-rank FlashInfer PcieIpcAllGatherWorkspace on
     {0,1,2,3} and {4,5,6,7}): direct intra-NUMA PCIe Gen5 P2P (zero cross-UPI
     P2P risk!). Output ``[4, 2, L, D]`` is transposed in ~3.5 us to canonical
     rank order ``[2, 4, L, D]``.

2. **Hierarchical ReduceScatter** (Combine, BF16 5120):
   - Reorder canonical ``[2, 4, L, D]`` to pair-major ``[4, 2, L, D]`` (~6.9 us).
   - Stage 1 (Intra-NUMA 4-rank FlashInfer PcieIpcReduceScatterWorkspace on
     {0,1,2,3} and {4,5,6,7}): direct intra-NUMA PCIe Gen5 P2P reduces to
     ``pair_partial`` ``[2*L, D]`` = ``[island_sum(k), island_sum(k+4)]``.
   - Stage 2 (Cross-NUMA paired twins {k, k+4}, 2-rank NCCL NODE SHM):
     Reduces ``pair_partial`` to final 8-rank sum ``[L, D]`` in 1 hop with 1x
     cross-UPI traffic.

Strictly opt-in via ``SGLANG_ENABLE_HIERARCHICAL_NUMA_DP_COMM=1``.
"""

from __future__ import annotations

from contextlib import contextmanager
import logging
import os
import socket
from typing import Any, List, NamedTuple, Optional, Tuple

import torch
import torch.distributed as dist

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_DEFAULT_TUNE_BATCHES = (2, 4, 8, 12, 16, 24, 32, 36, 48, 64, 72, 96, 128, 144, 192, 256, 288, 384, 512, 576, 768, 1024)
_SUPPORTED_ISLAND_SIZES = (2, 4, 8)


def _is_cuda_stream_capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except (RuntimeError, getattr(torch, "AcceleratorError", RuntimeError)):
        return False


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    a_start = a.data_ptr()
    a_end = a_start + a.numel() * a.element_size()
    b_start = b.data_ptr()
    b_end = b_start + b.numel() * b.element_size()
    return a_start < b_end and b_start < a_end


def _host_identity() -> str:
    for path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            with open(path) as f:
                val = f.read().strip()
            if val:
                return val
        except OSError:
            continue
    return socket.gethostname()


def _gpu_numa_node(device: Optional[torch.device] = None) -> int:
    override = os.environ.get("SGLANG_HIERARCHICAL_NUMA_NODE", "").strip()
    if override:
        try:
            return max(0, int(override))
        except ValueError:
            pass
    try:
        dev = torch.cuda.current_device() if device is None else device
        props = torch.cuda.get_device_properties(dev)
        pci = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        with open(f"/sys/bus/pci/devices/{pci}/numa_node") as f:
            return max(0, int(f.read().strip()))
    except Exception:
        return 0


def eligible_hierarchical_group(
    *,
    group_name: Optional[str],
    world_size: int,
    deterministic: bool = False,
) -> bool:
    """Whether a GroupCoordinator may attach a HierarchicalNumaCommunicator."""
    if not envs.SGLANG_ENABLE_HIERARCHICAL_NUMA_DP_COMM.get():
        return False
    if deterministic:
        return False
    if world_size < 4 or world_size % 2 != 0 or (world_size // 2) not in _SUPPORTED_ISLAND_SIZES:
        return False
    return group_name == "tp"


def _discover_two_island_topology(
    cpu_group,
    world_size: int,
    rank: int,
    host_id: str,
    numa_node: int,
) -> Optional[Tuple[list[list[int]], list[list[int]], int, int]]:
    """Verify single-host 2-equal-contiguous-NUMA-island topology.

    Returns ``(intra_subgroups, cross_pair_subgroups, island_idx, local_idx)``
    when ranks ``[0..K-1]`` share one NUMA node and ranks ``[K..2K-1]`` share a
    second distinct NUMA node on the same host (``K = world_size // 2`` in
    ``{2, 4, 8}``, matching FlashInfer PCIe-IPC supported world sizes).
    Otherwise returns ``None`` so the caller falls back cleanly to NCCL.
    """
    if world_size < 4 or world_size % 2 != 0:
        return None
    k = world_size // 2
    if k not in _SUPPORTED_ISLAND_SIZES:
        return None
    all_info = [None] * world_size
    dist.all_gather_object(all_info, (host_id, int(numa_node)), group=cpu_group)
    hosts = {h for h, _ in all_info}
    if len(hosts) != 1:
        return None
    first_half = {n for _, n in all_info[:k]}
    second_half = {n for _, n in all_info[k:]}
    if len(first_half) != 1 or len(second_half) != 1 or first_half == second_half:
        return None
    intra_subgroups = [list(range(0, k)), list(range(k, world_size))]
    cross_pair_subgroups = [[i, i + k] for i in range(k)]
    return intra_subgroups, cross_pair_subgroups, rank // k, rank % k


def _tune_batches_for(max_rows: int) -> Tuple[int, ...]:
    batches = tuple(b for b in _DEFAULT_TUNE_BATCHES if b <= max_rows)
    return batches or (max(1, max_rows),)


class SparseRsHint(NamedTuple):
    """One-shot MoE routing metadata enabling bit-exact sparse active-row IPC RS."""

    topk_ids: torch.Tensor  # [world * L, top_k] contiguous int32 CUDA tensor
    ep_start: int
    ep_end: int


class HierarchicalNumaCommunicator:
    """2-stage intra-NUMA FlashInfer PCIe-IPC + paired cross-NUMA NCCL/Pinned-SHM."""

    supports_skip_ag_transpose: bool = True

    def __init__(
        self,
        *,
        tp_ranks: list[int],
        device_group,
        cpu_group,
        device: torch.device,
        local_rank: int,
        rank_in_group: int,
        world_size: int,
        deterministic: bool = False,
    ) -> None:
        self.disabled = True
        self._device = device
        self._cpu_group = cpu_group
        self.world_size = int(world_size)
        self.rank_in_group = int(rank_in_group)
        self.island_size = world_size // 2
        self._ag_enabled = bool(envs.SGLANG_HIERARCHICAL_NUMA_AG.get())
        self._rs_enabled = bool(envs.SGLANG_HIERARCHICAL_NUMA_RS.get())
        self._ag_ws: Optional[Any] = None
        self._rs_ws: Optional[Any] = None
        self._shm_pair_ws: Optional[Any] = None
        self._shm_dma_ws: Optional[Any] = None
        self._sparse_rs_ws: Optional[Any] = None
        self._sparse_ag_ws: Optional[Any] = None
        self._sparse_rs_hint: Optional[SparseRsHint] = None
        self._ag_bound_stream: Optional[Any] = None
        self._rs_bound_stream: Optional[Any] = None
        self._p2_rs_bound_stream: Optional[Any] = None
        self._shm_bound_stream: Optional[Any] = None
        self._p3_shm_stream: Optional[torch.cuda.Stream] = None
        self._p3_ev_ag_start: Optional[torch.cuda.Event] = None
        self._p3_ev_ag_shm_done: Optional[torch.cuda.Event] = None
        self._p3_ev_ag_a1: List[torch.cuda.Event] = []
        self._p3_ev_ag_a2: List[torch.cuda.Event] = []
        self._p3_ev_rs_s1: List[torch.cuda.Event] = []
        self._p3_ev_rs_s2: List[torch.cuda.Event] = []
        self._p3_dummy_u8: Optional[torch.Tensor] = None
        self._p3_dummy_bf16: Optional[torch.Tensor] = None
        self._p3_ag_peer_rx_b: List[torch.Tensor] = []
        self._p3_rs_pp_b: List[torch.Tensor] = []
        self._p3_rs_rx_sc: List[torch.Tensor] = []
        self._ag_max_intra_numel: int = 0
        self._ag_max_local_rows: int = 0
        self._rs_max_intra_numel: int = 0
        self._ag_ws_cls: Optional[Any] = None
        self._rs_ws_cls: Optional[Any] = None
        self.intra_group: Optional[Any] = None
        self.cross_pair_group: Optional[Any] = None
        self.island_idx: int = 0
        self.local_idx: int = 0
        self._numa_node: int = 0

        if deterministic or (not self._ag_enabled and not self._rs_enabled):
            return

        self._numa_node = _gpu_numa_node(device)
        topo = _discover_two_island_topology(
            cpu_group,
            self.world_size,
            self.rank_in_group,
            _host_identity(),
            self._numa_node,
        )
        if topo is None:
            logger.info(
                "Hierarchical NUMA DP comm disabled: topology is not two equal "
                "contiguous NUMA islands on one host (world=%d).",
                self.world_size,
            )
            return

        intra_local, pair_local, self.island_idx, self.local_idx = topo

        try:
            from flashinfer.comm import (
                PcieIpcAllGatherWorkspace,
                PcieIpcReduceScatterWorkspace,
            )
        except Exception as e:
            logger.warning(
                "Hierarchical NUMA DP comm unavailable: FlashInfer PCIe-IPC "
                "AG/RS workspaces not importable (%s).",
                e,
            )
            return

        self._ag_ws_cls = PcieIpcAllGatherWorkspace
        self._rs_ws_cls = PcieIpcReduceScatterWorkspace

        from sglang.srt.distributed.parallel_state import init_model_parallel_group

        backend = dist.get_backend(device_group)
        global_intra = [[tp_ranks[r] for r in grp] for grp in intra_local]
        global_pairs = [[tp_ranks[r] for r in grp] for grp in pair_local]

        # Deterministic creation order across all ranks prevents collective deadlock.
        self.intra_group = init_model_parallel_group(
            global_intra,
            local_rank=local_rank,
            backend=backend,
            use_custom_allreduce=False,
            group_name="hier_intra_numa",
        )
        self.cross_pair_group = init_model_parallel_group(
            global_pairs,
            local_rank=local_rank,
            backend=backend,
            use_custom_allreduce=False,
            group_name="hier_cross_pair",
        )
        self.disabled = False
        if self.rank_in_group == 0:
            logger.info(
                "Hierarchical NUMA DP comm initialized: intra=%s pairs=%s ag=%s rs=%s",
                intra_local,
                pair_local,
                self._ag_enabled,
                self._rs_enabled,
            )

    def prepare(self, *, hidden: int, max_rows: Optional[int] = None) -> None:
        """Build intra-NUMA PCIe-IPC workspaces and warm up cross-NUMA NCCL pairs."""
        if self.disabled or _is_cuda_stream_capturing():
            return
        cap_rows = max(1, int(envs.SGLANG_HIERARCHICAL_NUMA_MAX_TOKENS.get()))
        local_rows = min(max_rows, cap_rows) if (max_rows and max_rows > 0) else cap_rows
        local_rows = max(local_rows, min(128, cap_rows))
        intra_rows = 2 * local_rows
        max_intra_numel = intra_rows * int(hidden)
        tune_batches = _tune_batches_for(intra_rows)

        extra_hiddens = [int(hidden)]
        # Cover dp_gather_mxfp8 (2640), DSpark draft routed_mxfp8_gather (top_k=3 -> 2656),
        # and target routed_mxfp8_gather (top_k=6 -> 2664) at H=5120.
        dp_mxfp8_w = ((hidden + hidden // 32 + 15) // 16 * 16) // 2
        draft_routed_mxfp8_w = ((hidden + hidden // 32 + 24 + 15) // 16 * 16) // 2
        routed_mxfp8_w = ((hidden + hidden // 32 + 48 + 15) // 16 * 16) // 2
        for w in (dp_mxfp8_w, draft_routed_mxfp8_w, routed_mxfp8_w):
            if w > 0 and w not in extra_hiddens:
                extra_hiddens.append(w)

        if self._ag_enabled and self._ag_ws is None and self._ag_ws_cls is not None:
            ws = self._ag_ws_cls(
                group=self.intra_group.device_group,
                max_numel=max_intra_numel,
                dtype=torch.bfloat16,
                tune_batches=tune_batches,
            )
            try:
                ws.tune(extra_hiddens)
            except Exception as e:
                logger.warning(
                    "Hierarchical NUMA intra-AG autotune failed (%s); keeping seed policy.",
                    e,
                )
            self._ag_ws = ws
            self._ag_max_intra_numel = int(getattr(ws, "max_numel", max_intra_numel))
            self._ag_max_local_rows = int(local_rows)
            self._ag_bound_stream = torch.cuda.current_stream(self._device)

        if self._rs_enabled and self._rs_ws is None and self._rs_ws_cls is not None:
            ws = self._rs_ws_cls(
                group=self.intra_group.device_group,
                max_numel=max_intra_numel,
                dtype=torch.bfloat16,
                tune_batches=tune_batches,
            )
            try:
                ws.tune([int(hidden)])
            except Exception as e:
                logger.warning(
                    "Hierarchical NUMA intra-RS autotune failed (%s); keeping seed policy.",
                    e,
                )
            self._rs_ws = ws
            self._rs_max_intra_numel = int(getattr(ws, "max_numel", max_intra_numel))
            self._rs_bound_stream = torch.cuda.current_stream(self._device)

        # Warm up 2-rank cross-NUMA NCCL communicator eagerly so channels are
        # initialized before any CUDA graph capture begins.
        if self.cross_pair_group is not None:
            w_in = torch.zeros((1, hidden), dtype=torch.bfloat16, device=self._device)
            w_pair = torch.zeros((2, hidden), dtype=torch.bfloat16, device=self._device)
            self.cross_pair_group.all_gather_into_tensor(w_pair, w_in)
            self.cross_pair_group.reduce_scatter_tensor(w_in, w_pair)
            torch.cuda.synchronize(self._device)

        # Optional SM120 Phase 2 / Phase 3 CUDA JIT workspaces (strictly opt-in, default OFF).
        want_p3_ag = bool(
            envs.SGLANG_SM120_SPARSE_IPC_AG.get()
            or envs.SGLANG_SM120_VARLEN_HIER_PREFILL.get()
        )
        want_p3_dma = bool(
            envs.SGLANG_SM120_PREFILL_DMA_SHM.get()
            or envs.SGLANG_SM120_VARLEN_HIER_PREFILL.get()
        )
        want_shm_pair = bool(envs.SGLANG_SM120_HIER_SHM_PAIR.get() or want_p3_ag)
        want_sparse_rs = bool(
            envs.SGLANG_SM120_SPARSE_IPC_RS.get()
            or envs.SGLANG_SM120_SPARSE_PREFILL_RS.get()
            or envs.SGLANG_SM120_PIPELINED_PREFILL_RS.get()
            or envs.SGLANG_SM120_VARLEN_HIER_PREFILL.get()
        )
        if (
            (want_shm_pair or want_sparse_rs or want_p3_ag or want_p3_dma)
            and self.world_size == 8
            and self.island_size == 4
            and (int(hidden) * 2) % 16 == 0
        ):
            self._prepare_p2_workspaces(
                hidden=int(hidden),
                local_rows=local_rows,
                max_ag_row_bytes=max(routed_mxfp8_w * 2, draft_routed_mxfp8_w * 2, 5376),
                want_shm_pair=want_shm_pair,
                want_sparse_rs=want_sparse_rs,
                want_p3_ag=want_p3_ag,
                want_p3_dma=want_p3_dma,
            )

    def _prepare_p2_workspaces(
        self,
        *,
        hidden: int,
        local_rows: int,
        max_ag_row_bytes: int = 5376,
        want_shm_pair: bool,
        want_sparse_rs: bool,
        want_p3_ag: bool = False,
        want_p3_dma: bool = False,
    ) -> None:
        from sglang.srt.distributed.device_communicators.sm120_p2_comm import (
            IntraNumaSparseIpcAgWorkspace,
            IntraNumaSparseIpcWorkspace,
            PinnedShmPairWorkspace,
            load_sm120_p2_comm_ext,
        )

        try:
            ext = load_sm120_p2_comm_ext(
                rank_in_group=self.rank_in_group, sync_group=self._cpu_group
            )
        except Exception as e:
            logger.warning(
                "SM120 Phase 2 CUDA JIT comm build failed (%s); falling back to FlashInfer + NCCL.",
                e,
            )
            return

        if want_shm_pair and self._shm_pair_ws is None and self.cross_pair_group is not None:
            ws = None
            ok = False
            try:
                ws = PinnedShmPairWorkspace(
                    ext,
                    self.cross_pair_group.cpu_group,
                    island_idx=self.island_idx,
                    pair_id=self.local_idx,
                    numa_node=self._numa_node,
                    device=self._device,
                    max_shard_bytes=local_rows * hidden * 2,
                )
                # Eager warmup before CUDA Graph capture.
                w_in = torch.zeros((1, hidden), dtype=torch.bfloat16, device=self._device)
                w_pair = torch.zeros((2, hidden), dtype=torch.bfloat16, device=self._device)
                write_remote = bool(envs.SGLANG_SM120_HIER_SHM_WRITE_REMOTE.get())
                ws.all_gather(w_pair, w_in, write_remote=write_remote)
                ws.reduce_scatter(w_in, w_pair, write_remote=write_remote)
                torch.cuda.synchronize(self._device)
                ok = True
            except Exception as e:
                logger.warning(
                    "SM120 PinnedShmPairWorkspace init failed (%s); using 2-rank NCCL.",
                    e,
                )
            all_ok = [False] * self.world_size
            dist.all_gather_object(all_ok, ok, group=self._cpu_group)
            if all(all_ok) and ws is not None:
                self._shm_pair_ws = ws
                self._shm_bound_stream = torch.cuda.current_stream(self._device)
            elif ws is not None:
                ws.destroy()

        if (
            want_sparse_rs
            and self._rs_enabled
            and self._sparse_rs_ws is None
            and self.intra_group is not None
        ):
            ws = None
            ok = False
            try:
                ws = IntraNumaSparseIpcWorkspace(
                    ext,
                    self.intra_group.cpu_group,
                    local_rank=self.local_idx,
                    device=self._device,
                    max_chunk_rows=local_rows,
                    hidden_bf16=hidden,
                )
                # Eager warmup before CUDA Graph capture.
                w_inp = torch.zeros((8, hidden), dtype=torch.bfloat16, device=self._device)
                w_ids = torch.zeros((8, 1), dtype=torch.int32, device=self._device)
                w_out = torch.zeros((2, hidden), dtype=torch.bfloat16, device=self._device)
                variant = (
                    1
                    if envs.SGLANG_SM120_SPARSE_IPC_RS_VARIANT.get().strip().lower()
                    == "pix"
                    else 0
                )
                ws.reduce_scatter(
                    w_out, w_inp, w_ids, ep_start=0, ep_end=1, variant=variant
                )
                torch.cuda.synchronize(self._device)
                ok = True
            except Exception as e:
                logger.warning(
                    "SM120 IntraNumaSparseIpcWorkspace init failed (%s); using dense FlashInfer RS.",
                    e,
                )
            all_ok = [False] * self.world_size
            dist.all_gather_object(all_ok, ok, group=self._cpu_group)
            if all(all_ok) and ws is not None:
                self._sparse_rs_ws = ws
                self._p2_rs_bound_stream = torch.cuda.current_stream(self._device)
            elif ws is not None:
                ws.destroy()

        # Phase 3 dedicated DMA cross-NUMA SHM workspace (isolated from Decode CUDA Graph epochs).
        if want_p3_dma and self._shm_dma_ws is None and self.cross_pair_group is not None:
            ws = None
            ok = False
            try:
                ws = PinnedShmPairWorkspace(
                    ext,
                    self.cross_pair_group.cpu_group,
                    island_idx=self.island_idx,
                    pair_id=self.local_idx,
                    numa_node=self._numa_node,
                    device=self._device,
                    max_shard_bytes=local_rows * hidden * 2,
                )
                w_in = torch.zeros((1, hidden), dtype=torch.bfloat16, device=self._device)
                w_pair = torch.zeros((2, hidden), dtype=torch.bfloat16, device=self._device)
                w_sc = torch.zeros((1, hidden), dtype=torch.bfloat16, device=self._device)
                write_remote = bool(envs.SGLANG_SM120_HIER_SHM_WRITE_REMOTE.get())
                ws.dma_all_gather_varlen(
                    w_sc, w_in, bytes_self=hidden * 2, bytes_peer=hidden * 2, write_remote=write_remote
                )
                ws.dma_reduce_scatter_varlen(
                    w_in, w_pair, w_sc, rows_self=1, rows_peer=1, row_bytes=hidden * 2, write_remote=write_remote
                )
                torch.cuda.synchronize(self._device)
                ok = True
            except Exception as e:
                logger.warning("SM120 Phase 3 DMA SHM workspace init failed (%s).", e)
            all_ok = [False] * self.world_size
            dist.all_gather_object(all_ok, ok, group=self._cpu_group)
            if all(all_ok) and ws is not None:
                self._shm_dma_ws = ws
            elif ws is not None:
                ws.destroy()

        # Phase 3 intra-NUMA 4-GPU warp-per-row 128B-aligned sparse AG IPC workspace.
        if (
            want_p3_ag
            and self._ag_enabled
            and self._sparse_ag_ws is None
            and self.intra_group is not None
        ):
            ws = None
            ok = False
            try:
                ws = IntraNumaSparseIpcAgWorkspace(
                    ext,
                    self.intra_group.cpu_group,
                    local_rank=self.local_idx,
                    device=self._device,
                    max_rows_per_src=local_rows,
                    max_row_bytes=max_ag_row_bytes,
                )
                w_in = torch.zeros((1, max_ag_row_bytes), dtype=torch.uint8, device=self._device)
                w_out = torch.zeros((8, max_ag_row_bytes), dtype=torch.uint8, device=self._device)
                ws.all_gather_half(
                    w_out,
                    w_in,
                    src_rows=[1, 1, 1, 1],
                    dst_row_off=[0, 1, 2, 3],
                    row_bytes=max_ag_row_bytes,
                    id_byte_off=0,
                    top_k=1,
                    island_ep_base=0,
                    ep_per_rank=1,
                    pad_expert_id=8,
                )
                torch.cuda.synchronize(self._device)
                ok = True
            except Exception as e:
                logger.warning("SM120 Phase 3 Sparse IPC AG workspace init failed (%s).", e)
            all_ok = [False] * self.world_size
            dist.all_gather_object(all_ok, ok, group=self._cpu_group)
            if all(all_ok) and ws is not None:
                self._sparse_ag_ws = ws
            elif ws is not None:
                ws.destroy()

        if (
            self._p3_shm_stream is None
            and (
                self._sparse_ag_ws is not None
                or self._shm_dma_ws is not None
                or envs.SGLANG_SM120_PIPELINED_PREFILL_RS.get()
            )
        ):
            self._p3_shm_stream = torch.cuda.Stream(device=self._device)
            self._p3_ev_ag_start = torch.cuda.Event()
            self._p3_ev_ag_shm_done = torch.cuda.Event()
            self._p3_ev_ag_a1 = [torch.cuda.Event(), torch.cuda.Event()]
            self._p3_ev_ag_a2 = [torch.cuda.Event(), torch.cuda.Event()]
            self._p3_ev_rs_s1 = [torch.cuda.Event(), torch.cuda.Event()]
            self._p3_ev_rs_s2 = [torch.cuda.Event(), torch.cuda.Event()]
            self._p3_dummy_u8 = torch.zeros((1, max_ag_row_bytes), dtype=torch.uint8, device=self._device)
            self._p3_dummy_bf16 = torch.zeros((1, hidden), dtype=torch.bfloat16, device=self._device)
            # Persistent double-buffered staging tensors (allocated once before KV cache
            # sizing) to avoid per-layer CachingAllocator fragmentation and cross-stream
            # record_stream VRAM accumulation across 60 layers of eager prefill.
            ag_cap = (
                self._sparse_ag_ws.max_rows_per_src
                if self._sparse_ag_ws is not None
                else local_rows
            )
            self._p3_ag_peer_rx_b = [
                torch.empty(
                    (ag_cap * max_ag_row_bytes,),
                    dtype=torch.uint8,
                    device=self._device,
                )
                for _ in range(2)
            ]
            rs_cap = (
                self._sparse_rs_ws.max_chunk_rows
                if self._sparse_rs_ws is not None
                else local_rows
            )
            self._p3_rs_pp_b = [
                torch.empty(
                    (2 * rs_cap, hidden),
                    dtype=torch.bfloat16,
                    device=self._device,
                )
                for _ in range(2)
            ]
            self._p3_rs_rx_sc = [
                torch.empty(
                    (rs_cap, hidden),
                    dtype=torch.bfloat16,
                    device=self._device,
                )
                for _ in range(2)
            ]

    @contextmanager
    def sparse_rs_hint(
        self, topk_ids: torch.Tensor, ep_start: int, ep_end: int
    ):
        """Attach one-shot MoE routing metadata for the immediately enclosed RS."""
        prev = self._sparse_rs_hint
        self._sparse_rs_hint = SparseRsHint(
            topk_ids=topk_ids, ep_start=int(ep_start), ep_end=int(ep_end)
        )
        try:
            yield
        finally:
            self._sparse_rs_hint = prev

    def _valid_sparse_hint(
        self, hint: Optional[SparseRsHint], inp: torch.Tensor
    ) -> bool:
        ws = getattr(self, "_sparse_rs_ws", None)
        if hint is None or ws is None:
            return False
        ids = hint.topk_ids
        return (
            ids is not None
            and ids.is_cuda
            and ids.dtype is torch.int32
            and ids.is_contiguous()
            and ids.dim() == 2
            and ids.shape[0] == inp.shape[0]
            and ids.shape[1] > 0
            and 0 <= hint.ep_start < hint.ep_end
            and inp.shape[1] == ws.hidden_bf16
        )

    def _can_chunked_sparse_prefill_rs(
        self, output: torch.Tensor, inp: torch.Tensor
    ) -> bool:
        return (
            bool(envs.SGLANG_SM120_SPARSE_PREFILL_RS.get())
            and self.world_size == 8
            and self.island_size == 4
            and not _is_cuda_stream_capturing()
            and self._valid_sparse_hint(getattr(self, "_sparse_rs_hint", None), inp)
        )

    def _sync_shm_stream(self) -> None:
        if _is_cuda_stream_capturing():
            return
        stream = torch.cuda.current_stream()
        prev = getattr(self, "_shm_bound_stream", None)
        if prev is not None and stream != prev and hasattr(stream, "wait_stream"):
            stream.wait_stream(prev)
        self._shm_bound_stream = stream

    def _pair_all_gather(self, pair_buf: torch.Tensor, inp: torch.Tensor) -> None:
        shm_ws = getattr(self, "_shm_pair_ws", None)
        if (
            shm_ws is not None
            and envs.SGLANG_SM120_HIER_SHM_PAIR.get()
            and inp.numel() * inp.element_size() <= shm_ws.slot_bytes
        ):
            self._sync_shm_stream()
            shm_ws.all_gather(
                pair_buf,
                inp,
                write_remote=bool(envs.SGLANG_SM120_HIER_SHM_WRITE_REMOTE.get()),
            )
            return
        self.cross_pair_group.all_gather_into_tensor(pair_buf, inp)

    def _pair_reduce_scatter(
        self, out_slice: torch.Tensor, pair_partial: torch.Tensor
    ) -> None:
        shm_ws = getattr(self, "_shm_pair_ws", None)
        if (
            shm_ws is not None
            and envs.SGLANG_SM120_HIER_SHM_PAIR.get()
            and out_slice.numel() * out_slice.element_size() <= shm_ws.slot_bytes
        ):
            self._sync_shm_stream()
            shm_ws.reduce_scatter(
                out_slice,
                pair_partial,
                write_remote=bool(envs.SGLANG_SM120_HIER_SHM_WRITE_REMOTE.get()),
            )
            return
        self.cross_pair_group.reduce_scatter_tensor(out_slice, pair_partial)

    def max_ag_chunk_rows(self, width_bf16: int) -> int:
        """Maximum per-rank local rows per chunk for uniform prefill hierarchical AG."""
        if (
            self.disabled
            or not self._ag_enabled
            or self._ag_ws is None
            or width_bf16 <= 0
        ):
            return 0
        max_rows = self._ag_max_intra_numel // (2 * int(width_bf16))
        cap = int(getattr(self, "_ag_max_local_rows", 0) or 0)
        if cap > 0:
            max_rows = min(max_rows, cap)
        shm_ws = getattr(self, "_shm_pair_ws", None)
        if shm_ws is not None and envs.SGLANG_SM120_HIER_SHM_PAIR.get():
            max_rows = min(max_rows, shm_ws.slot_bytes // (int(width_bf16) * 2))
        return max(0, int(max_rows))

    def should_hierarchical_ag(
        self, output: torch.Tensor, inp: torch.Tensor
    ) -> bool:
        if (
            self.disabled
            or not self._ag_enabled
            or self._ag_ws is None
            or not inp.is_cuda
            or not output.is_cuda
            or inp.dtype is not torch.bfloat16
            or output.dtype is not torch.bfloat16
            or not inp.is_contiguous()
            or not output.is_contiguous()
            or inp.dim() != 2
            or output.dim() != 2
            or inp.numel() == 0
            or inp.shape[0] < max(1, int(envs.SGLANG_HIERARCHICAL_NUMA_MIN_TOKENS.get()))
            or output.shape != (inp.shape[0] * self.world_size, inp.shape[1])
            or 2 * inp.numel() > self._ag_max_intra_numel
            or (inp.shape[1] * 2) % 16 != 0
            or inp.data_ptr() % 16 != 0
            or output.data_ptr() % 16 != 0
            or _tensors_overlap(inp, output)
        ):
            return False
        return True

    def _resolve_ag_launch_config(self, pair_buf: torch.Tensor):
        """Override FlashInfer's 256 KiB RECURSIVE_DOUBLING seed fallback back
        to FLAT_PUSH on 4-GPU intra-NUMA islands."""
        if (
            self.island_size != 4
            or not envs.SGLANG_HIERARCHICAL_NUMA_AG_FORCE_FLAT_PUSH.get()
            or not hasattr(self._ag_ws, "tuned_launch_config")
        ):
            return None
        cfg = self._ag_ws.tuned_launch_config(pair_buf)
        if cfg is None:
            return None
        try:
            from flashinfer.comm.pcie_ipc_collectives.all_gather_policy import (
                PcieIpcAllGatherLaunchConfig,
                PcieIpcAllGatherVariant,
            )
        except Exception:
            return None
        if cfg.variant == PcieIpcAllGatherVariant.RECURSIVE_DOUBLING:
            return PcieIpcAllGatherLaunchConfig(
                blocks=cfg.blocks,
                threads=cfg.threads,
                variant=PcieIpcAllGatherVariant.FLAT_PUSH,
            )
        return cfg

    def hierarchical_all_gather(
        self,
        output: torch.Tensor,
        inp: torch.Tensor,
        *,
        skip_transpose: bool = False,
    ) -> None:
        if not _is_cuda_stream_capturing():
            stream = torch.cuda.current_stream()
            prev = self._ag_bound_stream
            if prev is None or stream != prev:
                if prev is not None and hasattr(stream, "wait_stream"):
                    stream.wait_stream(prev)
                self._ag_ws.rebind_stream()
                self._ag_bound_stream = stream

        rows, hidden = inp.shape
        k = self.island_size
        # Stage 1: paired cross-NUMA 2-rank exchange (1x local wire across UPI).
        pair_buf = torch.empty((2 * rows, hidden), dtype=inp.dtype, device=inp.device)
        self._pair_all_gather(pair_buf, inp)
        # Stage 2: 4-rank intra-NUMA FlashInfer PCIe-IPC AllGather (zero cross-UPI P2P).
        ag_cfg = self._resolve_ag_launch_config(pair_buf)
        if skip_transpose:
            # Caller (fused routed-MXFP8 unpack) consumes pair-major [k, 2, rows, hidden]
            # directly in-kernel with zero intermediate buffer and 0 us transpose.
            if ag_cfg is not None:
                self._ag_ws.all_gather(pair_buf, out=output, config=ag_cfg)
            else:
                self._ag_ws.all_gather(pair_buf, out=output)
            return

        gathered = torch.empty(
            (self.world_size * rows, hidden), dtype=inp.dtype, device=inp.device
        )
        if ag_cfg is not None:
            self._ag_ws.all_gather(pair_buf, out=gathered, config=ag_cfg)
        else:
            self._ag_ws.all_gather(pair_buf, out=gathered)
        # Reorder pair-major [k, 2, rows, hidden] -> canonical [2, k, rows, hidden].
        output.view(2, k, rows, hidden).copy_(
            gathered.view(k, 2, rows, hidden).transpose(0, 1)
        )

    def should_sparse_routed_ag(
        self,
        output: torch.Tensor,
        inp: torch.Tensor,
        *,
        row_bytes: int,
        num_experts: int,
    ) -> bool:
        ag_ws = getattr(self, "_sparse_ag_ws", None)
        shm_ws = getattr(self, "_shm_pair_ws", None)
        if (
            self.disabled
            or not self._ag_enabled
            or ag_ws is None
            or shm_ws is None
            or self._p3_shm_stream is None
            or self.world_size != 8
            or self.island_size != 4
            or num_experts <= 0
            or num_experts % 8 != 0
            or row_bytes <= 0
            or row_bytes % 16 != 0
            or row_bytes > ag_ws.max_row_bytes
            or not inp.is_cuda
            or not output.is_cuda
            or not inp.is_contiguous()
            or not output.is_contiguous()
            or inp.shape[0] <= 0
            or inp.shape[0] > ag_ws.max_rows_per_src
            or inp.shape[0] * row_bytes > shm_ws.slot_bytes
            or inp.numel() * inp.element_size() != inp.shape[0] * row_bytes
            or output.numel() * output.element_size() != 8 * inp.shape[0] * row_bytes
            or inp.data_ptr() % 16 != 0
            or output.data_ptr() % 16 != 0
            or _tensors_overlap(inp, output)
        ):
            return False
        return True

    def hierarchical_sparse_routed_ag(
        self,
        output: torch.Tensor,
        inp: torch.Tensor,
        *,
        n_real_ptr: Optional[torch.Tensor],
        row_bytes: int,
        id_byte_off: int,
        top_k: int,
        num_experts: int,
    ) -> None:
        """CUDA-Graph-safe overlapped 2-stage bit-exact sparse routed-MXFP8 AG.

        Writes directly into canonical ``[2, 4, L, row_bytes]`` order (0 us transpose):
          - ``_p3_shm_stream``: zero-contention ``n_real``-skipping cross-NUMA SHM AG
          - ``main_stream``   : warp-per-row 128B-aligned sparse intra-NUMA AG (own half)
          - join & ``main_stream``: warp-per-row sparse intra-NUMA AG (remote twin half)
        """
        rows = inp.shape[0]
        ep_per_rank = num_experts // 8
        island_ep_base = self.island_idx * 4 * ep_per_rank
        write_remote = bool(envs.SGLANG_SM120_HIER_SHM_WRITE_REMOTE.get())
        capturing = _is_cuda_stream_capturing()

        main_s = torch.cuda.current_stream()
        shm_s = self._p3_shm_stream
        if (
            self._p3_ag_peer_rx_b
            and self._p3_ag_peer_rx_b[0].numel() >= rows * row_bytes
        ):
            peer_rx = self._p3_ag_peer_rx_b[0][: rows * row_bytes].view(rows, row_bytes)
        else:
            peer_rx = torch.empty((rows, row_bytes), dtype=torch.uint8, device=inp.device)
        src_u = [rows, rows, rows, rows]
        dst_own = [self.island_idx * 4 * rows + i * rows for i in range(4)]
        dst_peer = [(1 - self.island_idx) * 4 * rows + i * rows for i in range(4)]

        self._p3_ev_ag_start.record(main_s)
        with torch.cuda.stream(shm_s):
            shm_s.wait_event(self._p3_ev_ag_start)
            self._shm_pair_ws.nreal_all_gather(
                peer_rx,
                inp,
                n_real_ptr=n_real_ptr,
                rows_self_max=rows,
                rows_peer_max=rows,
                row_bytes=row_bytes,
                id_byte_off=id_byte_off,
                top_k=top_k,
                pad_expert_id=num_experts,
                write_remote=write_remote,
                blocks=16,
            )
            self._p3_ev_ag_shm_done.record(shm_s)

        self._sparse_ag_ws.all_gather_half(
            output,
            inp,
            src_rows=src_u,
            dst_row_off=dst_own,
            row_bytes=row_bytes,
            id_byte_off=id_byte_off,
            top_k=top_k,
            island_ep_base=island_ep_base,
            ep_per_rank=ep_per_rank,
            pad_expert_id=num_experts,
        )
        main_s.wait_event(self._p3_ev_ag_shm_done)
        self._sparse_ag_ws.all_gather_half(
            output,
            peer_rx,
            src_rows=src_u,
            dst_row_off=dst_peer,
            row_bytes=row_bytes,
            id_byte_off=id_byte_off,
            top_k=top_k,
            island_ep_base=island_ep_base,
            ep_per_rank=ep_per_rank,
            pad_expert_id=num_experts,
        )

    def should_varlen_routed_ag(
        self,
        output: torch.Tensor,
        inp: torch.Tensor,
        *,
        sizes: list[int],
        row_bytes: int,
        num_experts: int,
    ) -> bool:
        ag_ws = getattr(self, "_sparse_ag_ws", None)
        use_dma = bool(envs.SGLANG_SM120_PREFILL_DMA_SHM.get()) and self._shm_dma_ws is not None
        shm_ws = self._shm_dma_ws if use_dma else getattr(self, "_shm_pair_ws", None)
        if (
            self.disabled
            or not self._ag_enabled
            or ag_ws is None
            or shm_ws is None
            or self._p3_shm_stream is None
            or _is_cuda_stream_capturing()
            or self.world_size != 8
            or self.island_size != 4
            or len(sizes) != 8
            or sum(sizes) <= 0
            or any(s < 0 for s in sizes)
            or sum(1 for s in sizes if s > 0) < 2
            or num_experts <= 0
            or num_experts % 8 != 0
            or row_bytes <= 0
            or row_bytes % 16 != 0
            or row_bytes > ag_ws.max_row_bytes
            or not inp.is_cuda
            or not output.is_cuda
            or not inp.is_contiguous()
            or not output.is_contiguous()
            or inp.shape != (sizes[self.rank_in_group], row_bytes)
            or output.shape != (sum(sizes), row_bytes)
            or (inp.numel() > 0 and inp.data_ptr() % 16 != 0)
            or (output.numel() > 0 and output.data_ptr() % 16 != 0)
            or (inp.numel() > 0 and output.numel() > 0 and _tensors_overlap(inp, output))
        ):
            return False
        chunk_cap = min(ag_ws.max_rows_per_src, shm_ws.slot_bytes // row_bytes)
        return chunk_cap > 0

    def hierarchical_varlen_routed_ag(
        self,
        output: torch.Tensor,
        inp: torch.Tensor,
        *,
        sizes: list[int],
        row_bytes: int,
        id_byte_off: int,
        top_k: int,
        num_experts: int,
    ) -> None:
        """Chunked overlapped sparse hierarchical AG for uniform AND uneven/varlen prefill."""
        ag_ws = self._sparse_ag_ws
        use_dma = bool(envs.SGLANG_SM120_PREFILL_DMA_SHM.get()) and self._shm_dma_ws is not None
        shm_ws = self._shm_dma_ws if use_dma else self._shm_pair_ws
        chunk_cap = min(ag_ws.max_rows_per_src, shm_ws.slot_bytes // row_bytes)
        write_remote = bool(envs.SGLANG_SM120_HIER_SHM_WRITE_REMOTE.get())

        ep_per_rank = num_experts // 8
        island_ep_base = self.island_idx * 4 * ep_per_rank
        offs = []
        acc = 0
        for s in sizes:
            offs.append(acc)
            acc += s
        my_sz = sizes[self.rank_in_group]
        peer_sz = sizes[self.rank_in_group ^ 4]
        max_s = max(sizes)
        n_chunks = (max_s + chunk_cap - 1) // chunk_cap

        main_s = torch.cuda.current_stream()
        shm_s = self._p3_shm_stream
        use_persistent = (
            len(self._p3_ag_peer_rx_b) == 2
            and self._p3_ag_peer_rx_b[0].numel() >= chunk_cap * row_bytes
        )
        peer_rx_b = (
            self._p3_ag_peer_rx_b
            if use_persistent
            else [
                torch.empty(
                    (chunk_cap * row_bytes,), dtype=torch.uint8, device=output.device
                )
                for _ in range(2)
            ]
        )

        for ci in range(n_chunks):
            off = ci * chunk_cap
            b = ci & 1
            c_self = max(0, min(chunk_cap, my_sz - off))
            c_peer = max(0, min(chunk_cap, peer_sz - off))
            src_own = [
                max(0, min(chunk_cap, sizes[self.island_idx * 4 + i] - off))
                for i in range(4)
            ]
            src_peer = [
                max(0, min(chunk_cap, sizes[(1 - self.island_idx) * 4 + i] - off))
                for i in range(4)
            ]
            dst_own = [offs[self.island_idx * 4 + i] + off for i in range(4)]
            dst_peer = [offs[(1 - self.island_idx) * 4 + i] + off for i in range(4)]
            need_shm = (c_self > 0) or (c_peer > 0)
            inp_sl = inp[off : off + c_self] if c_self > 0 else self._p3_dummy_u8[:1, :row_bytes]
            peer_rows = max(1, c_peer)
            peer_sl = peer_rx_b[b][: peer_rows * row_bytes].view(peer_rows, row_bytes)

            if need_shm:
                self._p3_ev_ag_a1[b].record(main_s)
                with torch.cuda.stream(shm_s):
                    shm_s.wait_event(self._p3_ev_ag_a1[b])
                    if use_dma:
                        shm_ws.dma_all_gather_varlen(
                            peer_sl,
                            inp_sl,
                            bytes_self=c_self * row_bytes,
                            bytes_peer=c_peer * row_bytes,
                            write_remote=write_remote,
                        )
                    else:
                        shm_ws.nreal_all_gather(
                            peer_sl,
                            inp_sl,
                            n_real_ptr=None,
                            rows_self_max=c_self,
                            rows_peer_max=c_peer,
                            row_bytes=row_bytes,
                            id_byte_off=id_byte_off,
                            top_k=top_k,
                            pad_expert_id=num_experts,
                            write_remote=write_remote,
                            blocks=16,
                        )
                    self._p3_ev_ag_a2[b].record(shm_s)

            if any(x > 0 for x in src_own):
                ag_ws.all_gather_half(
                    output,
                    inp_sl,
                    src_rows=src_own,
                    dst_row_off=dst_own,
                    row_bytes=row_bytes,
                    id_byte_off=id_byte_off,
                    top_k=top_k,
                    island_ep_base=island_ep_base,
                    ep_per_rank=ep_per_rank,
                    pad_expert_id=num_experts,
                )
            if need_shm:
                main_s.wait_event(self._p3_ev_ag_a2[b])
            if any(x > 0 for x in src_peer):
                ag_ws.all_gather_half(
                    output,
                    peer_sl,
                    src_rows=src_peer,
                    dst_row_off=dst_peer,
                    row_bytes=row_bytes,
                    id_byte_off=id_byte_off,
                    top_k=top_k,
                    island_ep_base=island_ep_base,
                    ep_per_rank=ep_per_rank,
                    pad_expert_id=num_experts,
                )

    def should_varlen_sparse_rs(
        self, output: torch.Tensor, inp: torch.Tensor, sizes: list[int]
    ) -> bool:
        sparse_ws = getattr(self, "_sparse_rs_ws", None)
        if (
            self.disabled
            or not self._rs_enabled
            or sparse_ws is None
            or self._p3_shm_stream is None
            or _is_cuda_stream_capturing()
            or self.world_size != 8
            or self.island_size != 4
            or len(sizes) != 8
            or sum(sizes) <= 0
            or any(s < 0 for s in sizes)
            or sum(1 for s in sizes if s > 0) < 2
            or not inp.is_cuda
            or not output.is_cuda
            or inp.dtype is not torch.bfloat16
            or output.dtype is not torch.bfloat16
            or not inp.is_contiguous()
            or not output.is_contiguous()
            or inp.dim() != 2
            or output.dim() != 2
            or inp.shape[0] != sum(sizes)
            or output.shape != (sizes[self.rank_in_group], inp.shape[1])
            or (inp.shape[1] * 2) % 16 != 0
            or (inp.numel() > 0 and inp.data_ptr() % 16 != 0)
            or (output.numel() > 0 and output.data_ptr() % 16 != 0)
            or (inp.numel() > 0 and output.numel() > 0 and _tensors_overlap(inp, output))
            or not self._valid_sparse_hint(getattr(self, "_sparse_rs_hint", None), inp)
        ):
            return False
        is_uniform = len(set(sizes)) == 1 and sizes[0] > 0
        if is_uniform:
            if not (
                envs.SGLANG_SM120_PIPELINED_PREFILL_RS.get()
                or envs.SGLANG_SM120_VARLEN_HIER_PREFILL.get()
            ):
                return False
            use_dma = bool(envs.SGLANG_SM120_PREFILL_DMA_SHM.get()) and self._shm_dma_ws is not None
            return (self._shm_dma_ws if use_dma else self._shm_pair_ws) is not None
        # Non-uniform (varlen) requires dedicated DMA SHM workspace for asymmetric twin pairs.
        return (
            bool(envs.SGLANG_SM120_VARLEN_HIER_PREFILL.get())
            and self._shm_dma_ws is not None
        )

    def hierarchical_varlen_sparse_rs(
        self, output: torch.Tensor, inp: torch.Tensor, sizes: list[int]
    ) -> torch.Tensor:
        """Double-buffered chunk-pipelined 2-stage warp-sparse RS for uniform & varlen prefill."""
        hint = getattr(self, "_sparse_rs_hint", None)
        self._sparse_rs_hint = None
        assert hint is not None

        sparse_ws = self._sparse_rs_ws
        hidden = inp.shape[1]
        is_uniform = len(set(sizes)) == 1 and sizes[0] > 0
        use_dma = (not is_uniform) or (
            bool(envs.SGLANG_SM120_PREFILL_DMA_SHM.get()) and self._shm_dma_ws is not None
        )
        shm_ws = self._shm_dma_ws if use_dma else self._shm_pair_ws
        chunk_cap = min(sparse_ws.max_chunk_rows, shm_ws.slot_bytes // (hidden * 2))
        write_remote = bool(envs.SGLANG_SM120_HIER_SHM_WRITE_REMOTE.get())

        offs = []
        acc = 0
        for s in sizes:
            offs.append(acc)
            acc += s
        max_s = max(sizes)
        n_chunks = (max_s + chunk_cap - 1) // chunk_cap

        main_s = torch.cuda.current_stream()
        shm_s = self._p3_shm_stream
        if (
            len(self._p3_rs_pp_b) == 2
            and self._p3_rs_pp_b[0].shape[0] >= 2 * chunk_cap
            and self._p3_rs_pp_b[0].shape[1] == hidden
        ):
            pp_b = self._p3_rs_pp_b
        else:
            pp_b = [
                torch.empty((2 * chunk_cap, hidden), dtype=torch.bfloat16, device=inp.device)
                for _ in range(2)
            ]
        if use_dma:
            if (
                len(self._p3_rs_rx_sc) == 2
                and self._p3_rs_rx_sc[0].shape[0] >= chunk_cap
                and self._p3_rs_rx_sc[0].shape[1] == hidden
            ):
                rx_sc = self._p3_rs_rx_sc
            else:
                rx_sc = [
                    torch.empty((chunk_cap, hidden), dtype=torch.bfloat16, device=inp.device)
                    for _ in range(2)
                ]
        else:
            rx_sc = None

        for ci in range(n_chunks):
            off = ci * chunk_cap
            b = ci & 1
            if ci >= 2:
                main_s.wait_event(self._p3_ev_rs_s2[b])
            r_cnt = [max(0, min(chunk_cap, sizes[i] - off)) for i in range(8)]
            r_base = [offs[i] + off for i in range(8)]
            c0 = r_cnt[self.local_idx]
            c1 = r_cnt[self.local_idx + 4]
            tot_pair = c0 + c1
            pp_sl = pp_b[b][: max(1, tot_pair)]
            if is_uniform:
                sparse_ws.reduce_scatter(
                    pp_sl,
                    inp,
                    hint.topk_ids,
                    ep_start=hint.ep_start,
                    ep_end=hint.ep_end,
                    variant=0,
                    input_rank_stride_rows=sizes[0],
                    row_offset=off,
                )
            else:
                sparse_ws.reduce_scatter_v3(
                    pp_sl,
                    inp,
                    hint.topk_ids,
                    rank_base_row=r_base,
                    rank_chunk_rows=r_cnt,
                    ep_start=hint.ep_start,
                    ep_end=hint.ep_end,
                )
            self._p3_ev_rs_s1[b].record(main_s)

            c_self = c0 if self.island_idx == 0 else c1
            c_peer = c1 if self.island_idx == 0 else c0
            out_sl = output[off : off + c_self] if c_self > 0 else self._p3_dummy_bf16
            with torch.cuda.stream(shm_s):
                shm_s.wait_event(self._p3_ev_rs_s1[b])
                if c_self > 0 or c_peer > 0:
                    if use_dma or c_self != c_peer:
                        shm_ws.dma_reduce_scatter_varlen(
                            out_sl,
                            pp_sl,
                            rx_sc[b][: max(1, c_self)],
                            rows_self=c_self,
                            rows_peer=c_peer,
                            row_bytes=hidden * 2,
                            write_remote=write_remote,
                        )
                    else:
                        shm_ws.reduce_scatter(
                            out_sl,
                            pp_sl,
                            write_remote=write_remote,
                        )
                self._p3_ev_rs_s2[b].record(shm_s)

        if n_chunks >= 1:
            main_s.wait_event(self._p3_ev_rs_s2[(n_chunks - 1) & 1])
        if n_chunks >= 2:
            main_s.wait_event(self._p3_ev_rs_s2[(n_chunks - 2) & 1])
        return output

    def should_hierarchical_rs(
        self, output: torch.Tensor, inp: torch.Tensor
    ) -> bool:
        if (
            self.disabled
            or not self._rs_enabled
            or self._rs_ws is None
            or not inp.is_cuda
            or not output.is_cuda
            or inp.dtype is not torch.bfloat16
            or output.dtype is not torch.bfloat16
            or not inp.is_contiguous()
            or not output.is_contiguous()
            or inp.dim() != 2
            or output.dim() != 2
            or output.numel() == 0
            or output.shape[0] < max(1, int(envs.SGLANG_HIERARCHICAL_NUMA_MIN_TOKENS.get()))
            or inp.shape != (output.shape[0] * self.world_size, output.shape[1])
            or (output.shape[1] * 2) % 16 != 0
            or inp.data_ptr() % 16 != 0
            or output.data_ptr() % 16 != 0
            or _tensors_overlap(inp, output)
        ):
            return False
        if 2 * output.numel() > self._rs_max_intra_numel:
            return self._can_chunked_sparse_prefill_rs(output, inp)
        return True

    def hierarchical_reduce_scatter(
        self, output: torch.Tensor, inp: torch.Tensor
    ) -> torch.Tensor:
        # Consume one-shot routing hint immediately so it can never leak.
        hint = getattr(self, "_sparse_rs_hint", None)
        self._sparse_rs_hint = None

        rows, hidden = output.shape
        k = self.island_size
        sparse_ws = getattr(self, "_sparse_rs_ws", None)
        use_sparse = (
            sparse_ws is not None
            and self.world_size == 8
            and k == 4
            and self._valid_sparse_hint(hint, inp)
            and (
                (rows <= sparse_ws.max_chunk_rows and bool(envs.SGLANG_SM120_SPARSE_IPC_RS.get()))
                or (
                    (
                        rows > sparse_ws.max_chunk_rows
                        or 2 * output.numel() > self._rs_max_intra_numel
                    )
                    and bool(envs.SGLANG_SM120_SPARSE_PREFILL_RS.get())
                    and not _is_cuda_stream_capturing()
                )
            )
        )

        if not _is_cuda_stream_capturing():
            stream = torch.cuda.current_stream()
            if use_sparse:
                prev_p2 = getattr(self, "_p2_rs_bound_stream", None)
                if prev_p2 is not None and stream != prev_p2 and hasattr(stream, "wait_stream"):
                    stream.wait_stream(prev_p2)
                self._p2_rs_bound_stream = stream
            else:
                prev = self._rs_bound_stream
                if prev is None or stream != prev:
                    if prev is not None and hasattr(stream, "wait_stream"):
                        stream.wait_stream(prev)
                    self._rs_ws.rebind_stream()
                    self._rs_bound_stream = stream

        if use_sparse:
            assert hint is not None and sparse_ws is not None
            # For multi-chunk eager prefill, use double-buffered pipelined 2-stage RS
            # when SGLANG_SM120_PIPELINED_PREFILL_RS=1 (1.28-1.32x faster, bit-exact).
            if (
                rows > sparse_ws.max_chunk_rows
                and not _is_cuda_stream_capturing()
                and envs.SGLANG_SM120_PIPELINED_PREFILL_RS.get()
                and self._p3_shm_stream is not None
                and (self._shm_dma_ws is not None or self._shm_pair_ws is not None)
            ):
                self._sparse_rs_hint = hint
                return self.hierarchical_varlen_sparse_rs(output, inp, [rows] * 8)

            variant = (
                1
                if envs.SGLANG_SM120_SPARSE_IPC_RS_VARIANT.get().strip().lower()
                == "pix"
                else 0
            )
            chunk_cap = sparse_ws.max_chunk_rows
            pair_partial = torch.empty(
                (2 * min(rows, chunk_cap), hidden), dtype=inp.dtype, device=inp.device
            )
            for off in range(0, rows, chunk_cap):
                c_rows = min(chunk_cap, rows - off)
                pp = pair_partial[: 2 * c_rows]
                # Stage 1: 4-rank intra-NUMA bit-exact sparse IPC RS (reads canonical [2, 4, L, D] directly).
                sparse_ws.reduce_scatter(
                    pp,
                    inp,
                    hint.topk_ids,
                    ep_start=hint.ep_start,
                    ep_end=hint.ep_end,
                    variant=variant,
                    input_rank_stride_rows=rows,
                    row_offset=off,
                )
                # Stage 2: paired cross-NUMA 2-rank RS (Pinned-SHM or 2-rank NCCL).
                self._pair_reduce_scatter(output[off : off + c_rows], pp)
            return output

        # Dense fallback: reorder canonical [2, k, rows, hidden] -> pair-major [k, 2, rows, hidden].
        reordered = torch.empty(
            (k, 2, rows, hidden), dtype=inp.dtype, device=inp.device
        )
        reordered.copy_(inp.view(2, k, rows, hidden).transpose(0, 1))
        # Stage 1: 4-rank intra-NUMA FlashInfer PCIe-IPC ReduceScatter (zero cross-UPI P2P).
        pair_partial = torch.empty(
            (2 * rows, hidden), dtype=inp.dtype, device=inp.device
        )
        self._rs_ws.reduce_scatter(
            reordered.view(self.world_size * rows, hidden), out=pair_partial
        )
        # Stage 2: paired cross-NUMA 2-rank ReduceScatter (Pinned-SHM or 2-rank NCCL).
        self._pair_reduce_scatter(output, pair_partial)
        return output

    def destroy(self) -> None:
        self._sparse_rs_hint = None
        self._p3_ag_peer_rx_b = []
        self._p3_rs_pp_b = []
        self._p3_rs_rx_sc = []
        for attr in ("_shm_pair_ws", "_shm_dma_ws", "_sparse_rs_ws", "_sparse_ag_ws", "_ag_ws", "_rs_ws"):
            ws = getattr(self, attr, None)
            if ws is not None:
                setattr(self, attr, None)
                ws.destroy()
        for grp_attr in ("intra_group", "cross_pair_group"):
            grp = getattr(self, grp_attr, None)
            if grp is not None:
                setattr(self, grp_attr, None)
                if hasattr(grp, "destroy"):
                    grp.destroy()
        self.disabled = True
