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


class AgNrealHint(NamedTuple):
    """One-shot routed-MXFP8 metadata enabling n_real pad-skip in SHM Pair AG."""

    n_real_ptr: torch.Tensor
    rows: int
    row_bytes: int
    id_byte_off: int
    top_k: int
    pad_expert_id: int


class RoutedAgMeta(NamedTuple):
    """One-shot metadata recorded after routed AG for the matching MoE RS."""

    topk_ids_ptr: int
    topk_ids_complete: bool
    n_real_ptr: Optional[torch.Tensor]
    peer_n_real_valid: bool
    rows: int


# ============================================================================
# Phase 4 local env helpers (avoid modifying srt/environ.py across branches).
# Setting SGLANG_SM120_P4_COMM=1 enables the full Phase 4 comm stack; every
# individual toggle can still explicitly override ("0"/"1") for ablation.
# ============================================================================
def _p4_umbrella_on() -> bool:
    return os.environ.get("SGLANG_SM120_P4_COMM", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _p4_env_bool(name: str, *, umbrella_default: bool = True) -> bool:
    val = os.environ.get(name)
    if val is not None and val.strip() != "":
        return val.strip().lower() in ("1", "true", "yes", "on")
    return _p4_umbrella_on() if umbrella_default else False


def _p4_env_int(
    name: str, default: int, *, umbrella_default: Optional[int] = None
) -> int:
    val = os.environ.get(name)
    if val is not None and val.strip() != "":
        try:
            return int(val.strip())
        except ValueError:
            pass
    if umbrella_default is not None and _p4_umbrella_on():
        return int(umbrella_default)
    return int(default)


def _p4_env_str(name: str, default: str) -> str:
    val = os.environ.get(name)
    if val is not None and val.strip() != "":
        return val.strip().lower()
    return default


def p4_striped_prefill_ag_enabled() -> bool:
    v = os.environ.get("SGLANG_SM120_STRIPED_PREFILL_AG")
    if v is not None and v.strip() != "":
        return v.strip().lower() in ("1", "true", "yes", "on")
    return _p4_env_bool("SGLANG_SM120_STRIPED_PREFILL_COMM")


def p4_striped_prefill_rs_enabled() -> bool:
    v = os.environ.get("SGLANG_SM120_STRIPED_PREFILL_RS")
    if v is not None and v.strip() != "":
        return v.strip().lower() in ("1", "true", "yes", "on")
    return _p4_env_bool("SGLANG_SM120_STRIPED_PREFILL_COMM")


def p4_varlen_prefetch_enabled() -> bool:
    return _p4_env_bool("SGLANG_SM120_VARLEN_PREFILL_PREFETCH")


def p4_dual_ce_dma_enabled() -> bool:
    return _p4_env_bool("SGLANG_SM120_DUAL_CE_DMA_SHM")


def p4_prefill_chunk_cap(decode_local_rows: int) -> int:
    cap = _p4_env_int("SGLANG_SM120_PREFILL_CHUNK_CAP", 0, umbrella_default=1024)
    return max(int(decode_local_rows), cap) if cap > 0 else int(decode_local_rows)


def p4_decode_pipelined_rs_enabled() -> bool:
    return _p4_env_bool("SGLANG_SM120_DECODE_PIPELINED_RS")


def p4_decode_pipelined_rs_mode() -> str:
    return _p4_env_str("SGLANG_SM120_DECODE_PIPELINED_RS_MODE", "auto")


def p4_decode_pipelined_rs_min_rows() -> int:
    return max(1, _p4_env_int("SGLANG_SM120_DECODE_PIPELINED_RS_MIN_ROWS", 9))


def p4_shm_nreal_pad_skip_enabled() -> bool:
    return _p4_env_bool("SGLANG_SM120_SHM_NREAL_PAD_SKIP")


def p4_sparse_rs_v4_enabled() -> bool:
    return _p4_env_bool("SGLANG_SM120_SPARSE_RS_LOCAL_MASK")


def should_use_striped_varlen(sizes: list[int]) -> bool:
    """Return True when 4-way island striping beats balanced varlen or NCCL Ring.

    Catches solo c=1 prefill (n_active == 1), 2-rank prefill, and heavily skewed
    heterogeneous steps (e.g. DP_SPEC_PREFILL_COORDINATION [8192, 20, 5, 80, 20, 20, 20, 0]).
    Uses the true Dual-CE full-duplex per-direction bottleneck ratio (max_dir vs
    str_max = max(ceil(t0/4), ceil(t1/4))) so 3-4 active-pair c4 splits like
    [8192, 0, 0, 0, 8192, 8192, 8192, 0] stay on zero-scatter balanced varlen!
    """
    if len(sizes) != 8 or any(s < 0 for s in sizes):
        return False
    total = sum(sizes)
    min_rows = max(1, _p4_env_int("SGLANG_SM120_STRIPED_MIN_ROWS", 64))
    if total < min_rows:
        return False
    n_active = sum(1 for s in sizes if s > 0)
    if n_active == 1:
        return True
    if n_active < 2:
        return False
    t0 = sum(sizes[0:4])
    t1 = sum(sizes[4:8])
    str_max = max((t0 + 3) // 4, (t1 + 3) // 4)
    max_dir = max(sizes)
    active_pairs = sum(1 for p in range(4) if (sizes[p] > 0 or sizes[p + 4] > 0))
    skew_min_dir = max(1, _p4_env_int("SGLANG_SM120_STRIPED_SKEW_MIN_DIR", 256))
    return max_dir >= skew_min_dir and (
        (active_pairs <= 2 and max_dir >= 2 * str_max)
        or (2 * max_dir >= 5 * str_max)
    )


def partition_stripes(total_rows: int) -> Tuple[List[int], List[int]]:
    """Split ``total_rows`` evenly into 4 contiguous stripes -> ``(rows, bases)``."""
    q, rem = divmod(int(total_rows), 4)
    rows = [q + (1 if j < rem else 0) for j in range(4)]
    bases: List[int] = []
    acc = 0
    for r in rows:
        bases.append(acc)
        acc += r
    return rows, bases


class HierarchicalNumaCommunicator:
    """2-stage intra-NUMA FlashInfer PCIe-IPC + paired cross-NUMA NCCL/Pinned-SHM."""

    supports_skip_ag_transpose: bool = True

    @property
    def p4_striped_ag_enabled(self) -> bool:
        return p4_striped_prefill_ag_enabled()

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
        self._shm_cg_dma_ws: Optional[Any] = None
        self._sparse_rs_ws: Optional[Any] = None
        self._sparse_ag_ws: Optional[Any] = None
        self._sparse_rs_hint: Optional[SparseRsHint] = None
        self._p4_ag_nreal_hint: Optional[AgNrealHint] = None
        self._p4_ag_meta: Optional[RoutedAgMeta] = None
        self._p4_pair_nreal_recorded: bool = False
        self._p4_pair_peer_n_real: Optional[torch.Tensor] = None
        self._ag_bound_stream: Optional[Any] = None
        self._rs_bound_stream: Optional[Any] = None
        self._p2_rs_bound_stream: Optional[Any] = None
        self._shm_bound_stream: Optional[Any] = None
        self._p3_shm_stream: Optional[torch.cuda.Stream] = None
        self._p4_shm_h2d_stream: Optional[torch.cuda.Stream] = None
        self._p3_ev_ag_start: Optional[torch.cuda.Event] = None
        self._p3_ev_ag_shm_done: Optional[torch.cuda.Event] = None
        self._p3_ev_ag_a1: List[torch.cuda.Event] = []
        self._p3_ev_ag_a2: List[torch.cuda.Event] = []
        self._p3_ev_rs_s1: List[torch.cuda.Event] = []
        self._p3_ev_rs_s2: List[torch.cuda.Event] = []
        self._p4_ev_ag_peer_done: List[torch.cuda.Event] = []
        self._p4_ev_dma_bar: List[torch.cuda.Event] = []
        self._p4_ev_h2d_done: List[torch.cuda.Event] = []
        self._p4_ev_dec_rs_peer: Optional[torch.cuda.Event] = None
        self._p4_ev_dec_rs_shm: Optional[torch.cuda.Event] = None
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

        # Optional SM120 Phase 2 / Phase 3 / Phase 4 CUDA JIT workspaces (strictly opt-in, default OFF).
        want_p4_striped = p4_striped_prefill_ag_enabled() or p4_striped_prefill_rs_enabled()
        want_p4_cg_dma = p4_decode_pipelined_rs_enabled() and p4_decode_pipelined_rs_mode() != "sm"
        want_p3_ag = bool(
            envs.SGLANG_SM120_SPARSE_IPC_AG.get()
            or envs.SGLANG_SM120_VARLEN_HIER_PREFILL.get()
            or want_p4_striped
        )
        want_p3_dma = bool(
            envs.SGLANG_SM120_PREFILL_DMA_SHM.get()
            or envs.SGLANG_SM120_VARLEN_HIER_PREFILL.get()
            or want_p4_striped
        )
        want_shm_pair = bool(envs.SGLANG_SM120_HIER_SHM_PAIR.get() or want_p3_ag)
        want_sparse_rs = bool(
            envs.SGLANG_SM120_SPARSE_IPC_RS.get()
            or envs.SGLANG_SM120_SPARSE_PREFILL_RS.get()
            or envs.SGLANG_SM120_PIPELINED_PREFILL_RS.get()
            or envs.SGLANG_SM120_VARLEN_HIER_PREFILL.get()
            or want_p4_striped
            or p4_decode_pipelined_rs_enabled()
        )
        if (
            (want_shm_pair or want_sparse_rs or want_p3_ag or want_p3_dma or want_p4_cg_dma)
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
                want_p4_cg_dma=want_p4_cg_dma,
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
        want_p4_cg_dma: bool = False,
    ) -> None:
        from sglang.srt.distributed.device_communicators.sm120_p2_comm import (
            IntraNumaSparseIpcAgWorkspace,
            IntraNumaSparseIpcWorkspace,
            PinnedShmPairWorkspace,
            load_sm120_p2_comm_ext,
        )

        prefill_rows = p4_prefill_chunk_cap(local_rows)
        want_pix = (
            envs.SGLANG_SM120_SPARSE_IPC_RS_VARIANT.get().strip().lower() == "pix"
        )
        compact_rs_slots = not want_pix
        # Decouple prefill varlen chunk cap from decode MAX_TOKENS=512 (e.g. 1024)
        # while using 3-peer compact IPC slots so net GPU VRAM delta stays < 64 MiB.
        rs_chunk_rows = (
            prefill_rows
            if (
                compact_rs_slots
                and (
                    want_p3_dma
                    or envs.SGLANG_SM120_PIPELINED_PREFILL_RS.get()
                    or envs.SGLANG_SM120_VARLEN_HIER_PREFILL.get()
                )
            )
            else local_rows
        )
        ag_chunk_rows = prefill_rows if (want_p3_ag and prefill_rows > local_rows) else local_rows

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
                    max_chunk_rows=rs_chunk_rows,
                    hidden_bf16=hidden,
                    compact_slots=compact_rs_slots,
                )
                # Eager warmup before CUDA Graph capture.
                w_inp = torch.zeros((8, hidden), dtype=torch.bfloat16, device=self._device)
                w_ids = torch.zeros((8, 1), dtype=torch.int32, device=self._device)
                w_out = torch.zeros((2, hidden), dtype=torch.bfloat16, device=self._device)
                variant = 1 if want_pix else 0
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
                    max_shard_bytes=prefill_rows * hidden * 2,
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

        # Phase 4 dedicated CUDA-Graph-safe DMA SHM workspace for decode island-split
        # pipelined RS (host /dev/shm only -> 0 B GPU VRAM; isolated from eager prefill DMA).
        if want_p4_cg_dma and self._shm_cg_dma_ws is None and self.cross_pair_group is not None:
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
                w_sc = torch.zeros((1, hidden), dtype=torch.bfloat16, device=self._device)
                write_remote = bool(envs.SGLANG_SM120_HIER_SHM_WRITE_REMOTE.get())
                ws.cg_dma_rs_exchange(
                    w_in, w_sc, nbytes=hidden * 2, write_remote=write_remote
                )
                torch.cuda.synchronize(self._device)
                ok = True
            except Exception as e:
                logger.warning("SM120 Phase 4 CG-DMA SHM workspace init failed (%s).", e)
            all_ok = [False] * self.world_size
            dist.all_gather_object(all_ok, ok, group=self._cpu_group)
            if all(all_ok) and ws is not None:
                self._shm_cg_dma_ws = ws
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
                    max_rows_per_src=ag_chunk_rows,
                    max_row_bytes=max_ag_row_bytes,
                    compact_slots=True,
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
                or self._shm_cg_dma_ws is not None
                or envs.SGLANG_SM120_PIPELINED_PREFILL_RS.get()
                or p4_decode_pipelined_rs_enabled()
            )
        ):
            self._p3_shm_stream = torch.cuda.Stream(device=self._device)
            self._p4_shm_h2d_stream = torch.cuda.Stream(device=self._device)
            self._p3_ev_ag_start = torch.cuda.Event()
            self._p3_ev_ag_shm_done = torch.cuda.Event()
            self._p3_ev_ag_a1 = [torch.cuda.Event(), torch.cuda.Event()]
            self._p3_ev_ag_a2 = [torch.cuda.Event(), torch.cuda.Event()]
            self._p3_ev_rs_s1 = [torch.cuda.Event(), torch.cuda.Event()]
            self._p3_ev_rs_s2 = [torch.cuda.Event(), torch.cuda.Event()]
            self._p4_ev_ag_peer_done = [torch.cuda.Event(), torch.cuda.Event()]
            self._p4_ev_dma_bar = [torch.cuda.Event(), torch.cuda.Event()]
            self._p4_ev_h2d_done = [torch.cuda.Event(), torch.cuda.Event()]
            self._p4_ev_dec_rs_peer = torch.cuda.Event()
            self._p4_ev_dec_rs_shm = torch.cuda.Event()
            self._p3_dummy_u8 = torch.zeros((1, max_ag_row_bytes), dtype=torch.uint8, device=self._device)
            self._p3_dummy_bf16 = torch.zeros((1, hidden), dtype=torch.bfloat16, device=self._device)
            # Persistent double-buffered staging tensors (allocated once before KV cache
            # sizing) to avoid per-layer CachingAllocator fragmentation and cross-stream
            # record_stream VRAM accumulation across 60 layers of eager prefill.
            ag_cap = (
                self._sparse_ag_ws.max_rows_per_src
                if self._sparse_ag_ws is not None
                else prefill_rows
            )
            rs_cap = (
                self._sparse_rs_ws.max_chunk_rows
                if self._sparse_rs_ws is not None
                else prefill_rows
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
            # Alias _p3_ag_peer_rx_b onto _p3_rs_rx_sc (AG and RS never run concurrently)
            # to reclaim 5.25-10.5 MiB GPU VRAM and keep 1024-row chunk_cap delta < 64 MiB.
            ag_need_bytes = ag_cap * max_ag_row_bytes
            if rs_cap * hidden * 2 >= ag_need_bytes:
                self._p3_ag_peer_rx_b = [
                    self._p3_rs_rx_sc[i].view(torch.uint8).reshape(-1)[:ag_need_bytes]
                    for i in range(2)
                ]
            else:
                self._p3_ag_peer_rx_b = [
                    torch.empty(
                        (ag_need_bytes,),
                        dtype=torch.uint8,
                        device=self._device,
                    )
                    for _ in range(2)
                ]
        if self._p4_pair_peer_n_real is None and (
            self._shm_pair_ws is not None or self._shm_cg_dma_ws is not None
        ):
            self._p4_pair_peer_n_real = torch.zeros(
                (1,), dtype=torch.int32, device=self._device
            )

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

    @contextmanager
    def ag_nreal_hint(
        self,
        n_real_ptr: Optional[torch.Tensor],
        *,
        rows: int,
        row_bytes: int,
        id_byte_off: int,
        top_k: int,
        pad_expert_id: int,
    ):
        """Attach one-shot n_real metadata for SHM Pair AG pad-skip."""
        prev = getattr(self, "_p4_ag_nreal_hint", None)
        if (
            n_real_ptr is not None
            and isinstance(n_real_ptr, torch.Tensor)
            and n_real_ptr.is_cuda
            and n_real_ptr.dtype is torch.int32
            and rows > 0
            and row_bytes > 0
            and row_bytes % 16 == 0
        ):
            self._p4_ag_nreal_hint = AgNrealHint(
                n_real_ptr=n_real_ptr,
                rows=int(rows),
                row_bytes=int(row_bytes),
                id_byte_off=int(id_byte_off),
                top_k=int(top_k),
                pad_expert_id=int(pad_expert_id),
            )
        else:
            self._p4_ag_nreal_hint = None
        try:
            yield
        finally:
            self._p4_ag_nreal_hint = prev

    def note_routed_ag_meta(
        self,
        *,
        topk_ids: torch.Tensor,
        topk_ids_complete: bool,
        n_real_ptr: Optional[torch.Tensor] = None,
        rows: int = 0,
    ) -> None:
        """Record one-shot metadata from routed-MXFP8 AG for the matching MoE RS."""
        peer_valid = bool(getattr(self, "_p4_pair_nreal_recorded", False))
        self._p4_pair_nreal_recorded = False
        self._p4_ag_meta = RoutedAgMeta(
            topk_ids_ptr=int(topk_ids.data_ptr()),
            topk_ids_complete=bool(topk_ids_complete),
            n_real_ptr=(
                n_real_ptr
                if (
                    n_real_ptr is not None
                    and isinstance(n_real_ptr, torch.Tensor)
                    and n_real_ptr.is_cuda
                    and n_real_ptr.dtype is torch.int32
                )
                else None
            ),
            peer_n_real_valid=peer_valid,
            rows=int(rows),
        )

    def _can_use_local_mask(
        self, hint: SparseRsHint, ag_meta: Optional[RoutedAgMeta]
    ) -> bool:
        if (
            not p4_sparse_rs_v4_enabled()
            or ag_meta is None
            or not ag_meta.topk_ids_complete
            or ag_meta.topk_ids_ptr != int(hint.topk_ids.data_ptr())
        ):
            return False
        ep_per_rank = int(hint.ep_end) - int(hint.ep_start)
        return ep_per_rank > 0 and int(hint.ep_start) == self.rank_in_group * ep_per_rank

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
        nreal_hint = getattr(self, "_p4_ag_nreal_hint", None)
        self._p4_ag_nreal_hint = None
        self._p4_pair_nreal_recorded = False
        shm_ws = getattr(self, "_shm_pair_ws", None)
        if (
            shm_ws is not None
            and envs.SGLANG_SM120_HIER_SHM_PAIR.get()
            and inp.numel() * inp.element_size() <= shm_ws.slot_bytes
        ):
            self._sync_shm_stream()
            write_remote = bool(envs.SGLANG_SM120_HIER_SHM_WRITE_REMOTE.get())
            if (
                p4_shm_nreal_pad_skip_enabled()
                and nreal_hint is not None
                and hasattr(shm_ws, "all_gather_nreal")
                and inp.shape[0] == nreal_hint.rows
                and inp.numel() * inp.element_size() == nreal_hint.rows * nreal_hint.row_bytes
            ):
                peer_out_t = getattr(self, "_p4_pair_peer_n_real", None)
                shm_ws.all_gather_nreal(
                    pair_buf,
                    inp,
                    n_real_ptr=nreal_hint.n_real_ptr,
                    peer_n_real_out=peer_out_t,
                    rows=nreal_hint.rows,
                    row_bytes=nreal_hint.row_bytes,
                    id_byte_off=nreal_hint.id_byte_off,
                    top_k=nreal_hint.top_k,
                    pad_expert_id=nreal_hint.pad_expert_id,
                    write_remote=write_remote,
                )
                self._p4_pair_nreal_recorded = peer_out_t is not None
                return
            shm_ws.all_gather(
                pair_buf,
                inp,
                write_remote=write_remote,
            )
            return
        self.cross_pair_group.all_gather_into_tensor(pair_buf, inp)

    def _pair_reduce_scatter(
        self,
        out_slice: torch.Tensor,
        pair_partial: torch.Tensor,
        *,
        n_real_self_ptr: Optional[torch.Tensor] = None,
        n_real_peer_ptr: Optional[torch.Tensor] = None,
    ) -> None:
        shm_ws = getattr(self, "_shm_pair_ws", None)
        if (
            shm_ws is not None
            and envs.SGLANG_SM120_HIER_SHM_PAIR.get()
            and out_slice.numel() * out_slice.element_size() <= shm_ws.slot_bytes
        ):
            self._sync_shm_stream()
            write_remote = bool(envs.SGLANG_SM120_HIER_SHM_WRITE_REMOTE.get())
            if (
                p4_shm_nreal_pad_skip_enabled()
                and n_real_self_ptr is not None
                and n_real_peer_ptr is not None
                and hasattr(shm_ws, "reduce_scatter_nreal")
                and out_slice.dim() == 2
            ):
                shm_ws.reduce_scatter_nreal(
                    out_slice,
                    pair_partial,
                    n_real_self_ptr=n_real_self_ptr,
                    n_real_peer_ptr=n_real_peer_ptr,
                    rows=out_slice.shape[0],
                    row_bytes=out_slice.shape[1] * out_slice.element_size(),
                    write_remote=write_remote,
                    exchange_only=False,
                )
                return
            shm_ws.reduce_scatter(
                out_slice,
                pair_partial,
                write_remote=write_remote,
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

        self._p4_pair_nreal_recorded = False
        peer_out_t = (
            getattr(self, "_p4_pair_peer_n_real", None)
            if (p4_shm_nreal_pad_skip_enabled() and n_real_ptr is not None)
            else None
        )
        self._p3_ev_ag_start.record(main_s)
        with torch.cuda.stream(shm_s):
            shm_s.wait_event(self._p3_ev_ag_start)
            nreal_kwargs = {}
            if peer_out_t is not None:
                nreal_kwargs["peer_n_real_out"] = peer_out_t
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
                **nreal_kwargs,
            )
            self._p3_ev_ag_shm_done.record(shm_s)
        self._p4_pair_nreal_recorded = peer_out_t is not None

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
        can_striped = (
            self._shm_dma_ws is not None
            and p4_striped_prefill_ag_enabled()
            and should_use_striped_varlen(sizes)
            and ag_ws is not None
            and hasattr(ag_ws, "gather_stripes_u8")
        )
        use_dma = (
            can_striped
            or bool(envs.SGLANG_SM120_PREFILL_DMA_SHM.get())
            or p4_dual_ce_dma_enabled()
        ) and self._shm_dma_ws is not None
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
        n_active = sum(1 for s in sizes if s > 0)
        if n_active < 2:
            # Phase 4: allow solo n_active == 1 ONLY via 4-way striped DMA AG
            # (replaces NCCL RING Broadcast with 4x parallel twin SHM pairs).
            if not (n_active == 1 and can_striped):
                return False
        chunk_cap = min(ag_ws.max_rows_per_src, shm_ws.slot_bytes // row_bytes)
        return chunk_cap > 0

    def _launch_varlen_ag_shm(
        self,
        *,
        shm_ws: Any,
        use_dma: bool,
        use_dual_ce: bool,
        main_s: Any,
        d2h_s: Any,
        h2d_s: Any,
        b: int,
        prev_dma_b: Optional[int],
        peer_done_prev: bool,
        peer_sl: torch.Tensor,
        inp_sl: torch.Tensor,
        c_self: int,
        c_peer: int,
        row_bytes: int,
        id_byte_off: int,
        top_k: int,
        num_experts: int,
        write_remote: bool,
    ) -> None:
        self._p3_ev_ag_a1[b].record(main_s)
        if use_dma and use_dual_ce:
            slot = shm_ws.dma_next_slot()
            with torch.cuda.stream(d2h_s):
                d2h_s.wait_event(self._p3_ev_ag_a1[b])
                if c_self > 0:
                    shm_ws.dma_d2h(
                        inp_sl,
                        nbytes=c_self * row_bytes,
                        slot=slot,
                        write_remote=write_remote,
                    )
                if prev_dma_b is not None:
                    d2h_s.wait_event(self._p4_ev_h2d_done[prev_dma_b])
                shm_ws.dma_barrier(write_remote=write_remote)
                self._p4_ev_dma_bar[b].record(d2h_s)
            with torch.cuda.stream(h2d_s):
                h2d_s.wait_event(self._p4_ev_dma_bar[b])
                if peer_done_prev:
                    h2d_s.wait_event(self._p4_ev_ag_peer_done[b])
                if c_peer > 0:
                    shm_ws.dma_h2d(
                        peer_sl,
                        nbytes=c_peer * row_bytes,
                        slot=slot,
                        write_remote=write_remote,
                    )
                self._p4_ev_h2d_done[b].record(h2d_s)
                self._p3_ev_ag_a2[b].record(h2d_s)
        else:
            with torch.cuda.stream(d2h_s):
                d2h_s.wait_event(self._p3_ev_ag_a1[b])
                if peer_done_prev:
                    d2h_s.wait_event(self._p4_ev_ag_peer_done[b])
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
                self._p3_ev_ag_a2[b].record(d2h_s)

    def _hierarchical_striped_routed_ag(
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
        """4-way island-striped sparse varlen AG for solo c=1 and skewed batches.

        Re-balances all island rows evenly across all 4 twin SHM pairs (4x UPI BW)
        using IntraNumaSparseIpcAgWorkspace + _p3_rs_pp_b (0 B extra GPU VRAM).
        """
        ag_ws = self._sparse_ag_ws
        shm_ws = self._shm_dma_ws
        chunk_cap = min(ag_ws.max_rows_per_src, shm_ws.slot_bytes // row_bytes)
        write_remote = bool(envs.SGLANG_SM120_HIER_SHM_WRITE_REMOTE.get())
        ep_per_rank = num_experts // 8
        island_ep_base = self.island_idx * 4 * ep_per_rank

        t0 = sum(sizes[0:4])
        t1 = sum(sizes[4:8])
        isl_off_0 = [0, sizes[0], sizes[0] + sizes[1], sizes[0] + sizes[1] + sizes[2], t0]
        isl_off_1 = [0, sizes[4], sizes[4] + sizes[5], sizes[4] + sizes[5] + sizes[6], t1]
        my_isl_off = isl_off_0 if self.island_idx == 0 else isl_off_1
        q0, b0 = partition_stripes(t0)
        q1, b1 = partition_stripes(t1)
        max_q = max(max(q0), max(q1))
        n_chunks = (max_q + chunk_cap - 1) // chunk_cap

        main_s = torch.cuda.current_stream()
        d2h_s = self._p3_shm_stream
        h2d_s = getattr(self, "_p4_shm_h2d_stream", None)
        use_dual_ce = (
            p4_dual_ce_dma_enabled()
            and h2d_s is not None
            and hasattr(shm_ws, "dma_next_slot")
            and len(getattr(self, "_p4_ev_dma_bar", [])) == 2
            and len(getattr(self, "_p4_ev_h2d_done", [])) == 2
        )

        need_bytes = chunk_cap * row_bytes
        use_pp_alias = (
            len(self._p3_rs_pp_b) == 2
            and self._p3_rs_pp_b[0].numel() * self._p3_rs_pp_b[0].element_size() >= need_bytes
        )
        stripe_tx_b = (
            [self._p3_rs_pp_b[i].view(torch.uint8).reshape(-1)[:need_bytes] for i in range(2)]
            if use_pp_alias
            else [torch.empty((need_bytes,), dtype=torch.uint8, device=output.device) for _ in range(2)]
        )
        use_rx_persist = (
            len(self._p3_ag_peer_rx_b) == 2
            and self._p3_ag_peer_rx_b[0].numel() >= need_bytes
        )
        peer_rx_b = (
            self._p3_ag_peer_rx_b
            if use_rx_persist
            else [torch.empty((need_bytes,), dtype=torch.uint8, device=output.device) for _ in range(2)]
        )
        inp_target = inp if sizes[self.rank_in_group] > 0 else self._p3_dummy_u8[:1, :row_bytes]
        use_prefetch = (
            p4_varlen_prefetch_enabled()
            and n_chunks >= 2
            and len(getattr(self, "_p4_ev_ag_peer_done", [])) == 2
        )

        def _striped_meta(ci: int):
            off = ci * chunk_cap
            b = ci & 1
            c_isl0 = [max(0, min(chunk_cap, q0[j] - off)) for j in range(4)]
            c_isl1 = [max(0, min(chunk_cap, q1[j] - off)) for j in range(4)]
            c_own = c_isl0 if self.island_idx == 0 else c_isl1
            c_peer = c_isl1 if self.island_idx == 0 else c_isl0
            c_self = c_own[self.local_idx]
            c_twin = c_peer[self.local_idx]
            own_stripe_base = [(b0[j] if self.island_idx == 0 else b1[j]) + off for j in range(4)]
            dst_own = [(0 if self.island_idx == 0 else t0) + own_stripe_base[j] for j in range(4)]
            peer_stripe_base = [(b1[j] if self.island_idx == 0 else b0[j]) + off for j in range(4)]
            dst_peer = [(t0 if self.island_idx == 0 else 0) + peer_stripe_base[j] for j in range(4)]
            tx_rows = max(1, c_self)
            rx_rows = max(1, c_twin)
            tx_sl = stripe_tx_b[b][: tx_rows * row_bytes].view(tx_rows, row_bytes)
            peer_sl = peer_rx_b[b][: rx_rows * row_bytes].view(rx_rows, row_bytes)
            need_shm = (c_self > 0) or (c_twin > 0)
            return (
                b, c_own, c_peer, c_self, c_twin, own_stripe_base, dst_own, dst_peer,
                tx_sl, peer_sl, need_shm,
            )

        prev_dma_b: Optional[int] = None
        if use_prefetch:
            meta_cur = _striped_meta(0)
            if any(x > 0 for x in meta_cur[1]):
                ag_ws.gather_stripes_u8(
                    meta_cur[8],
                    inp_target,
                    stripe_base=meta_cur[5],
                    stripe_rows=meta_cur[1],
                    isl_rank_off=my_isl_off,
                    row_bytes=row_bytes,
                )
            if meta_cur[10]:
                self._launch_varlen_ag_shm(
                    shm_ws=shm_ws,
                    use_dma=True,
                    use_dual_ce=use_dual_ce,
                    main_s=main_s,
                    d2h_s=d2h_s,
                    h2d_s=h2d_s,
                    b=meta_cur[0],
                    prev_dma_b=prev_dma_b,
                    peer_done_prev=False,
                    peer_sl=meta_cur[9],
                    inp_sl=meta_cur[8],
                    c_self=meta_cur[3],
                    c_peer=meta_cur[4],
                    row_bytes=row_bytes,
                    id_byte_off=id_byte_off,
                    top_k=top_k,
                    num_experts=num_experts,
                    write_remote=write_remote,
                )
                prev_dma_b = meta_cur[0]
            slot_peer_recorded = [False, False]
            for ci in range(n_chunks):
                (
                    b, c_own, c_peer, c_self, c_twin, own_stripe_base, dst_own, dst_peer,
                    tx_sl, peer_sl, need_shm,
                ) = meta_cur
                meta_next = _striped_meta(ci + 1) if (ci + 1 < n_chunks) else None
                if any(x > 0 for x in c_own):
                    ag_ws.all_gather_half(
                        output,
                        tx_sl,
                        src_rows=c_own,
                        dst_row_off=dst_own,
                        row_bytes=row_bytes,
                        id_byte_off=id_byte_off,
                        top_k=top_k,
                        island_ep_base=island_ep_base,
                        ep_per_rank=ep_per_rank,
                        pad_expert_id=num_experts,
                    )
                if meta_next is not None:
                    nb = meta_next[0]
                    if any(x > 0 for x in meta_next[1]):
                        ag_ws.gather_stripes_u8(
                            meta_next[8],
                            inp_target,
                            stripe_base=meta_next[5],
                            stripe_rows=meta_next[1],
                            isl_rank_off=my_isl_off,
                            row_bytes=row_bytes,
                        )
                    if meta_next[10]:
                        self._launch_varlen_ag_shm(
                            shm_ws=shm_ws,
                            use_dma=True,
                            use_dual_ce=use_dual_ce,
                            main_s=main_s,
                            d2h_s=d2h_s,
                            h2d_s=h2d_s,
                            b=nb,
                            prev_dma_b=prev_dma_b,
                            peer_done_prev=slot_peer_recorded[nb],
                            peer_sl=meta_next[9],
                            inp_sl=meta_next[8],
                            c_self=meta_next[3],
                            c_peer=meta_next[4],
                            row_bytes=row_bytes,
                            id_byte_off=id_byte_off,
                            top_k=top_k,
                            num_experts=num_experts,
                            write_remote=write_remote,
                        )
                        prev_dma_b = nb
                if need_shm:
                    main_s.wait_event(self._p3_ev_ag_a2[b])
                if any(x > 0 for x in c_peer):
                    ag_ws.all_gather_half(
                        output,
                        peer_sl,
                        src_rows=c_peer,
                        dst_row_off=dst_peer,
                        row_bytes=row_bytes,
                        id_byte_off=id_byte_off,
                        top_k=top_k,
                        island_ep_base=island_ep_base,
                        ep_per_rank=ep_per_rank,
                        pad_expert_id=num_experts,
                    )
                    self._p4_ev_ag_peer_done[b].record(main_s)
                    slot_peer_recorded[b] = True
                meta_cur = meta_next
            return

        for ci in range(n_chunks):
            (
                b, c_own, c_peer, c_self, c_twin, own_stripe_base, dst_own, dst_peer,
                tx_sl, peer_sl, need_shm,
            ) = _striped_meta(ci)

            if any(x > 0 for x in c_own):
                ag_ws.gather_stripes_u8(
                    tx_sl,
                    inp_target,
                    stripe_base=own_stripe_base,
                    stripe_rows=c_own,
                    isl_rank_off=my_isl_off,
                    row_bytes=row_bytes,
                )

            if need_shm:
                self._launch_varlen_ag_shm(
                    shm_ws=shm_ws,
                    use_dma=True,
                    use_dual_ce=use_dual_ce,
                    main_s=main_s,
                    d2h_s=d2h_s,
                    h2d_s=h2d_s,
                    b=b,
                    prev_dma_b=prev_dma_b,
                    peer_done_prev=False,
                    peer_sl=peer_sl,
                    inp_sl=tx_sl,
                    c_self=c_self,
                    c_peer=c_twin,
                    row_bytes=row_bytes,
                    id_byte_off=id_byte_off,
                    top_k=top_k,
                    num_experts=num_experts,
                    write_remote=write_remote,
                )
                prev_dma_b = b

            if any(x > 0 for x in c_own):
                ag_ws.all_gather_half(
                    output,
                    tx_sl,
                    src_rows=c_own,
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
            if any(x > 0 for x in c_peer):
                ag_ws.all_gather_half(
                    output,
                    peer_sl,
                    src_rows=c_peer,
                    dst_row_off=dst_peer,
                    row_bytes=row_bytes,
                    id_byte_off=id_byte_off,
                    top_k=top_k,
                    island_ep_base=island_ep_base,
                    ep_per_rank=ep_per_rank,
                    pad_expert_id=num_experts,
                )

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
        """Chunked overlapped sparse hierarchical AG for uniform, varlen & striped prefill."""
        ag_ws = self._sparse_ag_ws
        if (
            self._shm_dma_ws is not None
            and p4_striped_prefill_ag_enabled()
            and should_use_striped_varlen(sizes)
            and hasattr(ag_ws, "gather_stripes_u8")
        ):
            self._hierarchical_striped_routed_ag(
                output,
                inp,
                sizes=sizes,
                row_bytes=row_bytes,
                id_byte_off=id_byte_off,
                top_k=top_k,
                num_experts=num_experts,
            )
            return

        use_dma = (
            bool(envs.SGLANG_SM120_PREFILL_DMA_SHM.get()) or p4_dual_ce_dma_enabled()
        ) and self._shm_dma_ws is not None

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
        d2h_s = self._p3_shm_stream
        h2d_s = getattr(self, "_p4_shm_h2d_stream", None)
        use_dual_ce = (
            use_dma
            and p4_dual_ce_dma_enabled()
            and h2d_s is not None
            and hasattr(shm_ws, "dma_next_slot")
            and len(getattr(self, "_p4_ev_dma_bar", [])) == 2
            and len(getattr(self, "_p4_ev_h2d_done", [])) == 2
        )
        use_prefetch = (
            p4_varlen_prefetch_enabled()
            and n_chunks >= 2
            and len(getattr(self, "_p4_ev_ag_peer_done", [])) == 2
        )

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

        def _chunk_meta(ci: int):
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
            inp_sl = (
                inp[off : off + c_self]
                if c_self > 0
                else self._p3_dummy_u8[:1, :row_bytes]
            )
            peer_rows = max(1, c_peer)
            peer_sl = peer_rx_b[b][: peer_rows * row_bytes].view(peer_rows, row_bytes)
            return b, c_self, c_peer, src_own, src_peer, dst_own, dst_peer, need_shm, inp_sl, peer_sl

        prev_dma_b: Optional[int] = None
        if use_prefetch:
            # Double-buffered DMA prefetch: kick off chunk 0 before loop, and launch
            # chunk ci+1 DMA BEFORE ag_half(peer, ci) so SHM DMA never idles!
            meta_cur = _chunk_meta(0)
            if meta_cur[7]:
                self._launch_varlen_ag_shm(
                    shm_ws=shm_ws,
                    use_dma=use_dma,
                    use_dual_ce=use_dual_ce,
                    main_s=main_s,
                    d2h_s=d2h_s,
                    h2d_s=h2d_s,
                    b=meta_cur[0],
                    prev_dma_b=prev_dma_b,
                    peer_done_prev=False,
                    peer_sl=meta_cur[9],
                    inp_sl=meta_cur[8],
                    c_self=meta_cur[1],
                    c_peer=meta_cur[2],
                    row_bytes=row_bytes,
                    id_byte_off=id_byte_off,
                    top_k=top_k,
                    num_experts=num_experts,
                    write_remote=write_remote,
                )
                prev_dma_b = meta_cur[0]
            slot_peer_recorded = [False, False]
            for ci in range(n_chunks):
                b, c_self, c_peer, src_own, src_peer, dst_own, dst_peer, need_shm, inp_sl, peer_sl = meta_cur
                meta_next = _chunk_meta(ci + 1) if (ci + 1 < n_chunks) else None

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
                if meta_next is not None and meta_next[7]:
                    nb = meta_next[0]
                    self._launch_varlen_ag_shm(
                        shm_ws=shm_ws,
                        use_dma=use_dma,
                        use_dual_ce=use_dual_ce,
                        main_s=main_s,
                        d2h_s=d2h_s,
                        h2d_s=h2d_s,
                        b=nb,
                        prev_dma_b=prev_dma_b,
                        peer_done_prev=slot_peer_recorded[nb],
                        peer_sl=meta_next[9],
                        inp_sl=meta_next[8],
                        c_self=meta_next[1],
                        c_peer=meta_next[2],
                        row_bytes=row_bytes,
                        id_byte_off=id_byte_off,
                        top_k=top_k,
                        num_experts=num_experts,
                        write_remote=write_remote,
                    )
                    prev_dma_b = nb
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
                    self._p4_ev_ag_peer_done[b].record(main_s)
                    slot_peer_recorded[b] = True
                meta_cur = meta_next
            return

        for ci in range(n_chunks):
            b, c_self, c_peer, src_own, src_peer, dst_own, dst_peer, need_shm, inp_sl, peer_sl = _chunk_meta(ci)
            if need_shm:
                self._launch_varlen_ag_shm(
                    shm_ws=shm_ws,
                    use_dma=use_dma,
                    use_dual_ce=use_dual_ce,
                    main_s=main_s,
                    d2h_s=d2h_s,
                    h2d_s=h2d_s,
                    b=b,
                    prev_dma_b=prev_dma_b,
                    peer_done_prev=False,
                    peer_sl=peer_sl,
                    inp_sl=inp_sl,
                    c_self=c_self,
                    c_peer=c_peer,
                    row_bytes=row_bytes,
                    id_byte_off=id_byte_off,
                    top_k=top_k,
                    num_experts=num_experts,
                    write_remote=write_remote,
                )
                prev_dma_b = b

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
        n_active = sum(1 for s in sizes if s > 0)
        if n_active < 2:
            # Phase 4: allow solo n_active == 1 ONLY via 4-way striped DMA RS
            # (eliminates 5.60 ms/L ncclDevKernel_Reduce_bf16_RING!).
            return (
                n_active == 1
                and p4_striped_prefill_rs_enabled()
                and should_use_striped_varlen(sizes)
                and self._shm_dma_ws is not None
                and hasattr(sparse_ws, "scatter_stripes_bf16")
            )
        is_uniform = len(set(sizes)) == 1 and sizes[0] > 0
        if is_uniform:
            if not (
                envs.SGLANG_SM120_PIPELINED_PREFILL_RS.get()
                or envs.SGLANG_SM120_VARLEN_HIER_PREFILL.get()
            ):
                return False
            use_dma = (
                bool(envs.SGLANG_SM120_PREFILL_DMA_SHM.get()) or p4_dual_ce_dma_enabled()
            ) and self._shm_dma_ws is not None
            return (self._shm_dma_ws if use_dma else self._shm_pair_ws) is not None
        # Non-uniform (varlen) requires dedicated DMA SHM workspace for asymmetric twin pairs.
        can_striped = (
            p4_striped_prefill_rs_enabled()
            and should_use_striped_varlen(sizes)
            and hasattr(sparse_ws, "scatter_stripes_bf16")
        )
        return (
            (bool(envs.SGLANG_SM120_VARLEN_HIER_PREFILL.get()) or can_striped)
            and self._shm_dma_ws is not None
        )

    def _launch_varlen_rs_shm(
        self,
        *,
        shm_ws: Any,
        use_dma: bool,
        use_dual_ce: bool,
        d2h_s: Any,
        h2d_s: Any,
        b: int,
        prev_dma_b: Optional[int],
        out_sl: torch.Tensor,
        pp_sl: torch.Tensor,
        rx_sc_b: Optional[torch.Tensor],
        c_self: int,
        c_peer: int,
        row_bytes: int,
        write_remote: bool,
        defer_add_to_scatter: bool = False,
    ) -> Optional[int]:
        if c_self == 0 and c_peer == 0:
            with torch.cuda.stream(d2h_s):
                d2h_s.wait_event(self._p3_ev_rs_s1[b])
                self._p3_ev_rs_s2[b].record(d2h_s)
            return prev_dma_b
        if use_dma and use_dual_ce:
            slot = shm_ws.dma_next_slot()
            rows_isl0 = c_self if self.island_idx == 0 else c_peer
            self_byte_off = 0 if self.island_idx == 0 else (rows_isl0 * row_bytes)
            peer_byte_off = (rows_isl0 * row_bytes) if self.island_idx == 0 else 0
            with torch.cuda.stream(d2h_s):
                d2h_s.wait_event(self._p3_ev_rs_s1[b])
                if c_peer > 0:
                    shm_ws.dma_d2h(
                        pp_sl,
                        src_byte_offset=peer_byte_off,
                        nbytes=c_peer * row_bytes,
                        slot=slot,
                        write_remote=write_remote,
                    )
                if prev_dma_b is not None:
                    d2h_s.wait_event(self._p4_ev_h2d_done[prev_dma_b])
                shm_ws.dma_barrier(write_remote=write_remote)
                self._p4_ev_dma_bar[b].record(d2h_s)
            with torch.cuda.stream(h2d_s):
                h2d_s.wait_event(self._p4_ev_dma_bar[b])
                if c_self > 0:
                    if defer_add_to_scatter and hasattr(shm_ws, "dma_h2d"):
                        # Pure Copy-Engine H2D (0 SM usage on h2d_s); BF16 add is
                        # fused in-register into intra_island_scatter_bf16_kernel!
                        shm_ws.dma_h2d(
                            rx_sc_b[:c_self],
                            nbytes=c_self * row_bytes,
                            slot=slot,
                            write_remote=write_remote,
                        )
                    else:
                        shm_ws.dma_h2d_add_bf16(
                            pp_sl,
                            rx_sc_b[:c_self],
                            out_sl,
                            self_byte_offset=self_byte_off,
                            nbytes=c_self * row_bytes,
                            slot=slot,
                            write_remote=write_remote,
                        )
                self._p4_ev_h2d_done[b].record(h2d_s)
                self._p3_ev_rs_s2[b].record(h2d_s)
            return b
        with torch.cuda.stream(d2h_s):
            d2h_s.wait_event(self._p3_ev_rs_s1[b])
            if use_dma or c_self != c_peer:
                shm_ws.dma_reduce_scatter_varlen(
                    out_sl,
                    pp_sl,
                    rx_sc_b[: max(1, c_self)],
                    rows_self=c_self,
                    rows_peer=c_peer,
                    row_bytes=row_bytes,
                    write_remote=write_remote,
                )
            else:
                shm_ws.reduce_scatter(
                    out_sl,
                    pp_sl,
                    write_remote=write_remote,
                )
            self._p3_ev_rs_s2[b].record(d2h_s)
        return b

    def _hierarchical_striped_sparse_rs(
        self,
        output: torch.Tensor,
        inp: torch.Tensor,
        sizes: list[int],
        *,
        hint: SparseRsHint,
        local_mask_ok: bool,
    ) -> torch.Tensor:
        """4-way island-striped chunk-pipelined sparse RS for solo c=1 & skewed prefill.

        Stage 1 (both islands, main_s): warp-sparse IPC rsv3 into 4 equal stripes/island.
        Stage 2 (all 4 twin pairs, d2h_s/h2d_s): 4x parallel cross-NUMA DMA RS in-place
                 into pp_b[b][self_row_off : self_row_off + c_self] (0 B extra VRAM!).
        Stage 3 (owning island, main_s): intra_island_scatter_bf16 into output (overlapped
                 with chunk ci+1's Stage 2 DMA!).
        """
        sparse_ws = self._sparse_rs_ws
        shm_ws = self._shm_dma_ws
        hidden = inp.shape[1]
        row_bytes = hidden * 2
        chunk_cap = min(sparse_ws.max_chunk_rows, shm_ws.slot_bytes // row_bytes)
        write_remote = bool(envs.SGLANG_SM120_HIER_SHM_WRITE_REMOTE.get())

        t0 = sum(sizes[0:4])
        t1 = sum(sizes[4:8])
        isl_off_0 = [0, sizes[0], sizes[0] + sizes[1], sizes[0] + sizes[1] + sizes[2], t0]
        isl_off_1 = [0, sizes[4], sizes[4] + sizes[5], sizes[4] + sizes[5] + sizes[6], t1]
        my_isl_off = isl_off_0 if self.island_idx == 0 else isl_off_1
        q0, b0 = partition_stripes(t0)
        q1, b1 = partition_stripes(t1)
        max_q = max(max(q0), max(q1))
        n_chunks = (max_q + chunk_cap - 1) // chunk_cap

        main_s = torch.cuda.current_stream()
        d2h_s = self._p3_shm_stream
        h2d_s = getattr(self, "_p4_shm_h2d_stream", None)
        use_dual_ce = (
            p4_dual_ce_dma_enabled()
            and h2d_s is not None
            and hasattr(shm_ws, "dma_next_slot")
            and len(getattr(self, "_p4_ev_dma_bar", [])) == 2
            and len(getattr(self, "_p4_ev_h2d_done", [])) == 2
        )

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

        out_target = output if sizes[self.rank_in_group] > 0 else self._p3_dummy_bf16
        ep_per_rank = int(hint.ep_end) - int(hint.ep_start)
        island_ep_base = self.island_idx * 4 * ep_per_rank

        pending_s3: List[Tuple[int, List[int], List[int], int, int]] = []
        prev_dma_b: Optional[int] = None
        fuse_scatter_add = use_dual_ce and hasattr(shm_ws, "dma_h2d")

        def _drain_one_s3() -> None:
            b_p, s_base_p, s_rows_p, self_off_p, c_self_p = pending_s3.pop(0)
            main_s.wait_event(self._p3_ev_rs_s2[b_p])
            if any(x > 0 for x in s_rows_p):
                stripe_in = (
                    pp_b[b_p][self_off_p : self_off_p + c_self_p]
                    if c_self_p > 0
                    else self._p3_dummy_bf16
                )
                scatter_kwargs = {}
                if fuse_scatter_add and c_self_p > 0:
                    scatter_kwargs["peer_add_in"] = rx_sc[b_p][:c_self_p]
                sparse_ws.scatter_stripes_bf16(
                    out_target,
                    stripe_in,
                    stripe_base=s_base_p,
                    stripe_rows=s_rows_p,
                    isl_rank_off=my_isl_off,
                    **scatter_kwargs,
                )

        for ci in range(n_chunks):
            off = ci * chunk_cap
            b = ci & 1
            if len(pending_s3) >= 2:
                _drain_one_s3()

            c_isl0 = [max(0, min(chunk_cap, q0[j] - off)) for j in range(4)]
            c_isl1 = [max(0, min(chunk_cap, q1[j] - off)) for j in range(4)]
            r_cnt = c_isl0 + c_isl1
            r_base = [b0[j] + off for j in range(4)] + [t0 + b1[j] + off for j in range(4)]
            c0 = c_isl0[self.local_idx]
            c1 = c_isl1[self.local_idx]
            tot_pair = c0 + c1
            pp_sl = pp_b[b][: max(1, tot_pair)]

            v3_kwargs = {}
            if local_mask_ok:
                v3_kwargs = {
                    "island_ep_base": island_ep_base,
                    "ep_per_rank": ep_per_rank,
                    "local_mask_mode": True,
                }
            sparse_ws.reduce_scatter_v3(
                pp_sl,
                inp,
                hint.topk_ids,
                rank_base_row=r_base,
                rank_chunk_rows=r_cnt,
                ep_start=hint.ep_start,
                ep_end=hint.ep_end,
                **v3_kwargs,
            )
            self._p3_ev_rs_s1[b].record(main_s)

            c_self = c0 if self.island_idx == 0 else c1
            c_peer = c1 if self.island_idx == 0 else c0
            self_row_off = 0 if self.island_idx == 0 else c0
            # In-place elementwise BF16 add into pp_b[b][self_row_off : self_row_off + c_self]
            # (disjoint from peer slice read by D2H -> 0 B extra staging VRAM!).
            out_sl = (
                pp_b[b][self_row_off : self_row_off + c_self]
                if c_self > 0
                else self._p3_dummy_bf16
            )
            prev_dma_b = self._launch_varlen_rs_shm(
                shm_ws=shm_ws,
                use_dma=True,
                use_dual_ce=use_dual_ce,
                d2h_s=d2h_s,
                h2d_s=h2d_s,
                b=b,
                prev_dma_b=prev_dma_b,
                out_sl=out_sl,
                pp_sl=pp_sl,
                rx_sc_b=rx_sc[b],
                c_self=c_self,
                c_peer=c_peer,
                row_bytes=row_bytes,
                write_remote=write_remote,
                defer_add_to_scatter=fuse_scatter_add,
            )
            my_s_base = [(b0[j] if self.island_idx == 0 else b1[j]) + off for j in range(4)]
            my_s_rows = c_isl0 if self.island_idx == 0 else c_isl1
            pending_s3.append((b, my_s_base, my_s_rows, self_row_off, c_self))

        while pending_s3:
            _drain_one_s3()
        return output

    def hierarchical_varlen_sparse_rs(
        self, output: torch.Tensor, inp: torch.Tensor, sizes: list[int]
    ) -> torch.Tensor:
        """Double-buffered chunk-pipelined 2-stage warp-sparse RS for uniform, varlen & striped prefill."""
        hint = getattr(self, "_sparse_rs_hint", None)
        self._sparse_rs_hint = None
        assert hint is not None
        ag_meta = getattr(self, "_p4_ag_meta", None)
        self._p4_ag_meta = None
        local_mask_ok = self._can_use_local_mask(hint, ag_meta)

        sparse_ws = self._sparse_rs_ws
        hidden = inp.shape[1]
        is_uniform = len(set(sizes)) == 1 and sizes[0] > 0
        use_dma = (not is_uniform) or (
            (bool(envs.SGLANG_SM120_PREFILL_DMA_SHM.get()) or p4_dual_ce_dma_enabled())
            and self._shm_dma_ws is not None
        )
        if (
            use_dma
            and self._shm_dma_ws is not None
            and p4_striped_prefill_rs_enabled()
            and should_use_striped_varlen(sizes)
            and hasattr(sparse_ws, "scatter_stripes_bf16")
        ):
            return self._hierarchical_striped_sparse_rs(
                output, inp, sizes, hint=hint, local_mask_ok=local_mask_ok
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
        d2h_s = self._p3_shm_stream
        h2d_s = getattr(self, "_p4_shm_h2d_stream", None)
        use_dual_ce = (
            use_dma
            and p4_dual_ce_dma_enabled()
            and h2d_s is not None
            and hasattr(shm_ws, "dma_next_slot")
            and len(getattr(self, "_p4_ev_dma_bar", [])) == 2
            and len(getattr(self, "_p4_ev_h2d_done", [])) == 2
        )
        use_v4_flat = (
            is_uniform
            and hasattr(sparse_ws, "reduce_scatter_v4")
            and (p4_sparse_rs_v4_enabled() or bool(getattr(sparse_ws, "compact_slots", False)))
        )
        ep_per_rank = int(hint.ep_end) - int(hint.ep_start)
        island_ep_base = self.island_idx * 4 * ep_per_rank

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

        prev_dma_b: Optional[int] = None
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
                if use_v4_flat:
                    sparse_ws.reduce_scatter_v4(
                        pp_sl,
                        inp,
                        hint.topk_ids,
                        ep_start=hint.ep_start,
                        ep_end=hint.ep_end,
                        island_ep_base=island_ep_base,
                        ep_per_rank=ep_per_rank,
                        island_mode=0,
                        local_mask_mode=local_mask_ok,
                        input_rank_stride_rows=sizes[0],
                        row_offset=off,
                    )
                else:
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
                v3_kwargs = {}
                if local_mask_ok:
                    v3_kwargs = {
                        "island_ep_base": island_ep_base,
                        "ep_per_rank": ep_per_rank,
                        "local_mask_mode": True,
                    }
                sparse_ws.reduce_scatter_v3(
                    pp_sl,
                    inp,
                    hint.topk_ids,
                    rank_base_row=r_base,
                    rank_chunk_rows=r_cnt,
                    ep_start=hint.ep_start,
                    ep_end=hint.ep_end,
                    **v3_kwargs,
                )
            self._p3_ev_rs_s1[b].record(main_s)

            c_self = c0 if self.island_idx == 0 else c1
            c_peer = c1 if self.island_idx == 0 else c0
            out_sl = output[off : off + c_self] if c_self > 0 else self._p3_dummy_bf16
            prev_dma_b = self._launch_varlen_rs_shm(
                shm_ws=shm_ws,
                use_dma=use_dma,
                use_dual_ce=use_dual_ce,
                d2h_s=d2h_s,
                h2d_s=h2d_s,
                b=b,
                prev_dma_b=prev_dma_b,
                out_sl=out_sl,
                pp_sl=pp_sl,
                rx_sc_b=rx_sc[b] if rx_sc is not None else None,
                c_self=c_self,
                c_peer=c_peer,
                row_bytes=hidden * 2,
                write_remote=write_remote,
            )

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
        # Consume one-shot routing hint & AG metadata immediately so they can never leak.
        hint = getattr(self, "_sparse_rs_hint", None)
        self._sparse_rs_hint = None
        ag_meta = getattr(self, "_p4_ag_meta", None)
        self._p4_ag_meta = None

        rows, hidden = output.shape
        k = self.island_size
        sparse_ws = getattr(self, "_sparse_rs_ws", None)
        use_sparse = (
            sparse_ws is not None
            and self.world_size == 8
            and k == 4
            and self._valid_sparse_hint(hint, inp)
            and (
                (
                    rows <= sparse_ws.max_chunk_rows
                    and (
                        bool(envs.SGLANG_SM120_SPARSE_IPC_RS.get())
                        or p4_decode_pipelined_rs_enabled()
                    )
                )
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
                self._p4_ag_meta = ag_meta
                return self.hierarchical_varlen_sparse_rs(output, inp, [rows] * 8)

            local_mask_ok = self._can_use_local_mask(hint, ag_meta)
            ep_per_rank = int(hint.ep_end) - int(hint.ep_start)
            island_ep_base = self.island_idx * 4 * ep_per_rank
            n_real_self = (
                ag_meta.n_real_ptr
                if (
                    p4_shm_nreal_pad_skip_enabled()
                    and ag_meta is not None
                    and ag_meta.n_real_ptr is not None
                    and ag_meta.peer_n_real_valid
                    and ag_meta.rows == rows
                    and ag_meta.topk_ids_ptr == int(hint.topk_ids.data_ptr())
                )
                else None
            )
            n_real_peer = (
                getattr(self, "_p4_pair_peer_n_real", None)
                if n_real_self is not None
                else None
            )

            # Phase 4: Decode CUDA-Graph Island-Split Pipelined RS (M_loc <= chunk_cap).
            # Reduces peer_island first -> event -> CG-safe SHM/DMA RS on _p3_shm_stream
            # overlapped with own_island IPC RS on main_s -> wait + bf16_add_u4!
            # Live SM120 silicon (#50): "sm" beats "dma" across all M>=16..256 (-22.6%..-46.0%),
            # while serial v4 beats pipelined for M<=8 (47.0 vs 48.7us).
            row_bytes = hidden * 2
            mode = p4_decode_pipelined_rs_mode()
            want_sm_pipe = mode in ("sm", "auto")
            cg_dma_ws = getattr(self, "_shm_cg_dma_ws", None)
            shm_pair_ws = getattr(self, "_shm_pair_ws", None)
            can_dma_pipe = (
                cg_dma_ws is not None
                and rows * row_bytes <= cg_dma_ws.slot_bytes
                and hasattr(cg_dma_ws, "cg_dma_rs_exchange")
                and hasattr(cg_dma_ws, "bf16_add_u4")
            )
            can_sm_pipe = (
                shm_pair_ws is not None
                and envs.SGLANG_SM120_HIER_SHM_PAIR.get()
                and rows * row_bytes <= shm_pair_ws.slot_bytes
                and hasattr(shm_pair_ws, "reduce_scatter_nreal")
                and hasattr(shm_pair_ws, "bf16_add_u4")
            )
            use_sm_pipe = want_sm_pipe and can_sm_pipe
            use_dma_pipe = (mode == "dma" and can_dma_pipe) or (
                mode == "auto" and (not use_sm_pipe) and can_dma_pipe
            )
            if (
                rows >= p4_decode_pipelined_rs_min_rows()
                and rows <= sparse_ws.max_chunk_rows
                and p4_decode_pipelined_rs_enabled()
                and getattr(self, "_p3_shm_stream", None) is not None
                and getattr(self, "_p4_ev_dec_rs_peer", None) is not None
                and getattr(self, "_p4_ev_dec_rs_shm", None) is not None
                and hasattr(sparse_ws, "reduce_scatter_v4")
                and (use_dma_pipe or use_sm_pipe)
            ):
                main_s = torch.cuda.current_stream()
                shm_s = self._p3_shm_stream
                write_remote = bool(envs.SGLANG_SM120_HIER_SHM_WRITE_REMOTE.get())
                if (
                    len(self._p3_rs_pp_b) >= 1
                    and self._p3_rs_pp_b[0].shape[0] >= 2 * rows
                    and self._p3_rs_pp_b[0].shape[1] == hidden
                ):
                    pp_peer = self._p3_rs_pp_b[0][:rows]
                    pp_own = self._p3_rs_pp_b[0][rows : 2 * rows]
                else:
                    pp_tmp = torch.empty((2 * rows, hidden), dtype=inp.dtype, device=inp.device)
                    pp_peer = pp_tmp[:rows]
                    pp_own = pp_tmp[rows : 2 * rows]
                if (
                    len(self._p3_rs_rx_sc) >= 1
                    and self._p3_rs_rx_sc[0].shape[0] >= rows
                    and self._p3_rs_rx_sc[0].shape[1] == hidden
                ):
                    rx_sc = self._p3_rs_rx_sc[0][:rows]
                else:
                    rx_sc = torch.empty((rows, hidden), dtype=inp.dtype, device=inp.device)

                peer_island_mode = 2 if self.island_idx == 0 else 1
                own_island_mode = 1 if self.island_idx == 0 else 2
                # Half 1: intra-NUMA sparse IPC RS for peer_island rows ONLY.
                sparse_ws.reduce_scatter_v4(
                    pp_peer,
                    inp,
                    hint.topk_ids,
                    ep_start=hint.ep_start,
                    ep_end=hint.ep_end,
                    island_ep_base=island_ep_base,
                    ep_per_rank=ep_per_rank,
                    island_mode=peer_island_mode,
                    local_mask_mode=local_mask_ok,
                    input_rank_stride_rows=rows,
                    row_offset=0,
                )
                self._p4_ev_dec_rs_peer.record(main_s)
                # Fork cross-NUMA SHM exchange onto shm_s concurrently with Half 2.
                with torch.cuda.stream(shm_s):
                    shm_s.wait_event(self._p4_ev_dec_rs_peer)
                    if use_dma_pipe:
                        cg_dma_ws.cg_dma_rs_exchange(
                            pp_peer,
                            rx_sc,
                            nbytes=rows * row_bytes,
                            write_remote=write_remote,
                        )
                    else:
                        shm_pair_ws.reduce_scatter_nreal(
                            rx_sc,
                            pp_peer,
                            n_real_self_ptr=n_real_self,
                            n_real_peer_ptr=n_real_peer,
                            rows=rows,
                            row_bytes=row_bytes,
                            write_remote=write_remote,
                            exchange_only=True,
                            blocks=32,
                        )
                    self._p4_ev_dec_rs_shm.record(shm_s)
                # Half 2: intra-NUMA sparse IPC RS for own_island rows (overlapped!).
                sparse_ws.reduce_scatter_v4(
                    pp_own,
                    inp,
                    hint.topk_ids,
                    ep_start=hint.ep_start,
                    ep_end=hint.ep_end,
                    island_ep_base=island_ep_base,
                    ep_per_rank=ep_per_rank,
                    island_mode=own_island_mode,
                    local_mask_mode=local_mask_ok,
                    input_rank_stride_rows=rows,
                    row_offset=0,
                )
                # Join & final bit-exact BF16 FP32-accum add.
                main_s.wait_event(self._p4_ev_dec_rs_shm)
                add_ws = cg_dma_ws if use_dma_pipe else shm_pair_ws
                add_ws.bf16_add_u4(pp_own, rx_sc, output, nbytes=rows * row_bytes)
                return output

            variant = (
                1
                if envs.SGLANG_SM120_SPARSE_IPC_RS_VARIANT.get().strip().lower()
                == "pix"
                else 0
            )
            use_v4_flat = (
                variant == 0
                and hasattr(sparse_ws, "reduce_scatter_v4")
                and (p4_sparse_rs_v4_enabled() or bool(getattr(sparse_ws, "compact_slots", False)))
            )
            chunk_cap = sparse_ws.max_chunk_rows
            pair_partial = torch.empty(
                (2 * min(rows, chunk_cap), hidden), dtype=inp.dtype, device=inp.device
            )
            for off in range(0, rows, chunk_cap):
                c_rows = min(chunk_cap, rows - off)
                pp = pair_partial[: 2 * c_rows]
                # Stage 1: 4-rank intra-NUMA bit-exact sparse IPC RS (reads canonical [2, 4, L, D] directly).
                if use_v4_flat:
                    sparse_ws.reduce_scatter_v4(
                        pp,
                        inp,
                        hint.topk_ids,
                        ep_start=hint.ep_start,
                        ep_end=hint.ep_end,
                        island_ep_base=island_ep_base,
                        ep_per_rank=ep_per_rank,
                        island_mode=0,
                        local_mask_mode=local_mask_ok,
                        input_rank_stride_rows=rows,
                        row_offset=off,
                    )
                else:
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
                # Stage 2: paired cross-NUMA 2-rank RS (Pinned-SHM w/ optional n_real skip or 2-rank NCCL).
                if off == 0 and c_rows == rows and n_real_self is not None and n_real_peer is not None:
                    self._pair_reduce_scatter(
                        output[off : off + c_rows],
                        pp,
                        n_real_self_ptr=n_real_self,
                        n_real_peer_ptr=n_real_peer,
                    )
                else:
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
        self._p4_ag_nreal_hint = None
        self._p4_ag_meta = None
        self._p4_pair_nreal_recorded = False
        self._p4_pair_peer_n_real = None
        self._p3_ag_peer_rx_b = []
        self._p3_rs_pp_b = []
        self._p3_rs_rx_sc = []
        for attr in ("_shm_pair_ws", "_shm_dma_ws", "_shm_cg_dma_ws", "_sparse_rs_ws", "_sparse_ag_ws", "_ag_ws", "_rs_ws"):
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
