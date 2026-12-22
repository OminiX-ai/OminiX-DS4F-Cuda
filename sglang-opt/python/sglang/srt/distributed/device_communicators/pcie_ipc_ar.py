# SPDX-License-Identifier: Apache-2.0
"""FlashInfer PCIe-IPC all-reduce for switch-free intra-node machines.

FlashInfer's ``pcie_ipc_comm`` targets hosts where every peer transfer crosses the
CPU root complex -- no NVLink, no multicast. The existing custom all-reduce
backends assume one of those fabrics, so on such a host every per-layer reduction
falls back to NCCL, which leaves a large margin on the table at decode sizes.

Why the kernel wins here
------------------------
Naive all-to-all peer writes collapse on this fabric, and the collapse worsens
with the number of concurrently writing blocks. FlashInfer's kernels instead
*stage* their pushes so each rank has exactly one outbound and one inbound stream
at any instant, and the 8-rank path keeps a 4+4 island decomposition so the
scarce cross-socket link carries the minimum. Measured on one 8x SM120 host
(GPUs 0-3 and 4-7 on separate NUMA nodes), against NCCL, hidden 6144 bf16:

=========  ===========  ==========  =========
Message    FlashInfer   NCCL        Speed-up
=========  ===========  ==========  =========
12 KiB     5.3 us       205.1 us    38.8x
96 KiB     15.3 us      584.9 us    38.2x
384 KiB    34.6 us      1169.3 us   33.8x
100 MiB    8.5 ms       50.4 ms     5.9x
=========  ===========  ==========  =========

:meth:`PcieIpcAllReduceWorkspace.supports` reports whether the kernels can run
a shape, not whether they beat NCCL on it, so the workspace bound below is what
keeps the reductions this backend should not serve on NCCL.

Workspace sizing
----------------
The workspace is sized for the widest decode reduction the runner will issue,
``max_bs * draft_tokens * hidden``. The bound is a row count, not a phase
split: a prefill chunk narrower than it is admitted too. What the bound rules
out is the full-width prefill chunk, which is orders of magnitude larger, and
there NCCL's ring is the better algorithm. Measured at 8 ranks, TP8, 8k
context, against NCCL as the baseline:

===================  ==========  ==========  ===============
Workspace            TTFT        TPOT        Output tok/s
===================  ==========  ==========  ===============
NCCL only            1910 ms     21.14 ms    35.02
prefill-sized        3176 ms     13.64 ms    38.43
decode-sized         1849 ms     13.62 ms    48.05
===================  ==========  ==========  ===============

Handing prefill to these kernels costs 66% on TTFT and buys nothing on TPOT.
The decode-sized workspace keeps the whole TPOT win, stays level with NCCL on
TTFT, and is the only one of the three that is not worse than NCCL anywhere we
measured. It is also ~250x smaller, which matters at long context: at 128k with
4 concurrent requests the prefill-sized workspace regressed TPOT by 45%, and
that regression disappears when it is sized for decode.

The bound comes from the resolved decode config, but the hidden size is not
known when the group is built, so the workspace is created on the first
eligible tensor, whose trailing dimension is exactly that hidden size. Ranks
run the same sequence of reductions, so they all reach that first call with the
same shape and build the same workspace. ``SGLANG_PCIE_IPC_MAX_NUMEL`` overrides
the derivation for deployments that want to hand larger reductions to the
kernels anyway.
"""

import functools
import logging
from typing import Any, Optional

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# The kernels build IPC channels for these world sizes only.
_SUPPORTED_WORLD_SIZES = (2, 4, 8)

# Fallback decode width when the server args are absent (unit tests, embedded
# use). Covers the batch sizes we serve; anything larger stays on NCCL.
_FALLBACK_DECODE_WIDTH = 64


#: attention_tp / moe_tp carry no pynccl or custom
#: all-reduce communicator, so a reduction dispatched to them asserts.
_ELIGIBLE_GROUP_NAMES = frozenset({"tp"})


@functools.lru_cache(maxsize=None)
def _warn_deterministic_wins() -> None:
    logger.warning(
        "Deterministic inference is on; leaving PCIe-IPC all-reduce off. Its "
        "kernels pick a tactic per shape, so the reduction order would follow "
        "the batch shape."
    )


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether two contiguous tensors overlap in device memory."""
    a_start = a.data_ptr()
    a_end = a_start + a.numel() * a.element_size()
    b_start = b.data_ptr()
    b_end = b_start + b.numel() * b.element_size()
    return max(a_start, b_start) < min(a_end, b_end)


def _ag_rs_tune_batches(max_rows: int) -> tuple[int, ...]:
    """Row counts for AG/RS autotuning, covering powers of two and DSpark (6x) steps."""
    candidates = (
        1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512
    )
    rows = [r for r in candidates if r <= max_rows]
    if max_rows >= 1 and max_rows not in rows:
        rows.append(max_rows)
    return tuple(rows)


def _is_cuda_stream_capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except (RuntimeError, getattr(torch, "AcceleratorError", RuntimeError)):
        return False


def eligible_group(
    *, group_name: Optional[str], world_size: int, deterministic: bool
) -> bool:
    """Whether ``GroupCoordinator`` should build this backend for a group."""
    ar_on = envs.SGLANG_ENABLE_PCIE_IPC_ALLREDUCE.get()
    ag_on = envs.SGLANG_ENABLE_PCIE_IPC_ALLGATHER.get()
    rs_on = envs.SGLANG_ENABLE_PCIE_IPC_REDUCE_SCATTER.get()
    if not (
        (ar_on or ag_on or rs_on)
        and world_size > 1
        and group_name in _ELIGIBLE_GROUP_NAMES
    ):
        return False
    # Reduction tactics are chosen per shape, so AR/RS reduction order would
    # follow the batch shape; all-gather moves opaque 16-byte packs and stays
    # bitwise identical to NCCL.
    if deterministic:
        if ar_on or rs_on:
            _warn_deterministic_wins()
        return bool(ag_on)
    return True


@functools.lru_cache(maxsize=None)
def _warn_untuned_dtype(dtype: torch.dtype) -> None:
    """Once per dtype: a per-layer warning would be issued thousands of times."""
    logger.warning(
        "FlashInfer PCIe-IPC all-reduce serves bf16 only; %s reductions stay on NCCL.",
        dtype,
    )


def _autotune_disabled() -> bool:
    """Whether the operator asked for no FlashInfer autotuning."""
    from sglang.srt.runtime_context import get_exec

    try:
        return bool(get_exec().kernel.disable_flashinfer_autotune)
    except ValueError:
        return False


def _decode_width() -> Optional[int]:
    """Rows in the widest decode reduction, or None when the config is unavailable.

    Decode runs inside a captured graph, so the largest captured batch bounds
    the reduction. ``max_bs`` counts requests, not rows: a speculative forward
    verifies several draft tokens per sequence, so the row count is
    ``max_bs * draft tokens``, as in
    ``runtime_context.cutedsl_moe_max_num_tokens``.
    """
    from sglang.srt.runtime_context import get_exec, get_spec

    try:
        cg_config = get_exec().graph.cuda_graph_config
        spec = get_spec()
    except ValueError:
        # Embedded and unit-test use have no runtime context; the caller then
        # sizes from a fixed width that ignores the server args, so say so.
        logger.warning(
            "FlashInfer PCIe-IPC has no runtime context to read the decode "
            "width from; falling back to a fixed bound."
        )
        return None
    if cg_config is None or not cg_config.decode.max_bs:
        return None
    rows_per_req = (
        (spec.speculative_num_draft_tokens or 1) if spec.speculative_algorithm else 1
    )
    return cg_config.decode.max_bs * rows_per_req


def _tune_cache_path(world_size: int) -> Optional[str]:
    """Where FlashInfer should persist the measured tactics.

    Named explicitly rather than left to default, because the tuning run has to
    write the file for the *next* server to reuse it; a workspace built without
    a cache path measures every start.
    """
    try:
        from flashinfer.comm.pcie_ipc_tuning import default_cache_path

        return str(default_cache_path(world_size))
    except (AttributeError, ImportError):
        return None


def _tune_batches(max_rows: int) -> tuple[int, ...]:
    """Row counts to profile, bounded by what the workspace can actually take.

    The autotuner measures one tactic per shape, so profiling rows the workspace
    would reject is wasted startup time. Powers of two cover the captured decode
    batches; ``max_rows`` is appended because it is the widest reduction served
    and is not always a power of two.
    """
    rows = [r for r in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512) if r <= max_rows]
    if max_rows >= 1 and max_rows not in rows:
        rows.append(max_rows)
    return tuple(rows)


class PcieIpcCommunicator:
    """Adapter between ``GroupCoordinator`` and FlashInfer's PCIe-IPC collectives."""

    # Class-level defaults keep __new__ test stubs backwards-compatible.
    _ar_enabled: bool = True
    _ag_enabled: bool = False
    _rs_enabled: bool = False
    ag_max_numel: int = 0
    rs_max_numel: int = 0
    _ag_workspace: Optional[Any] = None
    _rs_workspace: Optional[Any] = None
    _ag_bound_stream: Optional[torch.cuda.Stream] = None
    _rs_bound_stream: Optional[torch.cuda.Stream] = None
    _ag_workspace_cls: Optional[Any] = None
    _rs_workspace_cls: Optional[Any] = None
    _ag_build_failed: bool = False
    _rs_build_failed: bool = False

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device | int,
        cpu_group: Optional[ProcessGroup] = None,
        *,
        deterministic: bool = False,
    ):
        self.disabled = True
        self.max_numel = 0
        self.ag_max_numel = 0
        self.rs_max_numel = 0
        self._workspace: Optional[Any] = None
        self._ag_workspace: Optional[Any] = None
        self._rs_workspace: Optional[Any] = None
        self._bound_stream: Optional[torch.cuda.Stream] = None
        self._ag_bound_stream: Optional[torch.cuda.Stream] = None
        self._rs_bound_stream: Optional[torch.cuda.Stream] = None
        self._cpu_group = cpu_group
        self._max_rows: Optional[int] = None
        self._workspace_cls: Optional[Any] = None
        self._ag_workspace_cls: Optional[Any] = None
        self._rs_workspace_cls: Optional[Any] = None
        self._build_failed = False
        self._ag_build_failed = False
        self._rs_build_failed = False

        ar_env = envs.SGLANG_ENABLE_PCIE_IPC_ALLREDUCE.get()
        ag_env = envs.SGLANG_ENABLE_PCIE_IPC_ALLGATHER.get()
        rs_env = envs.SGLANG_ENABLE_PCIE_IPC_REDUCE_SCATTER.get()
        if not (ar_env or ag_env or rs_env):
            # Direct construction in tests with default env keeps legacy AR behavior.
            ar_env = True
        self._ar_enabled = bool(ar_env and not deterministic)
        self._ag_enabled = bool(ag_env)
        self._rs_enabled = bool(rs_env and not deterministic)

        world_size = dist.get_world_size(group=group)
        if world_size not in _SUPPORTED_WORLD_SIZES:
            logger.debug(
                "FlashInfer PCIe-IPC skipped: unsupported world size %d",
                world_size,
            )
            return

        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        if device.type != "cuda":
            return

        if self._ar_enabled:
            try:
                from flashinfer.comm import PcieIpcAllReduceWorkspace

                self._workspace_cls = PcieIpcAllReduceWorkspace
            except ImportError:
                logger.warning(
                    "SGLANG_ENABLE_PCIE_IPC_ALLREDUCE is set but this FlashInfer "
                    "build has no PcieIpcAllReduceWorkspace; falling back to NCCL."
                )
                self._ar_enabled = False

        if self._ag_enabled:
            try:
                from flashinfer.comm import PcieIpcAllGatherWorkspace

                self._ag_workspace_cls = PcieIpcAllGatherWorkspace
            except ImportError:
                logger.warning(
                    "SGLANG_ENABLE_PCIE_IPC_ALLGATHER is set but this FlashInfer "
                    "build has no PcieIpcAllGatherWorkspace; falling back to NCCL."
                )
                self._ag_enabled = False

        if self._rs_enabled:
            try:
                from flashinfer.comm import PcieIpcReduceScatterWorkspace

                self._rs_workspace_cls = PcieIpcReduceScatterWorkspace
            except ImportError:
                logger.warning(
                    "SGLANG_ENABLE_PCIE_IPC_REDUCE_SCATTER is set but this FlashInfer "
                    "build has no PcieIpcReduceScatterWorkspace; falling back to NCCL."
                )
                self._rs_enabled = False

        if not (self._ar_enabled or self._ag_enabled or self._rs_enabled):
            return

        # Workspaces are built on prepare() or first eligible tensor: sizing
        # needs the hidden size, which the group does not know yet.
        self._group = group
        self._device = device
        self._world_size = world_size
        self.disabled = False
        active = [
            name
            for name, on in (
                ("all-reduce", self._ar_enabled),
                ("all-gather", self._ag_enabled),
                ("reduce-scatter", self._rs_enabled),
            )
            if on
        ]
        logger.info(
            "FlashInfer PCIe-IPC enabled for %s (world=%d, workspace sized on "
            "prepare or first collective)",
            ", ".join(active),
            world_size,
        )

    def _ensure_workspace(self, inp: torch.Tensor) -> bool:
        """Build the workspace for the widest decode, using ``inp`` for the hidden size.

        Every rank issues the same reductions in the same order, so they all arrive
        here with the same shape and agree on ``max_numel`` without extra exchange.
        """
        if self._workspace is not None:
            return True
        if self._build_failed:
            return False

        hidden = inp.shape[-1]
        override = envs.SGLANG_PCIE_IPC_MAX_NUMEL.get()
        if override:
            max_numel = override
        else:
            # The runner's width is already clamped to the request pool;
            # _decode_width() can only re-derive it.
            width = self._max_rows if self._max_rows else _decode_width()
            if width is None:
                # Admits a different set of batches than the server issues;
                # every reduction outside it silently uses NCCL.
                logger.warning(
                    "FlashInfer PCIe-IPC is sizing its workspace from the fixed "
                    "fallback width %d, not from this server's decode config; "
                    "set SGLANG_PCIE_IPC_MAX_NUMEL to override.",
                    _FALLBACK_DECODE_WIDTH,
                )
                width = _FALLBACK_DECODE_WIDTH
            max_numel = width * hidden

        try:
            self._workspace = self._workspace_cls(
                group=self._group,
                max_numel=max_numel,
                dtype=torch.bfloat16,
                tune_batches=_tune_batches(max_numel // hidden),
                tune_cache=_tune_cache_path(self._world_size),
            )
        except Exception as e:
            logger.warning(
                "FlashInfer PCIe-IPC workspace (max_numel=%d) failed: %s; "
                "reductions stay on NCCL",
                max_numel,
                e,
            )
            self._build_failed = True
            if not (self._ag_enabled or self._rs_enabled):
                self.disabled = True
            return False

        self.max_numel = max_numel
        logger.info(
            "FlashInfer PCIe-IPC workspace built (world=%d, max_numel=%d, hidden=%d)",
            self._world_size,
            max_numel,
            hidden,
        )
        self._tune(hidden)
        return True

    def _resolve_max_numel(self, hidden: int) -> int:
        override = envs.SGLANG_PCIE_IPC_MAX_NUMEL.get()
        if override:
            return override
        width = self._max_rows if self._max_rows else _decode_width()
        if width is None:
            logger.warning(
                "FlashInfer PCIe-IPC is sizing its workspace from the fixed "
                "fallback width %d, not from this server's decode config; "
                "set SGLANG_PCIE_IPC_MAX_NUMEL to override.",
                _FALLBACK_DECODE_WIDTH,
            )
            width = _FALLBACK_DECODE_WIDTH
        return width * hidden

    def _ensure_ag_workspace(self, shard: torch.Tensor) -> bool:
        if self._ag_workspace is not None:
            return True
        if (
            self._ag_build_failed
            or not self._ag_enabled
            or self._ag_workspace_cls is None
        ):
            return False
        if _is_cuda_stream_capturing():
            return False
        hidden = shard.shape[-1]
        max_numel = self._resolve_max_numel(hidden)
        try:
            self._ag_workspace = self._ag_workspace_cls(
                group=self._group,
                max_numel=max_numel,
                dtype=torch.bfloat16,
                tune_batches=_ag_rs_tune_batches(max_numel // hidden),
            )
        except Exception as e:
            logger.warning(
                "FlashInfer PCIe-IPC all-gather workspace (max_numel=%d) failed: %s; "
                "all-gather stays on NCCL",
                max_numel,
                e,
            )
            self._ag_build_failed = True
            return False
        self.ag_max_numel = max_numel
        logger.info(
            "FlashInfer PCIe-IPC all-gather workspace built (world=%d, max_numel=%d, "
            "hidden=%d, ordered_4plus4=%s)",
            self._world_size,
            max_numel,
            hidden,
            getattr(self._ag_workspace, "ordered_4plus4", None),
        )
        self._tune_collective(self._ag_workspace, "all-gather", hidden, max_numel)
        return True

    def _ensure_rs_workspace(self, shard: torch.Tensor) -> bool:
        if self._rs_workspace is not None:
            return True
        if (
            self._rs_build_failed
            or not self._rs_enabled
            or self._rs_workspace_cls is None
        ):
            return False
        if _is_cuda_stream_capturing():
            return False
        hidden = shard.shape[-1]
        max_numel = self._resolve_max_numel(hidden)
        try:
            self._rs_workspace = self._rs_workspace_cls(
                group=self._group,
                max_numel=max_numel,
                dtype=torch.bfloat16,
                tune_batches=_ag_rs_tune_batches(max_numel // hidden),
            )
        except Exception as e:
            logger.warning(
                "FlashInfer PCIe-IPC reduce-scatter workspace (max_numel=%d) failed: %s; "
                "reduce-scatter stays on NCCL",
                max_numel,
                e,
            )
            self._rs_build_failed = True
            return False
        self.rs_max_numel = max_numel
        logger.info(
            "FlashInfer PCIe-IPC reduce-scatter workspace built (world=%d, max_numel=%d, "
            "hidden=%d, ordered_4plus4=%s)",
            self._world_size,
            max_numel,
            hidden,
            getattr(self._rs_workspace, "ordered_4plus4", None),
        )
        self._tune_collective(self._rs_workspace, "reduce-scatter", hidden, max_numel)
        return True

    def _tune_collective(
        self, workspace: Any, label: str, hidden: int, max_numel: int
    ) -> None:
        if _autotune_disabled():
            logger.info(
                "FlashInfer PCIe-IPC %s: --disable-flashinfer-autotune is set; "
                "keeping FlashInfer's seed policy.",
                label,
            )
            return
        from flashinfer.autotuner import AutoTuner

        if AutoTuner.get().is_tuning_mode:
            logger.warning(
                "FlashInfer PCIe-IPC %s reached its first call inside another "
                "autotune context; skipping autotune and keeping the seed policy. "
                "Call PcieIpcCommunicator.prepare() from warmup to tune.",
                label,
            )
            return
        if _is_cuda_stream_capturing():
            logger.warning(
                "FlashInfer PCIe-IPC %s reached its first call inside a graph "
                "capture; skipping autotune and keeping the seed policy.",
                label,
            )
            return
        hiddens = [hidden]
        if label == "all-gather" and hidden % 32 == 0:
            # Also tune 16B-aligned MXFP8 packed bf16 widths when enabled so
            # MXFP8 / routed-MXFP8 decode all-gather hits measured tactics.
            extra_widths: list[int] = []
            if (
                hasattr(envs, "SGLANG_ENABLE_DP_GATHER_MXFP8")
                and envs.SGLANG_ENABLE_DP_GATHER_MXFP8.get()
            ):
                extra_widths.append(((hidden + hidden // 32 + 15) // 16 * 16) // 2)
            if (
                hasattr(envs, "SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER")
                and envs.SGLANG_ENABLE_SM120_ROUTED_MXFP8_GATHER.get()
            ):
                # Default top-k=6 routed MXFP8 row width (5328B -> 2664 bf16 elems at H=5120).
                extra_widths.append(((hidden + hidden // 32 + 48 + 15) // 16 * 16) // 2)
            for w in extra_widths:
                if w not in hiddens:
                    hiddens.append(w)
        try:
            tuned = workspace.tune(hiddens)
        except Exception as e:
            logger.warning(
                "FlashInfer PCIe-IPC %s autotune failed (%s); keeping the seed policy.",
                label,
                e,
            )
            return
        if not tuned:
            logger.warning(
                "FlashInfer PCIe-IPC %s autotune covered no shapes for hidden=%d "
                "(requested rows %s); keeping the seed policy.",
                label,
                hidden,
                _ag_rs_tune_batches(max_numel // hidden),
            )
            return
        logger.info(
            "FlashInfer PCIe-IPC %s autotuned %d shape(s) (hidden=%d, rows=%s)",
            label,
            len(tuned),
            hidden,
            _ag_rs_tune_batches(max_numel // hidden),
        )

    def prepare(self, *, hidden: int, max_rows: Optional[int] = None) -> None:
        """Build and measure ahead of the first collective.

        Tuning runs here rather than on the first collective, which may land
        inside graph capture or another autotune pass; ``_tune`` declines in
        both, leaving the kernels on FlashInfer's seed policy.

        ``max_rows`` is the widest per-rank decode row count the runner will issue.
        """
        if self.disabled:
            return
        self._max_rows = max_rows
        probe = torch.empty((1, hidden), dtype=torch.bfloat16, device=self._device)
        if self._ar_enabled and self._workspace is None:
            self._ensure_workspace(probe)
        if self._ag_enabled and self._ag_workspace is None:
            self._ensure_ag_workspace(probe)
        if self._rs_enabled and self._rs_workspace is None:
            self._ensure_rs_workspace(probe)

    def _tune(self, hidden: int) -> None:
        """Measure the launch tactics for this workspace's shapes.

        Without this the kernels run FlashInfer's seed policy, and ``supports``
        answers from that policy rather than from measurements on this host.
        Results persist to FlashInfer's cache, so only the first server pays.
        """
        if _autotune_disabled():
            logger.info(
                "FlashInfer PCIe-IPC all-reduce: --disable-flashinfer-autotune is "
                "set; keeping FlashInfer's seed policy."
            )
            return

        from flashinfer.autotuner import AutoTuner

        if AutoTuner.get().is_tuning_mode:
            # Reached through the lazy build, so tuning would start at
            # whatever point the first reduction happens; keep it to prepare().
            logger.warning(
                "FlashInfer PCIe-IPC all-reduce reached its first reduction inside "
                "another autotune context; skipping autotune and keeping the seed "
                "policy. Call PcieIpcCommunicator.prepare() from warmup to tune."
            )
            return
        if self._cpu_group is None:
            logger.warning(
                "FlashInfer PCIe-IPC all-reduce has no host group to autotune on; "
                "running FlashInfer's seed policy instead of measured tactics."
            )
            return
        if torch.cuda.is_current_stream_capturing():
            logger.warning(
                "FlashInfer PCIe-IPC all-reduce reached its first reduction inside "
                "a graph capture; skipping autotune and keeping the seed policy."
            )
            return
        try:
            tuned = self._workspace.tune(
                [hidden], dtype=torch.bfloat16, tune_group=self._cpu_group
            )
        except Exception as e:
            logger.warning(
                "FlashInfer PCIe-IPC autotune failed (%s); keeping the seed policy.",
                e,
            )
            return
        # Report what tune() covered, not that it returned: it declines shapes
        # silently, and a log line that only proves no exception was raised is
        # how an autotune that measured nothing reads as a success.
        if not tuned:
            logger.warning(
                "FlashInfer PCIe-IPC autotune covered no shapes for hidden=%d "
                "(requested rows %s); the kernels keep the seed policy.",
                hidden,
                _tune_batches(self.max_numel // hidden),
            )
            return
        logger.info(
            "FlashInfer PCIe-IPC all-reduce autotuned %d shape(s) (hidden=%d, rows=%s)",
            len(tuned),
            hidden,
            _tune_batches(self.max_numel // hidden),
        )

    def should_pcie_ipc_ar(self, inp: torch.Tensor) -> bool:
        """Whether this reduction should go to the kernels rather than NCCL.

        ``supports`` answers whether the kernels can run the tensor, not
        whether they beat NCCL on it, so the size bound above is what keeps
        prefill-sized reductions on NCCL.
        """
        if (
            self.disabled
            or not self._ar_enabled
            or not inp.is_contiguous()
            or inp.dim() < 2
        ):
            return False
        # FlashInfer keys tuning results by dtype, and only bf16 is tuned here.
        if inp.dtype is not torch.bfloat16:
            _warn_untuned_dtype(inp.dtype)
            return False
        if not self._ensure_workspace(inp):
            return False
        if inp.numel() > self.max_numel:
            return False
        return self._workspace.supports(inp)

    def pcie_ipc_all_reduce(self, inp: torch.Tensor) -> Optional[torch.Tensor]:
        """All-reduce ``inp``, rebinding the workspace when the stream changes.

        One workspace serves one stream: its epoch and arrival counters assume the
        calls sharing it are totally ordered. SGLang switches streams at phase
        boundaries -- graph capture, then replay -- so the binding is moved with
        the caller rather than kept on whichever stream got there first. This is
        safe because those phases do not overlap; it would not be safe if two
        streams issued reductions concurrently on the same group.
        """
        stream = torch.cuda.current_stream()
        if self._bound_stream is None or stream != self._bound_stream:
            self._workspace.rebind_stream()
            self._bound_stream = stream
        return self._workspace.all_reduce(inp)

    def should_pcie_ipc_ag(
        self, output: torch.Tensor, inp: torch.Tensor
    ) -> bool:
        """Whether ``all_gather_into_tensor(output, inp)`` should use PCIe IPC."""
        if (
            self.disabled
            or not self._ag_enabled
            or not inp.is_contiguous()
            or not output.is_contiguous()
            or inp.dim() != 2
            or output.dim() != 2
            or inp.dtype is not torch.bfloat16
            or output.dtype is not torch.bfloat16
            or inp.numel() == 0
            or output.shape != (inp.shape[0] * self._world_size, inp.shape[1])
            or inp.data_ptr() % 16 != 0
            or output.data_ptr() % 16 != 0
            or _tensors_overlap(inp, output)
        ):
            return False
        if not self._ensure_ag_workspace(inp):
            return False
        if inp.numel() > self.ag_max_numel:
            return False
        return bool(self._ag_workspace.supports(inp))

    def pcie_ipc_all_gather(
        self, output: torch.Tensor, inp: torch.Tensor
    ) -> torch.Tensor:
        stream = torch.cuda.current_stream()
        prev = self._ag_bound_stream
        if prev is None or stream != prev:
            if (
                prev is not None
                and not _is_cuda_stream_capturing()
                and hasattr(stream, "wait_stream")
            ):
                stream.wait_stream(prev)
            self._ag_workspace.rebind_stream()
            self._ag_bound_stream = stream
        return self._ag_workspace.all_gather(inp, out=output)

    def should_pcie_ipc_rs(
        self, output: torch.Tensor, inp: torch.Tensor
    ) -> bool:
        """Whether ``reduce_scatter_tensor(output, inp)`` should use PCIe IPC."""
        if (
            self.disabled
            or not self._rs_enabled
            or not inp.is_contiguous()
            or not output.is_contiguous()
            or inp.dim() != 2
            or output.dim() != 2
            or inp.dtype is not torch.bfloat16
            or output.dtype is not torch.bfloat16
            or output.numel() == 0
            or inp.shape != (output.shape[0] * self._world_size, output.shape[1])
            or inp.data_ptr() % 16 != 0
            or output.data_ptr() % 16 != 0
            or _tensors_overlap(inp, output)
        ):
            return False
        if not self._ensure_rs_workspace(output):
            return False
        if output.numel() > self.rs_max_numel:
            return False
        return bool(self._rs_workspace.supports(inp))

    def pcie_ipc_reduce_scatter(
        self, output: torch.Tensor, inp: torch.Tensor
    ) -> torch.Tensor:
        stream = torch.cuda.current_stream()
        prev = self._rs_bound_stream
        if prev is None or stream != prev:
            if (
                prev is not None
                and not _is_cuda_stream_capturing()
                and hasattr(stream, "wait_stream")
            ):
                stream.wait_stream(prev)
            self._rs_workspace.rebind_stream()
            self._rs_bound_stream = stream
        return self._rs_workspace.reduce_scatter(inp, out=output)

    def destroy(self) -> None:
        destroyed = False
        for attr in ("_workspace", "_ag_workspace", "_rs_workspace"):
            ws = getattr(self, attr, None)
            if ws is not None:
                setattr(self, attr, None)
                destroyed = True
                ws.destroy()
        if destroyed:
            self.disabled = True
