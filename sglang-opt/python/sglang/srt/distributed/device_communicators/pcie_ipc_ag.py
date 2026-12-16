# SPDX-License-Identifier: Apache-2.0
"""FlashInfer PCIe-IPC all-gather for small TP gathers on switch-free hosts.

On an 8x PCIe host without NVLink every TP all-gather (vocab-parallel logits of
the target, the DSpark markov bias per draft step) falls back to NCCL's ring,
which at decode sizes is latency bound (~35 us at 64 KiB, ~250 us at 1 MiB per
rank, 6 gathers per DSpark step). FlashInfer's PCIe-IPC all-gather uses the
same staged-push / 4+4 island scheme as its all-reduce.

One workspace per dtype, built before graph capture (``prepare``); a gather
that arrives before its workspace exists, or while a graph is being captured
without one, stays on NCCL. Every rank issues the same gathers in the same
order, so the ranks agree on which path a gather takes.
"""

import logging
from typing import Dict, Optional

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_SUPPORTED_WORLD_SIZES = (2, 4, 8)
_DTYPES = (torch.bfloat16, torch.float32)


def eligible_group(*, group_name: Optional[str], world_size: int) -> bool:
    return (
        envs.SGLANG_ENABLE_PCIE_IPC_ALLGATHER.get()
        and world_size in _SUPPORTED_WORLD_SIZES
        and group_name == "tp"
    )


class PcieIpcAllGatherCommunicator:
    def __init__(self, group: ProcessGroup, device: torch.device):
        self.disabled = True
        self._group = group
        self._device = device
        self._world_size = dist.get_world_size(group=group)
        self._workspaces: Dict[torch.dtype, object] = {}
        self._max_numel: Dict[torch.dtype, int] = {}
        self._bound_stream: Optional[torch.cuda.Stream] = None
        self._max_bytes = int(envs.SGLANG_PCIE_IPC_ALLGATHER_MAX_BYTES.get())
        try:
            from flashinfer.comm import PcieIpcAllGatherWorkspace  # noqa: F401
        except ImportError:
            logger.warning(
                "SGLANG_ENABLE_PCIE_IPC_ALLGATHER is set but FlashInfer has no "
                "PcieIpcAllGatherWorkspace; all-gathers stay on NCCL."
            )
            return
        self.disabled = False
        self._prepared = False

    def prepare(self) -> None:
        """Collective: build one workspace per dtype (outside graph capture)."""
        if self.disabled or self._prepared:
            return
        self._prepared = True
        from flashinfer.comm import PcieIpcAllGatherWorkspace

        try:
            from flashinfer.comm.pcie_ipc_collectives._ag_rs_tuning import (
                default_cache_path,
            )
        except ImportError:
            default_cache_path = None

        for dtype in _DTYPES:
            esize = torch.tensor([], dtype=dtype).element_size()
            max_numel = self._max_bytes // esize
            try:
                ws = PcieIpcAllGatherWorkspace(
                    group=self._group, max_numel=max_numel, dtype=dtype
                )
            except Exception as e:
                logger.warning(
                    "PCIe-IPC all-gather workspace (%s, max_numel=%d) failed: %s; "
                    "gathers of this dtype stay on NCCL",
                    dtype,
                    max_numel,
                    e,
                )
                continue
            self._workspaces[dtype] = ws
            self._max_numel[dtype] = max_numel
        logger.info(
            "FlashInfer PCIe-IPC all-gather workspaces: %s (max %d bytes per rank)",
            [str(d) for d in self._workspaces],
            self._max_bytes,
        )

    def should_use(self, output: torch.Tensor, inp: torch.Tensor) -> bool:
        if self.disabled or not self._workspaces:
            return False
        ws = self._workspaces.get(inp.dtype)
        if ws is None:
            return False
        if not (inp.is_contiguous() and output.is_contiguous()):
            return False
        if inp.numel() > self._max_numel[inp.dtype] or inp.numel() == 0:
            return False
        if output.numel() != inp.numel() * self._world_size:
            return False
        if output.data_ptr() % 16 or inp.data_ptr() % 16:
            return False
        return ws.supports(inp.view(inp.shape[0], -1) if inp.dim() != 2 else inp)

    def all_gather_into(self, output: torch.Tensor, inp: torch.Tensor) -> None:
        ws = self._workspaces[inp.dtype]
        stream = torch.cuda.current_stream()
        if self._bound_stream is None or stream != self._bound_stream:
            for w in self._workspaces.values():
                w.rebind_stream()
            self._bound_stream = stream
        inp2 = inp.view(inp.shape[0], -1) if inp.dim() != 2 else inp
        out2 = output.view(inp2.shape[0] * self._world_size, inp2.shape[1])
        ws.all_gather(inp2, out=out2)

    def destroy(self) -> None:
        for ws in self._workspaces.values():
            try:
                ws.destroy()
            except Exception:
                pass
        self._workspaces.clear()
        self.disabled = True
