"""CPU unit tests for FlashInfer PCIe-IPC AllGather & ReduceScatter integration."""

from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.arg_groups.boundary_reduction import model_boundary_reduction
from sglang.srt.distributed.device_communicators import pcie_ipc_ar
from sglang.srt.environ import envs

HIDDEN = 5120


def _make_ag_rs_comm(
    *,
    world_size=8,
    ag_enabled=True,
    rs_enabled=True,
    max_rows=192,
    supports=True,
):
    comm = pcie_ipc_ar.PcieIpcCommunicator.__new__(pcie_ipc_ar.PcieIpcCommunicator)
    comm.disabled = False
    comm._group = MagicMock()
    comm._device = torch.device("cpu")
    comm._world_size = world_size
    comm._cpu_group = MagicMock()
    comm._max_rows = max_rows
    comm.max_numel = 0
    comm.ag_max_numel = 0
    comm.rs_max_numel = 0
    comm._workspace = None
    comm._ag_workspace = None
    comm._rs_workspace = None
    comm._bound_stream = None
    comm._ag_bound_stream = None
    comm._rs_bound_stream = None
    comm._workspace_cls = None
    comm._build_failed = False
    comm._ag_build_failed = False
    comm._rs_build_failed = False
    comm._ar_enabled = False
    comm._ag_enabled = ag_enabled
    comm._rs_enabled = rs_enabled

    def make_ws_cls():
        ws = MagicMock()
        ws.supports.return_value = supports
        ws.ordered_4plus4 = True
        ws.tune.return_value = {(HIDDEN, 1): MagicMock()}
        return MagicMock(return_value=ws)

    comm._ag_workspace_cls = make_ws_cls()
    comm._rs_workspace_cls = make_ws_cls()
    comm._tune_collective = lambda ws, label, hidden, max_numel: None
    return comm


class TestPcieIpcAllGatherAndReduceScatter(unittest.TestCase):
    def test_eligible_group_for_ag_and_rs_flags(self):
        with (
            envs.SGLANG_ENABLE_PCIE_IPC_ALLREDUCE.override(False),
            envs.SGLANG_ENABLE_PCIE_IPC_ALLGATHER.override(True),
            envs.SGLANG_ENABLE_PCIE_IPC_REDUCE_SCATTER.override(False),
        ):
            self.assertTrue(
                pcie_ipc_ar.eligible_group(
                    group_name="tp", world_size=8, deterministic=False
                )
            )
            # All-gather moves opaque 16B packs -> bitwise exact in deterministic mode.
            self.assertTrue(
                pcie_ipc_ar.eligible_group(
                    group_name="tp", world_size=8, deterministic=True
                )
            )
            self.assertFalse(
                pcie_ipc_ar.eligible_group(
                    group_name="attention_tp", world_size=8, deterministic=False
                )
            )

        with (
            envs.SGLANG_ENABLE_PCIE_IPC_ALLREDUCE.override(False),
            envs.SGLANG_ENABLE_PCIE_IPC_ALLGATHER.override(False),
            envs.SGLANG_ENABLE_PCIE_IPC_REDUCE_SCATTER.override(True),
        ):
            self.assertTrue(
                pcie_ipc_ar.eligible_group(
                    group_name="tp", world_size=8, deterministic=False
                )
            )
            pcie_ipc_ar._warn_deterministic_wins.cache_clear()
            with self.assertLogs(pcie_ipc_ar.logger, level="WARNING"):
                self.assertFalse(
                    pcie_ipc_ar.eligible_group(
                        group_name="tp", world_size=8, deterministic=True
                    )
                )

    def test_boundary_reduction_enables_rs_when_pcie_ipc_rs_set(self):
        cfg = SimpleNamespace(model_type="deepseek_v41")
        with (
            envs.SGLANG_DP_USE_REDUCE_SCATTER.override(False),
            envs.SGLANG_ENABLE_PCIE_IPC_REDUCE_SCATTER.override(False),
        ):
            self.assertEqual(model_boundary_reduction(cfg), "rsv")

        # When SGLANG_DP_USE_REDUCE_SCATTER is unset, PCIe-IPC RS opts into rs+rsv.
        with (
            patch.object(envs.SGLANG_DP_USE_REDUCE_SCATTER, "is_set", return_value=False),
            envs.SGLANG_ENABLE_PCIE_IPC_REDUCE_SCATTER.override(True),
        ):
            self.assertEqual(model_boundary_reduction(cfg), "rs+rsv")

        # Explicit SGLANG_DP_USE_REDUCE_SCATTER=0 still overrides.
        with (
            patch.object(envs.SGLANG_DP_USE_REDUCE_SCATTER, "is_set", return_value=True),
            envs.SGLANG_DP_USE_REDUCE_SCATTER.override(False),
            envs.SGLANG_ENABLE_PCIE_IPC_REDUCE_SCATTER.override(True),
        ):
            self.assertEqual(model_boundary_reduction(cfg), "rsv")

    def test_ag_rs_rebind_stream_on_stream_change(self):
        comm = _make_ag_rs_comm(world_size=8, max_rows=96)
        comm.prepare(hidden=HIDDEN, max_rows=96)
        inp_ag = torch.empty((96, HIDDEN), dtype=torch.bfloat16)
        out_ag = torch.empty((8 * 96, HIDDEN), dtype=torch.bfloat16)
        s1, s2 = MagicMock(), MagicMock()
        with (
            patch.object(torch.cuda, "current_stream", side_effect=[s1, s1, s2]),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            comm.pcie_ipc_all_gather(out_ag, inp_ag)
            comm.pcie_ipc_all_gather(out_ag, inp_ag)
            comm.pcie_ipc_all_gather(out_ag, inp_ag)
        self.assertEqual(comm._ag_workspace.rebind_stream.call_count, 2)
        self.assertEqual(comm._ag_workspace.all_gather.call_count, 3)
        s2.wait_stream.assert_called_once_with(s1)

        inp_rs = torch.empty((8 * 96, HIDDEN), dtype=torch.bfloat16)
        out_rs = torch.empty((96, HIDDEN), dtype=torch.bfloat16)
        s3, s4 = MagicMock(), MagicMock()
        with (
            patch.object(torch.cuda, "current_stream", side_effect=[s3, s3, s4]),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            comm.pcie_ipc_reduce_scatter(out_rs, inp_rs)
            comm.pcie_ipc_reduce_scatter(out_rs, inp_rs)
            comm.pcie_ipc_reduce_scatter(out_rs, inp_rs)
        self.assertEqual(comm._rs_workspace.rebind_stream.call_count, 2)
        self.assertEqual(comm._rs_workspace.reduce_scatter.call_count, 3)
        s4.wait_stream.assert_called_once_with(s3)

    def test_lazy_workspace_build_skips_during_cuda_graph_capture(self):
        comm = _make_ag_rs_comm(world_size=8, max_rows=96)
        inp_ag = torch.empty((96, HIDDEN), dtype=torch.bfloat16)
        out_ag = torch.empty((8 * 96, HIDDEN), dtype=torch.bfloat16)
        inp_rs = torch.empty((8 * 96, HIDDEN), dtype=torch.bfloat16)
        out_rs = torch.empty((96, HIDDEN), dtype=torch.bfloat16)
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
            self.assertFalse(comm.should_pcie_ipc_ag(out_ag, inp_ag))
            self.assertFalse(comm.should_pcie_ipc_rs(out_rs, inp_rs))
        # Must NOT permanently poison _ag_build_failed / _rs_build_failed!
        self.assertFalse(comm._ag_build_failed)
        self.assertFalse(comm._rs_build_failed)
        comm._ag_workspace_cls.assert_not_called()
        comm._rs_workspace_cls.assert_not_called()

    def test_should_pcie_ipc_ag_checks_shape_bounds_and_overlap(self):
        comm = _make_ag_rs_comm(world_size=8, max_rows=96)
        inp = torch.empty((96, HIDDEN), dtype=torch.bfloat16)
        out = torch.empty((8 * 96, HIDDEN), dtype=torch.bfloat16)
        self.assertTrue(comm.should_pcie_ipc_ag(out, inp))
        self.assertEqual(comm.ag_max_numel, 96 * HIDDEN)

        # Packed routed-MXFP8 bf16 view (2664 bf16 cols = 5328B, 16B aligned) also admitted.
        packed_inp = torch.empty((96, 2664), dtype=torch.bfloat16)
        packed_out = torch.empty((8 * 96, 2664), dtype=torch.bfloat16)
        self.assertTrue(comm.should_pcie_ipc_ag(packed_out, packed_inp))

        big_inp = torch.empty((256, HIDDEN), dtype=torch.bfloat16)
        big_out = torch.empty((8 * 256, HIDDEN), dtype=torch.bfloat16)
        self.assertFalse(comm.should_pcie_ipc_ag(big_out, big_inp))

        overlap_inp = out[:96]
        self.assertFalse(comm.should_pcie_ipc_ag(out, overlap_inp))

        self.assertFalse(
            comm.should_pcie_ipc_ag(out.to(torch.float32), inp.to(torch.float32))
        )
        self.assertFalse(
            comm.should_pcie_ipc_ag(
                torch.empty((4 * 96, HIDDEN), dtype=torch.bfloat16), inp
            )
        )

    def test_should_pcie_ipc_rs_checks_shape_bounds_and_overlap(self):
        comm = _make_ag_rs_comm(world_size=8, max_rows=96)
        inp = torch.empty((8 * 96, HIDDEN), dtype=torch.bfloat16)
        out = torch.empty((96, HIDDEN), dtype=torch.bfloat16)
        self.assertTrue(comm.should_pcie_ipc_rs(out, inp))
        self.assertEqual(comm.rs_max_numel, 96 * HIDDEN)

        overlap_out = inp[:96]
        self.assertFalse(comm.should_pcie_ipc_rs(overlap_out, inp))

        big_inp = torch.empty((8 * 256, HIDDEN), dtype=torch.bfloat16)
        big_out = torch.empty((256, HIDDEN), dtype=torch.bfloat16)
        self.assertFalse(comm.should_pcie_ipc_rs(big_out, big_inp))

    def test_prepare_and_destroy_manage_only_enabled_workspaces(self):
        comm = _make_ag_rs_comm(
            world_size=8, ag_enabled=True, rs_enabled=True, max_rows=192
        )
        comm.prepare(hidden=HIDDEN, max_rows=192)
        self.assertIsNone(comm._workspace)
        self.assertIsNotNone(comm._ag_workspace)
        self.assertIsNotNone(comm._rs_workspace)
        ag_ws, rs_ws = comm._ag_workspace, comm._rs_workspace
        comm.destroy()
        ag_ws.destroy.assert_called_once()
        rs_ws.destroy.assert_called_once()
        self.assertTrue(comm.disabled)

    def test_ag_rs_tune_batches_include_dspark_multiples_of_6(self):
        self.assertEqual(
            pcie_ipc_ar._ag_rs_tune_batches(192),
            (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192),
        )


if __name__ == "__main__":
    unittest.main()
