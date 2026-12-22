"""CPU unit tests for 2-stage hierarchical NUMA DP8 collectives."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.arg_groups.boundary_reduction import model_boundary_reduction
from sglang.srt.distributed.device_communicators import (
    hierarchical_numa_comm as hnc,
)
from sglang.srt.environ import envs


class _FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def _fake_cuda(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_FakeCudaTensor)


def test_env_defaults_and_eligibility():
    assert envs.SGLANG_ENABLE_HIERARCHICAL_NUMA_DP_COMM.default is False
    assert envs.SGLANG_HIERARCHICAL_NUMA_AG.default is True
    assert envs.SGLANG_HIERARCHICAL_NUMA_RS.default is True
    assert envs.SGLANG_HIERARCHICAL_NUMA_MAX_TOKENS.default == 512

    # Default OFF -> never eligible.
    assert not hnc.eligible_hierarchical_group(group_name="tp", world_size=8)

    with envs.SGLANG_ENABLE_HIERARCHICAL_NUMA_DP_COMM.override(True):
        assert hnc.eligible_hierarchical_group(group_name="tp", world_size=8)
        assert hnc.eligible_hierarchical_group(group_name="tp", world_size=4)
        assert hnc.eligible_hierarchical_group(group_name="tp", world_size=16)
        assert not hnc.eligible_hierarchical_group(
            group_name="tp", world_size=8, deterministic=True
        )
        assert not hnc.eligible_hierarchical_group(group_name="tp", world_size=2)
        assert not hnc.eligible_hierarchical_group(group_name="tp", world_size=6)
        assert not hnc.eligible_hierarchical_group(group_name="tp", world_size=10)
        assert not hnc.eligible_hierarchical_group(group_name="tp", world_size=12)
        assert not hnc.eligible_hierarchical_group(
            group_name="hier_intra_numa", world_size=8
        )
        assert not hnc.eligible_hierarchical_group(
            group_name="hier_cross_pair", world_size=8
        )


def test_discover_two_island_topology():
    def _run_discover(world, infos, rank=0):
        def fake_gather(out_list, obj, group=None):
            for i in range(world):
                out_list[i] = infos[i]

        with patch("torch.distributed.all_gather_object", side_effect=fake_gather):
            return hnc._discover_two_island_topology(
                "cpu", world, rank, infos[rank][0], infos[rank][1]
            )

    # Valid dual-socket 8-GPU: [0,0,0,0, 1,1,1,1]
    dual8 = [("h0", 0)] * 4 + [("h0", 1)] * 4
    res = _run_discover(8, dual8, rank=5)
    assert res == (
        [[0, 1, 2, 3], [4, 5, 6, 7]],
        [[0, 4], [1, 5], [2, 6], [3, 7]],
        1,
        1,
    )

    # Single NUMA -> rejected.
    assert _run_discover(8, [("h0", 0)] * 8) is None
    # Non-contiguous interleaved -> rejected.
    assert _run_discover(8, [("h0", i % 2) for i in range(8)]) is None
    # Multi-host -> rejected.
    assert _run_discover(8, [("h0", 0)] * 4 + [("h1", 1)] * 4) is None
    # World size 2 or 6/10/12 (island_size not in {2, 4, 8}) -> rejected.
    assert _run_discover(2, [("h0", 0), ("h0", 1)]) is None
    assert _run_discover(6, [("h0", 0)] * 3 + [("h0", 1)] * 3) is None
    assert _run_discover(10, [("h0", 0)] * 5 + [("h0", 1)] * 5) is None
    assert _run_discover(12, [("h0", 0)] * 6 + [("h0", 1)] * 6) is None


@pytest.mark.parametrize(
    "rows,hidden",
    [(16, 5120), (64, 2664), (96, 5120), (128, 2640)],
)
def test_eight_rank_hierarchical_ag_and_rs_exact_equivalence(rows, hidden):
    """Simulate all 8 ranks end-to-end through HierarchicalNumaCommunicator."""
    world = 8
    k = 4
    torch.manual_seed(42 + rows + hidden)
    local_inputs = [
        torch.randn((rows, hidden), dtype=torch.bfloat16) for _ in range(world)
    ]
    ref_ag = torch.cat(local_inputs, dim=0)

    # Stage 1+2 AllGather simulation across all 8 ranks using the actual method.
    pair_storage = {}
    for pair_idx in range(k):
        pair_storage[pair_idx] = torch.cat(
            [local_inputs[pair_idx], local_inputs[pair_idx + k]], dim=0
        )

    island_inputs = {0: [pair_storage[i] for i in range(k)], 1: [pair_storage[i] for i in range(k)]}

    class _SimStream:
        def wait_stream(self, prev):
            pass

    sim_stream = _SimStream()
    for r in range(world):
        comm = object.__new__(hnc.HierarchicalNumaCommunicator)
        comm.disabled = False
        comm.world_size = world
        comm.rank_in_group = r
        comm.island_size = k
        comm.island_idx = r // k
        comm.local_idx = r % k
        comm._ag_enabled = True
        comm._rs_enabled = True
        comm._ag_bound_stream = sim_stream
        comm._rs_bound_stream = sim_stream

        def make_pair_ag(rank_idx):
            def _ag(out_t, in_t):
                pidx = rank_idx % k
                assert torch.equal(in_t, local_inputs[rank_idx])
                out_t.copy_(pair_storage[pidx])

            return _ag

        def make_intra_ag(island):
            def _ag(in_t, *, out):
                out.copy_(torch.cat(island_inputs[island], dim=0))
                return out

            return _ag

        comm.cross_pair_group = SimpleNamespace(all_gather_into_tensor=make_pair_ag(r))
        comm._ag_ws = SimpleNamespace(all_gather=make_intra_ag(r // k), rebind_stream=lambda: None)

        out = torch.empty((world * rows, hidden), dtype=torch.bfloat16)
        with patch("torch.cuda.current_stream", return_value=sim_stream):
            comm.hierarchical_all_gather(out, local_inputs[r])
        assert torch.equal(out, ref_ag), f"rank {r}: AG mismatch at {(rows, hidden)}"

    # Stage 1+2 ReduceScatter simulation across all 8 ranks.
    rs_inputs = [
        torch.randn((world * rows, hidden), dtype=torch.bfloat16) * 0.05
        for _ in range(world)
    ]
    ref_rs_full = sum(t.float() for t in rs_inputs)

    # Precompute reordered inputs [k, 2, rows, hidden] per rank for intra-island sum.
    reordered_by_rank = [
        t.view(2, k, rows, hidden).transpose(0, 1).contiguous().view(world * rows, hidden)
        for t in rs_inputs
    ]
    island_sums = {
        0: [
            sum(reordered_by_rank[g].view(k, 2 * rows, hidden)[loc].float() for g in range(0, k)).to(torch.bfloat16)
            for loc in range(k)
        ],
        1: [
            sum(reordered_by_rank[g].view(k, 2 * rows, hidden)[loc].float() for g in range(k, world)).to(torch.bfloat16)
            for loc in range(k)
        ],
    }

    for r in range(world):
        comm = object.__new__(hnc.HierarchicalNumaCommunicator)
        comm.disabled = False
        comm.world_size = world
        comm.rank_in_group = r
        comm.island_size = k
        comm.island_idx = r // k
        comm.local_idx = r % k
        comm._ag_enabled = True
        comm._rs_enabled = True
        comm._ag_bound_stream = sim_stream
        comm._rs_bound_stream = sim_stream

        def make_intra_rs(island, loc):
            def _rs(in_t, *, out):
                out.copy_(island_sums[island][loc])
                return out

            return _rs

        def make_pair_rs(island, loc):
            def _rs(out_t, in_t):
                # Pair holds [rank loc (island 0), rank loc+k (island 1)].
                summed = (island_sums[0][loc].float() + island_sums[1][loc].float()).to(torch.bfloat16)
                slice_start = island * rows
                out_t.copy_(summed[slice_start : slice_start + rows])

            return _rs

        comm._rs_ws = SimpleNamespace(
            reduce_scatter=make_intra_rs(r // k, r % k), rebind_stream=lambda: None
        )
        comm.cross_pair_group = SimpleNamespace(
            reduce_scatter_tensor=make_pair_rs(r // k, r % k)
        )

        out = torch.empty((rows, hidden), dtype=torch.bfloat16)
        with patch("torch.cuda.current_stream", return_value=sim_stream):
            ret = comm.hierarchical_reduce_scatter(out, rs_inputs[r])
        assert ret is out
        expected = ref_rs_full[r * rows : (r + 1) * rows]
        max_err = (out.float() - expected).abs().max().item()
        assert max_err < 0.02, f"rank {r}: RS max_err={max_err}"


def test_admission_guards_and_overlap_checks():
    comm = object.__new__(hnc.HierarchicalNumaCommunicator)
    comm.disabled = False
    comm.world_size = 8
    comm.island_size = 4
    comm._ag_enabled = True
    comm._rs_enabled = True
    comm._ag_ws = object()
    comm._rs_ws = object()
    comm._ag_max_intra_numel = 2 * 128 * 5120
    comm._rs_max_intra_numel = 2 * 128 * 5120

    inp = _fake_cuda(torch.empty((64, 2664), dtype=torch.bfloat16))
    out = _fake_cuda(torch.empty((512, 2664), dtype=torch.bfloat16))
    assert comm.should_hierarchical_ag(out, inp)

    # Exceeds max_intra_numel -> False.
    big_in = _fake_cuda(torch.empty((256, 5120), dtype=torch.bfloat16))
    big_out = _fake_cuda(torch.empty((2048, 5120), dtype=torch.bfloat16))
    assert not comm.should_hierarchical_ag(big_out, big_in)

    # Overlapping buffers -> False.
    assert not comm.should_hierarchical_ag(out, _fake_cuda(out[:64]))

    # Non-bfloat16 -> False.
    fp32_in = _fake_cuda(torch.empty((64, 5120), dtype=torch.float32))
    fp32_out = _fake_cuda(torch.empty((512, 5120), dtype=torch.float32))
    assert not comm.should_hierarchical_ag(fp32_out, fp32_in)

    # RS checks.
    rs_in = _fake_cuda(torch.empty((512, 5120), dtype=torch.bfloat16))
    rs_out = _fake_cuda(torch.empty((64, 5120), dtype=torch.bfloat16))
    assert comm.should_hierarchical_rs(rs_out, rs_in)
    assert not comm.should_hierarchical_rs(_fake_cuda(rs_in[:64]), rs_in)

    # Toggle off RS -> False.
    comm._rs_enabled = False
    assert not comm.should_hierarchical_rs(rs_out, rs_in)


def test_stream_rebind_and_destroy_idempotency():
    events = []

    class _FakeStream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, prev):
            events.append(("wait_stream", self.name, prev.name))

    s1 = _FakeStream("s1")
    s2 = _FakeStream("s2")

    comm = object.__new__(hnc.HierarchicalNumaCommunicator)
    comm.disabled = False
    comm.world_size = 8
    comm.island_size = 4
    comm._ag_enabled = True
    comm._rs_enabled = True
    comm._ag_bound_stream = s1
    comm._rs_bound_stream = s1
    comm._ag_ws = SimpleNamespace(
        rebind_stream=lambda: events.append(("rebind_ag",)),
        all_gather=lambda inp, *, out: out.zero_(),
        destroy=lambda: events.append(("destroy_ag",)),
    )
    comm._rs_ws = SimpleNamespace(
        rebind_stream=lambda: events.append(("rebind_rs",)),
        reduce_scatter=lambda inp, *, out: out.zero_(),
        destroy=lambda: events.append(("destroy_rs",)),
    )
    comm.intra_group = SimpleNamespace(destroy=lambda: events.append(("destroy_intra",)))
    comm.cross_pair_group = SimpleNamespace(
        all_gather_into_tensor=lambda out, inp: out.zero_(),
        reduce_scatter_tensor=lambda out, inp: out.zero_(),
        destroy=lambda: events.append(("destroy_pair",)),
    )

    inp = torch.zeros((8, 16), dtype=torch.bfloat16)
    out = torch.zeros((64, 16), dtype=torch.bfloat16)
    with (
        patch("torch.cuda.current_stream", return_value=s2),
        patch.object(hnc, "_is_cuda_stream_capturing", return_value=False),
    ):
        comm.hierarchical_all_gather(out, inp)
    assert ("wait_stream", "s2", "s1") in events
    assert ("rebind_ag",) in events

    # During CUDA graph capture, do not call rebind_stream or retain temp capture stream.
    capture_stream = _FakeStream("capture")
    events.clear()
    with (
        patch("torch.cuda.current_stream", return_value=capture_stream),
        patch.object(hnc, "_is_cuda_stream_capturing", return_value=True),
    ):
        comm.hierarchical_all_gather(out, inp)
        comm.hierarchical_reduce_scatter(inp, out)
    assert comm._ag_bound_stream is s2
    assert comm._rs_bound_stream is s1
    assert not any(ev[0] in ("rebind_ag", "rebind_rs", "wait_stream") for ev in events)

    comm.destroy()
    assert comm.disabled is True
    assert events.index(("destroy_ag",)) < events.index(("destroy_intra",))
    assert events.index(("destroy_rs",)) < events.index(("destroy_intra",))
    # Idempotent second destroy.
    before = len(events)
    comm.destroy()
    assert len(events) == before


def test_boundary_reduction_enables_rs_for_hierarchical_comm():
    cfg = SimpleNamespace(model_type="deepseek_v41")
    with (
        patch.object(envs.SGLANG_DP_USE_REDUCE_SCATTER, "is_set", return_value=False),
        patch.object(envs.SGLANG_DP_USE_REDUCE_SCATTER, "get", return_value=False),
        envs.SGLANG_ENABLE_PCIE_IPC_REDUCE_SCATTER.override(False),
        envs.SGLANG_ENABLE_HIERARCHICAL_NUMA_DP_COMM.override(False),
    ):
        assert model_boundary_reduction(cfg) == "rsv"

    with (
        patch.object(envs.SGLANG_DP_USE_REDUCE_SCATTER, "is_set", return_value=False),
        patch.object(envs.SGLANG_DP_USE_REDUCE_SCATTER, "get", return_value=False),
        envs.SGLANG_ENABLE_PCIE_IPC_REDUCE_SCATTER.override(False),
        envs.SGLANG_ENABLE_HIERARCHICAL_NUMA_DP_COMM.override(True),
        envs.SGLANG_HIERARCHICAL_NUMA_RS.override(True),
    ):
        assert model_boundary_reduction(cfg) == "rs+rsv"


def test_select_dp_return_prefers_equal_chunk_rs_under_rs_rsv(monkeypatch):
    """Under rs+rsv, MAX_LEN decode must select dp_reduce_scatter (reachable for
    hierarchical/PCIe-IPC RS) while SUM_LEN prefill keeps dp_reduce_scatterv."""
    from types import SimpleNamespace
    from sglang.srt.layers.layer_boundary import exit as lb_exit
    from sglang.srt.layers.layer_boundary.ops import (
        dp_reduce_scatter,
        dp_reduce_scatterv,
    )

    monkeypatch.setattr(lb_exit, "can_use_dp_reduce_scatter", lambda: True)

    max_len_batch = SimpleNamespace(
        dp_padding_mode=SimpleNamespace(is_max_len=lambda: True)
    )
    sum_len_batch = SimpleNamespace(
        dp_padding_mode=SimpleNamespace(is_max_len=lambda: False)
    )

    monkeypatch.setattr(lb_exit, "dp_gather_is_variable", lambda fb: not fb.dp_padding_mode.is_max_len())

    # rs+rsv with MAX_LEN -> dp_reduce_scatter
    fn = lb_exit.select_dp_return(
        max_len_batch,
        may_reduce_scatter=True,
        may_reduce_scatterv=True,
        reduce_scatterv=True,
    )
    assert fn is dp_reduce_scatter

    # rs+rsv with SUM_LEN -> dp_reduce_scatterv
    fn = lb_exit.select_dp_return(
        sum_len_batch,
        may_reduce_scatter=True,
        may_reduce_scatterv=True,
        reduce_scatterv=True,
    )
    assert fn is dp_reduce_scatterv

    # Default rsv-only (may_reduce_scatter=False) -> dp_reduce_scatterv unchanged
    fn = lb_exit.select_dp_return(
        max_len_batch,
        may_reduce_scatter=False,
        may_reduce_scatterv=True,
        reduce_scatterv=True,
    )
    assert fn is dp_reduce_scatterv


def test_reduce_scatterv_delegates_uniform_sizes_to_reduce_scatter_tensor(monkeypatch):
    """GroupCoordinator.reduce_scatterv delegates explicit uniform sizes ONLY when
    hierarchical_numa_comm.should_hierarchical_rs(output, input_) is True, keeping
    large uniform prefill chunks (e.g. [8192]*8) on reduce_scatterv."""
    from sglang.srt.distributed import parallel_state

    class _FakeHierComm:
        def __init__(self, max_rows: int = 512):
            self.max_rows = max_rows

        def should_hierarchical_rs(self, output, input_):
            return output.shape[0] <= self.max_rows

    class _FakeGroup:
        world_size = 8
        rank_in_group = 1
        pynccl_comm = None
        unique_name = "fake_tp"

        def __init__(self, hier_comm=None):
            self.hierarchical_numa_comm = hier_comm
            self.rs_tensor_calls = []
            self.rs_v_calls = []

        def reduce_scatter_tensor(self, output, input_):
            self.rs_tensor_calls.append((tuple(output.shape), tuple(input_.shape)))
            chunk = input_.shape[0] // self.world_size
            output.copy_(input_[self.rank_in_group * chunk : (self.rank_in_group + 1) * chunk])

        def _reduce_scatterv(self, output, input_, sizes):
            self.rs_v_calls.append((tuple(output.shape), tuple(input_.shape), sizes))

    monkeypatch.setattr(parallel_state, "_is_cpu", True)
    monkeypatch.setattr(
        parallel_state.envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE, "get", lambda: False
    )

    grp = _FakeGroup(hier_comm=_FakeHierComm(max_rows=512))
    inp_64 = torch.arange(8 * 64 * 4, dtype=torch.bfloat16).view(8 * 64, 4)

    # Uniform sizes=[64]*8 within HIER_NUMA band -> delegates to reduce_scatter_tensor
    out = parallel_state.GroupCoordinator.reduce_scatterv(
        grp, inp_64, output=None, sizes=[64] * 8
    )
    assert out.shape == (64, 4)
    assert len(grp.rs_tensor_calls) == 1
    assert len(grp.rs_v_calls) == 0
    assert torch.equal(out, inp_64[64:128])

    # Large uniform prefill sizes=[8192]*8 (> HIER_NUMA max_rows) -> MUST stay on reduce_scatterv
    inp_8k = torch.empty((8 * 8192, 4), dtype=torch.bfloat16)
    out_8k = parallel_state.GroupCoordinator.reduce_scatterv(
        grp, inp_8k, output=None, sizes=[8192] * 8
    )
    assert out_8k.shape == (8192, 4)
    assert len(grp.rs_tensor_calls) == 1
    assert len(grp.rs_v_calls) == 1

    # Without hierarchical_numa_comm -> uniform explicit sizes stay on reduce_scatterv
    grp_no_hier = _FakeGroup(hier_comm=None)
    out_no_hier = parallel_state.GroupCoordinator.reduce_scatterv(
        grp_no_hier, inp_64, output=None, sizes=[64] * 8
    )
    assert out_no_hier.shape == (64, 4)
    assert len(grp_no_hier.rs_tensor_calls) == 0
    assert len(grp_no_hier.rs_v_calls) == 1

    # sizes=None -> still delegates directly to reduce_scatter_tensor
    out2 = torch.empty((64, 4), dtype=torch.bfloat16)
    parallel_state.GroupCoordinator.reduce_scatterv(grp, inp_64, output=out2, sizes=None)
    assert len(grp.rs_tensor_calls) == 2
    assert torch.equal(out2, inp_64[64:128])

    # Variable sizes -> stays on variable _reduce_scatterv path
    out_var = parallel_state.GroupCoordinator.reduce_scatterv(
        grp, inp_64, output=None, sizes=[32, 96, 64, 64, 64, 64, 64, 64]
    )
    assert out_var.shape == (96, 4)
    assert len(grp.rs_tensor_calls) == 2
    assert len(grp.rs_v_calls) == 2

    # Zero-sized uniform chunks -> must NOT delegate to reduce_scatter_tensor
    empty_inp = torch.empty((0, 4), dtype=torch.bfloat16)
    out_zero = parallel_state.GroupCoordinator.reduce_scatterv(
        grp, empty_inp, output=None, sizes=[0] * 8
    )
    assert out_zero.shape == (0, 4)
    assert len(grp.rs_tensor_calls) == 2
    assert len(grp.rs_v_calls) == 3


def test_hierarchical_min_tokens_gate(monkeypatch):
    """Batches below SGLANG_HIERARCHICAL_NUMA_MIN_TOKENS stay on plain NCCL."""
    from sglang.srt.distributed.device_communicators.hierarchical_numa_comm import (
        HierarchicalNumaCommunicator,
    )
    from sglang.srt.environ import envs

    assert envs.SGLANG_HIERARCHICAL_NUMA_MIN_TOKENS.default == 1
    assert envs.SGLANG_HIERARCHICAL_NUMA_AG_FORCE_FLAT_PUSH.default is True

    comm = object.__new__(HierarchicalNumaCommunicator)
    comm.disabled = False
    comm._ag_enabled = True
    comm._rs_enabled = True
    comm._ag_ws = object()
    comm._rs_ws = object()
    comm.world_size = 8
    comm.island_size = 4
    comm._ag_max_intra_numel = 1024 * 5120
    comm._rs_max_intra_numel = 1024 * 5120

    class _FakeCudaTensor:
        def __init__(self, shape, ptr):
            self.shape = shape
            self.dtype = torch.bfloat16
            self.is_cuda = True
            self._ptr = ptr

        def is_contiguous(self):
            return True

        def dim(self):
            return len(self.shape)

        def numel(self):
            return self.shape[0] * self.shape[1]

        def data_ptr(self):
            return self._ptr

        def element_size(self):
            return 2

    with envs.SGLANG_HIERARCHICAL_NUMA_MIN_TOKENS.override(16):
        # local_rows=6 (bs=1 verify) -> rejected
        assert not comm.should_hierarchical_ag(
            _FakeCudaTensor((48, 2664), 0x10000),
            _FakeCudaTensor((6, 2664), 0x1000000),
        )
        assert not comm.should_hierarchical_rs(
            _FakeCudaTensor((6, 5120), 0x10000),
            _FakeCudaTensor((48, 5120), 0x1000000),
        )
        # local_rows=30 (32k_c64 compact verify) -> accepted
        assert comm.should_hierarchical_ag(
            _FakeCudaTensor((240, 2664), 0x10000),
            _FakeCudaTensor((30, 2664), 0x1000000),
        )
        assert comm.should_hierarchical_rs(
            _FakeCudaTensor((30, 5120), 0x10000),
            _FakeCudaTensor((240, 5120), 0x1000000),
        )
        # local_rows=48 (32k c64) -> accepted
        assert comm.should_hierarchical_ag(
            _FakeCudaTensor((384, 2664), 0x10000),
            _FakeCudaTensor((48, 2664), 0x1000000),
        )
        assert comm.should_hierarchical_rs(
            _FakeCudaTensor((48, 5120), 0x10000),
            _FakeCudaTensor((384, 5120), 0x1000000),
        )

    # Default MIN_TOKENS=1 admits low-concurrency M_loc=1..15 (e.g. c1/c4/c16 + draft 2656)
    with envs.SGLANG_HIERARCHICAL_NUMA_MIN_TOKENS.override(1):
        for m_loc in (1, 6, 12, 15):
            assert comm.should_hierarchical_ag(
                _FakeCudaTensor((8 * m_loc, 2656), 0x10000),
                _FakeCudaTensor((m_loc, 2656), 0x1000000),
            )
            assert comm.should_hierarchical_rs(
                _FakeCudaTensor((m_loc, 5120), 0x10000),
                _FakeCudaTensor((8 * m_loc, 5120), 0x1000000),
            )

    comm._ag_max_local_rows = 512
    comm._shm_pair_ws = SimpleNamespace(slot_bytes=512 * 5120 * 2)
    with envs.SGLANG_SM120_HIER_SHM_PAIR.override(True):
        # Capped at tuned _ag_max_local_rows=512 even when width=2664 < 5120
        assert comm.max_ag_chunk_rows(2664) == 512
        assert comm.max_ag_chunk_rows(5120) == 512


def test_hierarchical_ag_overrides_recursive_doubling_to_flat_push(monkeypatch):
    """On 4-GPU islands, RECURSIVE_DOUBLING config is overridden to FLAT_PUSH."""
    import sys
    from dataclasses import dataclass
    from enum import IntEnum
    from types import ModuleType
    from sglang.srt.distributed.device_communicators.hierarchical_numa_comm import (
        HierarchicalNumaCommunicator,
    )
    from sglang.srt.environ import envs

    class _Variant(IntEnum):
        FLAT_PUSH = 0
        RECURSIVE_DOUBLING = 1

    @dataclass(frozen=True)
    class _Cfg:
        blocks: int
        threads: int
        variant: _Variant

    policy_mod = ModuleType("flashinfer.comm.pcie_ipc_collectives.all_gather_policy")
    policy_mod.PcieIpcAllGatherLaunchConfig = _Cfg
    policy_mod.PcieIpcAllGatherVariant = _Variant
    for name in (
        "flashinfer",
        "flashinfer.comm",
        "flashinfer.comm.pcie_ipc_collectives",
    ):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.comm.pcie_ipc_collectives.all_gather_policy",
        policy_mod,
    )

    class _FakeWs:
        def tuned_launch_config(self, buf):
            return _Cfg(blocks=32, threads=256, variant=_Variant.RECURSIVE_DOUBLING)

    comm = object.__new__(HierarchicalNumaCommunicator)
    comm.island_size = 4
    comm._ag_ws = _FakeWs()

    with envs.SGLANG_HIERARCHICAL_NUMA_AG_FORCE_FLAT_PUSH.override(True):
        cfg = comm._resolve_ag_launch_config(torch.empty((192, 2664), dtype=torch.bfloat16))
        assert cfg == _Cfg(blocks=32, threads=256, variant=_Variant.FLAT_PUSH)

    with envs.SGLANG_HIERARCHICAL_NUMA_AG_FORCE_FLAT_PUSH.override(False):
        assert comm._resolve_ag_launch_config(torch.empty((192, 2664), dtype=torch.bfloat16)) is None


def test_sm120_p2_comm_env_defaults_and_safety_invariants():
    """All Phase 2 Track 1a/1b/1c comm flags default OFF; CUDA JIT obeys SM120 PTX/C++20 rules."""
    import inspect
    from sglang.srt.distributed.device_communicators import sm120_p2_comm as p2

    assert envs.SGLANG_SM120_HIER_SHM_PAIR.default is False
    assert envs.SGLANG_SM120_HIER_SHM_WRITE_REMOTE.default is True
    assert envs.SGLANG_SM120_SPARSE_IPC_RS.default is False
    assert envs.SGLANG_SM120_SPARSE_IPC_RS_VARIANT.default == "flat"
    assert envs.SGLANG_SM120_SPARSE_PREFILL_RS.default is False

    # Pure-CPU helpers
    assert p2.align_up(1, 256) == 256
    assert p2.align_up(256, 256) == 256
    assert p2.align_up(257, 256) == 512

    # Safety invariants in CUDA JIT source and loader
    loader_src = inspect.getsource(p2.load_sm120_p2_comm_ext)
    assert "-std=c++20" in loader_src
    assert "--use_fast_math" not in loader_src
    assert "mbind" not in p2.CUDA_SRC
    assert ".u8" not in p2.CUDA_SRC
    assert "ld.acquire.sys.global.u32" in p2.CUDA_SRC
    assert "st.release.sys.global.u32" in p2.CUDA_SRC
    assert "st.release.gpu.global.u32" in p2.CUDA_SRC
    assert "ld.acquire.gpu.global.u32" in p2.CUDA_SRC


def test_shm_pair_and_skip_ag_transpose_routing():
    """PinnedShmPairWorkspace replaces 2-rank NCCL when enabled; skip_transpose writes directly."""
    calls = []

    class _SimStream:
        def wait_stream(self, prev):
            pass

    sim_stream = _SimStream()
    comm = object.__new__(hnc.HierarchicalNumaCommunicator)
    comm.disabled = False
    comm.world_size = 8
    comm.island_size = 4
    comm.island_idx = 0
    comm.local_idx = 0
    comm._ag_enabled = True
    comm._rs_enabled = True
    comm._ag_bound_stream = sim_stream
    comm._rs_bound_stream = sim_stream
    comm._shm_bound_stream = sim_stream
    comm._sparse_rs_ws = None
    comm._sparse_rs_hint = None

    def _fake_shm_ag(out_t, in_t, *, write_remote=True):
        calls.append(("shm_ag", write_remote, tuple(in_t.shape)))
        out_t[: in_t.shape[0]].copy_(in_t)
        out_t[in_t.shape[0] :].copy_(in_t + 1)

    def _fake_intra_ag(in_t, *, out):
        calls.append(("intra_ag", out.data_ptr()))
        out.copy_(in_t.repeat(4, 1))
        return out

    comm._shm_pair_ws = SimpleNamespace(
        slot_bytes=64 * 16 * 2,
        all_gather=_fake_shm_ag,
        reduce_scatter=lambda out_t, in_t, *, write_remote=True: calls.append(("shm_rs", write_remote)),
    )
    comm.cross_pair_group = SimpleNamespace(
        all_gather_into_tensor=lambda out_t, in_t: calls.append(("nccl_ag",)),
        reduce_scatter_tensor=lambda out_t, in_t: calls.append(("nccl_rs",)),
    )
    comm._ag_ws = SimpleNamespace(all_gather=_fake_intra_ag, rebind_stream=lambda: None)

    inp = torch.arange(16 * 16, dtype=torch.bfloat16).view(16, 16)
    out = torch.empty((128, 16), dtype=torch.bfloat16)

    with (
        envs.SGLANG_SM120_HIER_SHM_PAIR.override(True),
        envs.SGLANG_SM120_HIER_SHM_WRITE_REMOTE.override(False),
        patch("torch.cuda.current_stream", return_value=sim_stream),
        patch.object(hnc, "_is_cuda_stream_capturing", return_value=False),
    ):
        comm.hierarchical_all_gather(out, inp, skip_transpose=True)

    assert calls[0] == ("shm_ag", False, (16, 16))
    # skip_transpose=True writes directly into caller's `out` buffer!
    assert calls[1] == ("intra_ag", out.data_ptr())

    # Exceeding SHM slot_bytes falls back cleanly to 2-rank NCCL without crashing
    calls.clear()
    big_in = torch.zeros((128, 16), dtype=torch.bfloat16)
    big_out = torch.empty((1024, 16), dtype=torch.bfloat16)
    with (
        envs.SGLANG_SM120_HIER_SHM_PAIR.override(True),
        patch("torch.cuda.current_stream", return_value=sim_stream),
        patch.object(hnc, "_is_cuda_stream_capturing", return_value=False),
    ):
        comm.hierarchical_all_gather(big_out, big_in, skip_transpose=False)
    assert calls[0] == ("nccl_ag",)


def test_sparse_rs_hint_lifecycle_and_chunked_prefill():
    """Verify one-shot hint consumption, exception-safe cleanup, dense fallback on invalid
    hints, and exact chunked sparse prefill RS over M_loc=1280 with chunk_cap=512."""
    events = []

    class _SimStream:
        def wait_stream(self, prev):
            pass

    sim_stream = _SimStream()
    comm = object.__new__(hnc.HierarchicalNumaCommunicator)
    comm.disabled = False
    comm.world_size = 8
    comm.island_size = 4
    comm.island_idx = 0
    comm.local_idx = 0
    comm._ag_enabled = True
    comm._rs_enabled = True
    comm._ag_ws = object()
    comm._rs_max_intra_numel = 2 * 512 * 16
    comm._ag_bound_stream = sim_stream
    comm._rs_bound_stream = sim_stream
    comm._p2_rs_bound_stream = sim_stream
    comm._shm_bound_stream = sim_stream
    comm._shm_pair_ws = None
    comm._sparse_rs_hint = None

    def _fake_sparse_rs(
        out_pp, inp_c, topk_ids, *, ep_start, ep_end, variant, input_rank_stride_rows, row_offset
    ):
        events.append(("sparse_rs", variant, out_pp.shape[0] // 2, input_rank_stride_rows, row_offset, ep_start, ep_end))
        # Write exact canonical slice for island 0 + island 1 rank 0
        c_rows = out_pp.shape[0] // 2
        view = inp_c.view(2, 4, input_rank_stride_rows, 16)
        out_pp[:c_rows].copy_(view[0, 0, row_offset : row_offset + c_rows])
        out_pp[c_rows:].copy_(view[1, 0, row_offset : row_offset + c_rows])

    comm._sparse_rs_ws = SimpleNamespace(
        max_chunk_rows=512,
        hidden_bf16=16,
        reduce_scatter=_fake_sparse_rs,
    )
    comm._rs_ws = SimpleNamespace(
        rebind_stream=lambda: None,
        reduce_scatter=lambda inp_r, *, out: (events.append(("dense_rs",)) or out.zero_()),
    )
    comm.cross_pair_group = SimpleNamespace(
        reduce_scatter_tensor=lambda out_s, in_pp: (
            events.append(("pair_rs", out_s.shape[0]))
            or out_s.copy_(in_pp[: out_s.shape[0]] + in_pp[out_s.shape[0] :])
        ),
    )

    # 1) Exception inside sparse_rs_hint MUST restore hint to None
    ids_small = _fake_cuda(torch.zeros((8 * 32, 6), dtype=torch.int32))
    try:
        with comm.sparse_rs_hint(ids_small, 0, 48):
            assert comm._sparse_rs_hint is not None
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert comm._sparse_rs_hint is None

    # 2) One-shot consume + dense fallback when hint is missing or wrong dtype
    inp32 = _fake_cuda(torch.ones((8 * 32, 16), dtype=torch.bfloat16))
    out32 = _fake_cuda(torch.empty((32, 16), dtype=torch.bfloat16))
    with (
        envs.SGLANG_SM120_SPARSE_IPC_RS.override(True),
        envs.SGLANG_SM120_SPARSE_IPC_RS_VARIANT.override("pix"),
        patch("torch.cuda.current_stream", return_value=sim_stream),
        patch.object(hnc, "_is_cuda_stream_capturing", return_value=False),
    ):
        with comm.sparse_rs_hint(ids_small, 48, 96):
            comm.hierarchical_reduce_scatter(out32, inp32)
            # Hint consumed one-shot; second RS in same scope falls back to dense!
            assert comm._sparse_rs_hint is None
            comm.hierarchical_reduce_scatter(out32, inp32)

    assert events[0] == ("sparse_rs", 1, 32, 32, 0, 48, 96)
    assert events[1] == ("pair_rs", 32)
    assert events[2] == ("dense_rs",)

    # 3) Chunked prefill M_loc=1280 (> 512 cap): gated on SPARSE_PREFILL_RS + active hint!
    events.clear()
    rows_big = 1280
    inp_big = _fake_cuda(torch.randn((8 * rows_big, 16), dtype=torch.bfloat16))
    out_big = _fake_cuda(torch.empty((rows_big, 16), dtype=torch.bfloat16))
    ids_big = _fake_cuda(torch.zeros((8 * rows_big, 6), dtype=torch.int32))

    # Without SPARSE_PREFILL_RS -> rejected by should_hierarchical_rs
    with (
        envs.SGLANG_SM120_SPARSE_PREFILL_RS.override(False),
        patch.object(hnc, "_is_cuda_stream_capturing", return_value=False),
    ):
        with comm.sparse_rs_hint(ids_big, 0, 48):
            assert comm.should_hierarchical_rs(out_big, inp_big) is False

    # With SPARSE_PREFILL_RS=True but NO hint -> still rejected!
    with (
        envs.SGLANG_SM120_SPARSE_PREFILL_RS.override(True),
        patch.object(hnc, "_is_cuda_stream_capturing", return_value=False),
    ):
        assert comm.should_hierarchical_rs(out_big, inp_big) is False
        # With valid hint -> admitted and runs 3 exact chunks (512, 512, 256)!
        with (
            comm.sparse_rs_hint(ids_big, 0, 48),
            patch("torch.cuda.current_stream", return_value=sim_stream),
        ):
            # Repeated should_hierarchical_rs checks (reduce_scatterv -> reduce_scatter_tensor) do NOT consume hint
            assert comm.should_hierarchical_rs(out_big, inp_big) is True
            assert comm.should_hierarchical_rs(out_big, inp_big) is True
            comm.hierarchical_reduce_scatter(out_big, inp_big)

    sparse_chunks = [e for e in events if e[0] == "sparse_rs"]
    assert sparse_chunks == [
        ("sparse_rs", 0, 512, 1280, 0, 0, 48),
        ("sparse_rs", 0, 512, 1280, 512, 0, 48),
        ("sparse_rs", 0, 256, 1280, 1024, 0, 48),
    ]
    view_big = inp_big.view(2, 4, rows_big, 16)
    assert torch.equal(out_big, view_big[0, 0] + view_big[1, 0])

    # 4) Verify SPARSE_PREFILL_RS=1 with SPARSE_IPC_RS=0 when 2*output.numel() > _rs_max_intra_numel
    #    even if rows <= max_chunk_rows: MUST route to sparse path, NEVER dense FlashInfer RS!
    events.clear()
    comm._rs_max_intra_numel = 2 * 16 * 16  # smaller than 2 * 32 * 16
    with (
        envs.SGLANG_SM120_SPARSE_IPC_RS.override(False),
        envs.SGLANG_SM120_SPARSE_PREFILL_RS.override(True),
        patch("torch.cuda.current_stream", return_value=sim_stream),
        patch.object(hnc, "_is_cuda_stream_capturing", return_value=False),
    ):
        with comm.sparse_rs_hint(ids_small, 0, 48):
            assert comm.should_hierarchical_rs(out32, inp32) is True
            comm.hierarchical_reduce_scatter(out32, inp32)
    assert [e[0] for e in events] == ["sparse_rs", "pair_rs"]


def test_p2_comm_deadlock_free_error_propagation():
    """Verify rank-0 JIT compile errors and partial IPC workspace init errors propagate
    uniformly via all_gather_object with clean rollback (zero hang, zero leak)."""
    from sglang.srt.distributed.device_communicators import sm120_p2_comm as p2

    # 1) Rank 0 compile error must propagate to sibling rank via all_gather_object (no barrier hang)
    p2._EXT_CACHE = None
    fake_group = object()
    with (
        patch("torch.distributed.get_world_size", return_value=8),
        patch(
            "torch.distributed.all_gather_object",
            side_effect=lambda out, val, group=None: out.__setitem__(0, "RuntimeError: nvcc failed"),
        ),
        patch("torch.utils.cpp_extension.load_inline", side_effect=AssertionError("rank 1 must not compile after rank 0 failed")),
    ):
        with pytest.raises(RuntimeError, match="Rank 0 SM120 Phase 2 CUDA JIT compile failed"):
            p2.load_sm120_p2_comm_ext(rank_in_group=1, sync_group=fake_group)

    # 2) IntraNumaSparseIpcWorkspace phase-2 open error on 1 peer rolls back self_ptr + opened handles
    closed = []
    freed = []
    fake_ext = SimpleNamespace(
        alloc_ipc_buffer=lambda nbytes: [0x1000] + [1] * 64,
        open_ipc_handle=lambda h: 0x2000,
        close_ipc_handle=lambda p: closed.append(p),
        free_ipc_buffer=lambda p: freed.append(p),
    )
    gather_calls = {"n": 0}

    def _fake_all_gather(out, val, group=None):
        gather_calls["n"] += 1
        if gather_calls["n"] == 1:
            for i in range(4):
                out[i] = ([1] * 64, None)
        else:
            out[0] = None
            out[1] = "RuntimeError: cudaIpcOpenMemHandle peer 1 failed"
            out[2] = None
            out[3] = None

    with patch("torch.distributed.all_gather_object", side_effect=_fake_all_gather):
        with pytest.raises(RuntimeError, match="IntraNumaSparseIpcWorkspace open failed"):
            p2.IntraNumaSparseIpcWorkspace(
                fake_ext,
                fake_group,
                local_rank=0,
                device=torch.device("cpu"),
                max_chunk_rows=32,
                hidden_bf16=16,
            )
    assert len(closed) == 3
    assert freed == [0x1000]


def test_p3_c8_single_rank_guard_uniform_flat_rs_and_defensive_hardenings():
    """Verify c8 Phase 3 polish:
    1) Single-rank (c=1) varlen AG/RS guard (requires >=2 active ranks).
    2) Uniform pipelined RS uses flat sparse_ws.reduce_scatter(variant=0) while
       varlen uses reduce_scatter_v3, with exact numerical parity.
    3) #319 defensive hardenings: zero dst_weights on skipped/inactive rows,
       PinnedShmPairWorkspace _dma_slot=1 & mode-mix guard, 16B alignment,
       non-overlap, and persistent peer_rx numel check.
    """
    from sglang.srt.distributed.device_communicators import sm120_p2_comm as p2

    # 3a) C++ kernel source invariants (#319 item 1)
    assert "dst_weights[threadIdx.x] = 0.0f;" in p2.CUDA_SRC
    assert "dst_weights[lid] = 0.0f;" in p2.CUDA_SRC
    assert "id_byte_off + static_cast<int64_t>(top_k) * 8 <= row_bytes" in p2.CUDA_SRC

    # 3b) PinnedShmPairWorkspace _dma_slot init & mode-mix guard (#319 item 2)
    ws = object.__new__(p2.PinnedShmPairWorkspace)
    ws._ws_mode = None
    ws._assert_ws_mode("dma")
    ws._assert_ws_mode("dma")
    with pytest.raises(RuntimeError, match="cannot mix 'kernel' with 'dma'"):
        ws._assert_ws_mode("kernel")
    ws_src = __import__("inspect").getsource(p2.PinnedShmPairWorkspace.__init__)
    assert "self._dma_slot: int = 1" in ws_src

    # Build lightweight HierarchicalNumaCommunicator stub for guard + dispatch tests
    class _SimEvent:
        def record(self, stream=None):
            pass

    class _SimStream:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def wait_event(self, ev):
            pass

        def wait_stream(self, s):
            pass

    sim_main = _SimStream()
    sim_shm = _SimStream()
    calls = []

    def _fake_flat_rs(out_pp, inp_c, topk_ids, *, ep_start, ep_end, variant, input_rank_stride_rows, row_offset):
        calls.append(("flat_rs", variant, out_pp.shape[0] // 2, input_rank_stride_rows, row_offset))
        c = out_pp.shape[0] // 2
        v = inp_c.view(2, 4, input_rank_stride_rows, 16)
        out_pp[:c].copy_(v[0, 0, row_offset : row_offset + c])
        out_pp[c:].copy_(v[1, 0, row_offset : row_offset + c])

    def _fake_v3_rs(out_pp, inp_c, topk_ids, *, rank_base_row, rank_chunk_rows, ep_start, ep_end):
        calls.append(("rsv3", tuple(rank_chunk_rows)))
        c0, c1 = rank_chunk_rows[0], rank_chunk_rows[4]
        if c0 > 0:
            out_pp[:c0].copy_(inp_c[rank_base_row[0] : rank_base_row[0] + c0])
        if c1 > 0:
            out_pp[c0 : c0 + c1].copy_(inp_c[rank_base_row[4] : rank_base_row[4] + c1])

    def _fake_dma_rs(out_sl, pp_sl, rx_sc, *, rows_self, rows_peer, row_bytes, write_remote):
        calls.append(("dma_rs", rows_self, rows_peer))
        if rows_self > 0:
            if rows_peer > 0:
                out_sl.copy_(pp_sl[:rows_self] + pp_sl[rows_self : rows_self + rows_self])
            else:
                out_sl.copy_(pp_sl[:rows_self])

    comm = object.__new__(hnc.HierarchicalNumaCommunicator)
    comm.disabled = False
    comm.world_size = 8
    comm.island_size = 4
    comm.rank_in_group = 0
    comm.island_idx = 0
    comm.local_idx = 0
    comm._ag_enabled = True
    comm._rs_enabled = True
    comm._p3_shm_stream = sim_shm
    comm._p3_ev_ag_start = _SimEvent()
    comm._p3_ev_ag_shm_done = _SimEvent()
    comm._p3_ev_ag_a1 = [_SimEvent(), _SimEvent()]
    comm._p3_ev_ag_a2 = [_SimEvent(), _SimEvent()]
    comm._p3_ev_rs_s1 = [_SimEvent(), _SimEvent()]
    comm._p3_ev_rs_s2 = [_SimEvent(), _SimEvent()]
    comm._p3_dummy_u8 = torch.zeros((1, 64), dtype=torch.uint8)
    comm._p3_dummy_bf16 = torch.zeros((1, 16), dtype=torch.bfloat16)
    comm._p3_ag_peer_rx_b = [torch.empty((16,), dtype=torch.uint8), torch.empty((16,), dtype=torch.uint8)]
    comm._p3_rs_pp_b = [torch.empty((2 * 32, 16), dtype=torch.bfloat16) for _ in range(2)]
    comm._p3_rs_rx_sc = [torch.empty((32, 16), dtype=torch.bfloat16) for _ in range(2)]
    comm._sparse_ag_ws = SimpleNamespace(
        max_rows_per_src=64,
        max_row_bytes=64,
        all_gather_half=lambda *a, **kw: calls.append(("ag_half",)),
    )
    comm._sparse_rs_ws = SimpleNamespace(
        max_chunk_rows=32,
        hidden_bf16=16,
        reduce_scatter=_fake_flat_rs,
        reduce_scatter_v3=_fake_v3_rs,
    )
    comm._shm_pair_ws = SimpleNamespace(
        slot_bytes=64 * 64,
        nreal_all_gather=lambda peer_rx, *a, **kw: calls.append(("nreal_ag", tuple(peer_rx.shape))),
    )
    comm._shm_dma_ws = SimpleNamespace(
        slot_bytes=64 * 64,
        dma_reduce_scatter_varlen=_fake_dma_rs,
    )
    comm._sparse_rs_hint = None

    # 1) Single-rank c=1 guard on should_varlen_routed_ag & should_varlen_sparse_rs
    c1_sizes = [16, 0, 0, 0, 0, 0, 0, 0]
    c2_sizes = [16, 16, 0, 0, 0, 0, 0, 0]
    ag_in_16 = _fake_cuda(torch.zeros((16, 64), dtype=torch.uint8))
    ag_out_16 = _fake_cuda(torch.zeros((16, 64), dtype=torch.uint8))
    ag_out_32 = _fake_cuda(torch.zeros((32, 64), dtype=torch.uint8))
    rs_in_16 = _fake_cuda(torch.zeros((16, 16), dtype=torch.bfloat16))
    rs_in_32 = _fake_cuda(torch.zeros((32, 16), dtype=torch.bfloat16))
    rs_out_16 = _fake_cuda(torch.zeros((16, 16), dtype=torch.bfloat16))
    ids_16 = _fake_cuda(torch.zeros((16, 6), dtype=torch.int32))
    ids_32 = _fake_cuda(torch.zeros((32, 6), dtype=torch.int32))

    with (
        envs.SGLANG_SM120_VARLEN_HIER_PREFILL.override(True),
        envs.SGLANG_SM120_PREFILL_DMA_SHM.override(True),
        patch.object(hnc, "_is_cuda_stream_capturing", return_value=False),
    ):
        assert comm.should_varlen_routed_ag(ag_out_16, ag_in_16, sizes=c1_sizes, row_bytes=64, num_experts=384) is False
        assert comm.should_varlen_routed_ag(ag_out_32, ag_in_16, sizes=c2_sizes, row_bytes=64, num_experts=384) is True
        # Overlapping tensors rejected (#319 item 3)
        assert comm.should_varlen_routed_ag(ag_out_32, _fake_cuda(ag_out_32[:16]), sizes=c2_sizes, row_bytes=64, num_experts=384) is False
        # Unaligned data_ptr rejected (#319 item 3)
        unaligned = _fake_cuda(torch.zeros((16 * 64 + 8,), dtype=torch.uint8)[1 : 1 + 16 * 64].view(16, 64))
        assert comm.should_varlen_routed_ag(ag_out_32, unaligned, sizes=c2_sizes, row_bytes=64, num_experts=384) is False
        assert comm.should_sparse_routed_ag(_fake_cuda(torch.zeros((128, 64), dtype=torch.uint8)), unaligned, row_bytes=64, num_experts=384) is False

        with comm.sparse_rs_hint(ids_16, 0, 48):
            assert comm.should_varlen_sparse_rs(rs_out_16, rs_in_16, c1_sizes) is False
        with comm.sparse_rs_hint(ids_32, 0, 48):
            assert comm.should_varlen_sparse_rs(rs_out_16, rs_in_32, c2_sizes) is True
            assert comm.should_varlen_sparse_rs(_fake_cuda(rs_in_32[:16]), rs_in_32, c2_sizes) is False

    # 3c) hierarchical_sparse_routed_ag handles undersized persistent _p3_ag_peer_rx_b (#319 item 3)
    calls.clear()
    with (
        patch("torch.cuda.current_stream", return_value=sim_main),
        patch("torch.cuda.stream", return_value=sim_shm),
        patch.object(hnc, "_is_cuda_stream_capturing", return_value=False),
    ):
        comm.hierarchical_sparse_routed_ag(
            torch.zeros((8 * 4, 64), dtype=torch.uint8),
            torch.zeros((4, 64), dtype=torch.uint8),
            n_real_ptr=None,
            row_bytes=64,
            id_byte_off=0,
            top_k=1,
            num_experts=384,
        )
    assert ("nreal_ag", (4, 64)) in calls

    # 2) Uniform pipelined RS uses flat sparse_ws.reduce_scatter(variant=0) while varlen uses rsv3
    calls.clear()
    u_rows = 48
    u_in = _fake_cuda(torch.randn((8 * u_rows, 16), dtype=torch.bfloat16))
    u_out = _fake_cuda(torch.empty((u_rows, 16), dtype=torch.bfloat16))
    u_ids = _fake_cuda(torch.zeros((8 * u_rows, 6), dtype=torch.int32))
    with (
        envs.SGLANG_SM120_PIPELINED_PREFILL_RS.override(True),
        envs.SGLANG_SM120_PREFILL_DMA_SHM.override(True),
        patch("torch.cuda.current_stream", return_value=sim_main),
        patch("torch.cuda.stream", return_value=sim_shm),
        patch.object(hnc, "_is_cuda_stream_capturing", return_value=False),
    ):
        with comm.sparse_rs_hint(u_ids, 0, 48):
            comm.hierarchical_varlen_sparse_rs(u_out, u_in, [u_rows] * 8)
    assert [c for c in calls if c[0] in ("flat_rs", "rsv3")] == [
        ("flat_rs", 0, 32, 48, 0),
        ("flat_rs", 0, 16, 48, 32),
    ]
    u_view = u_in.view(2, 4, u_rows, 16)
    assert torch.equal(u_out, u_view[0, 0] + u_view[1, 0])

    # Non-uniform sizes still use rsv3
    calls.clear()
    v_sizes = [48, 16, 0, 0, 48, 0, 0, 0]
    v_in = _fake_cuda(torch.randn((sum(v_sizes), 16), dtype=torch.bfloat16))
    v_out = _fake_cuda(torch.empty((48, 16), dtype=torch.bfloat16))
    v_ids = _fake_cuda(torch.zeros((sum(v_sizes), 6), dtype=torch.int32))
    with (
        envs.SGLANG_SM120_VARLEN_HIER_PREFILL.override(True),
        envs.SGLANG_SM120_PREFILL_DMA_SHM.override(True),
        patch("torch.cuda.current_stream", return_value=sim_main),
        patch("torch.cuda.stream", return_value=sim_shm),
        patch.object(hnc, "_is_cuda_stream_capturing", return_value=False),
    ):
        with comm.sparse_rs_hint(v_ids, 0, 48):
            comm.hierarchical_varlen_sparse_rs(v_out, v_in, v_sizes)
    assert [c[0] for c in calls if c[0] in ("flat_rs", "rsv3")] == ["rsv3", "rsv3"]
    assert torch.equal(v_out, v_in[:48] + v_in[64:112])
