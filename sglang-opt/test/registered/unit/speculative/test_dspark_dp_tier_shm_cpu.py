"""CPU unit tests for ShmTagExchange-backed DSpark DP verify-tier gather."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
    _VAL_BITS,
    _VAL_MASK,
    ShmTagExchange,
)
from sglang.srt.speculative.dspark_components import dspark_planner
from sglang.srt.speculative.dspark_components.dspark_planner import (
    DSparkVerifyPlanner,
    dp_global_verify_tier_num_tokens,
)


def _make_planner(*, enabled: bool = True, shm_exchange=None) -> DSparkVerifyPlanner:
    planner = DSparkVerifyPlanner.__new__(DSparkVerifyPlanner)
    planner._dp_tier_gather_enabled = enabled
    planner._dp_tier_shm = shm_exchange
    return planner


def _make_fake_shm_exchange(peer_values: list[int], rank: int = 0) -> ShmTagExchange:
    """Build an in-memory ShmTagExchange exercising the real _store / _wait_rows
    bit-packing logic without spawning processes."""
    ex = ShmTagExchange.__new__(ShmTagExchange)
    ex.world = len(peer_values)
    ex.rank = rank
    ex.width = 1
    ex.rows = ex.world
    ex.seq = 0
    ex.timeout_s = 1.0
    ex.table = (ctypes.c_int64 * (2 * ex.rows * ex.width))()

    orig_allgather = ShmTagExchange.allgather

    def _step_allgather(values):
        # Pre-populate peers for the upcoming seq before calling real allgather
        next_seq = ex.seq + 1
        tag = next_seq & ((1 << 23) - 1)
        base = (next_seq & 1) * ex.rows * ex.width
        for r, peer_v in enumerate(peer_values):
            if r != rank:
                ex._store(base + r * ex.width, [peer_v], tag)
        return orig_allgather(ex, values)

    ex.allgather = _step_allgather
    return ex


def test_shm_tier_gather_roundtrips_negative_one_sentinel_and_tiers():
    """Bias +1/-1 encoding must cleanly pass -1 sentinel through ShmTagExchange's
    unsigned [0, 2**40) range and preserve dp_global_verify_tier_num_tokens semantics."""
    # Rank 0 contributes -1 (encoded 0), peers contribute [24, 0, 32] (encoded [25, 1, 33])
    ex = _make_fake_shm_exchange([0, 25, 1, 33], rank=0)
    planner = _make_planner(enabled=True, shm_exchange=ex)
    batch = SimpleNamespace(is_extend_in_batch=False, global_spec_verify_tier_num_tokens=None)

    with patch.object(dspark_planner, "all_gather_single") as mock_gloo:
        planner._maybe_gather_dp_verify_tier(batch=batch, local_tier_num_tokens=-1)
        mock_gloo.assert_not_called()

    assert batch.global_spec_verify_tier_num_tokens == [-1, 24, 0, 32]
    assert dp_global_verify_tier_num_tokens(
        global_tier_num_tokens=batch.global_spec_verify_tier_num_tokens
    ) is None

    # Second call exercises double-buffer parity flip (seq=2) with all non-negative tiers
    ex2 = _make_fake_shm_exchange([17, 25, 1, 33], rank=0)
    ex2.seq = 1
    planner._dp_tier_shm = ex2
    with patch.object(dspark_planner, "all_gather_single") as mock_gloo:
        planner._maybe_gather_dp_verify_tier(batch=batch, local_tier_num_tokens=16)
        mock_gloo.assert_not_called()

    assert batch.global_spec_verify_tier_num_tokens == [16, 24, 0, 32]
    assert dp_global_verify_tier_num_tokens(
        global_tier_num_tokens=batch.global_spec_verify_tier_num_tokens
    ) == 32


def test_shm_tier_gather_falls_back_to_gloo_when_disabled_or_none():
    """When _dp_tier_shm is None (SHM sync off, --sleep-on-idle, or multi-node
    without MULTIHOST), must execute stock Gloo all_gather_single cleanly."""
    planner = _make_planner(enabled=True, shm_exchange=None)
    batch = SimpleNamespace(is_extend_in_batch=False, global_spec_verify_tier_num_tokens=None)
    fake_group = object()

    def _fake_ag(gathered, local_tensor, group):
        assert group is fake_group
        gathered[:] = torch.tensor([local_tensor.item(), 32, 0, 24], dtype=torch.int64)

    with (
        patch.object(
            dspark_planner,
            "get_parallel",
            return_value=SimpleNamespace(tp_group=SimpleNamespace(cpu_group=fake_group)),
        ),
        patch.object(torch.distributed, "get_world_size", return_value=4),
        patch.object(dspark_planner, "all_gather_single", side_effect=_fake_ag) as mock_ag,
    ):
        planner._maybe_gather_dp_verify_tier(batch=batch, local_tier_num_tokens=16)
        mock_ag.assert_called_once()

    assert batch.global_spec_verify_tier_num_tokens == [16, 32, 0, 24]


def test_shm_tier_gather_skips_extend_and_disabled():
    ex = MagicMock()
    planner = _make_planner(enabled=True, shm_exchange=ex)
    batch = SimpleNamespace(is_extend_in_batch=True, global_spec_verify_tier_num_tokens=[1, 2])
    planner._maybe_gather_dp_verify_tier(batch=batch, local_tier_num_tokens=0)
    assert batch.global_spec_verify_tier_num_tokens is None
    ex.allgather.assert_not_called()

    planner_off = _make_planner(enabled=False, shm_exchange=ex)
    batch2 = SimpleNamespace(is_extend_in_batch=False, global_spec_verify_tier_num_tokens=None)
    planner_off._maybe_gather_dp_verify_tier(batch=batch2, local_tier_num_tokens=24)
    assert batch2.global_spec_verify_tier_num_tokens is None
    ex.allgather.assert_not_called()


def test_shm_tier_store_rejects_underflow_and_accepts_sentinel_zero():
    """Sanity check that raw -1 fails ShmTagExchange._store while biased -1+1=0 succeeds."""
    ex = _make_fake_shm_exchange([0, 0], rank=0)
    with pytest.raises(ValueError, match="out of range"):
        ex._store(0, [-1], 1)
    ex._store(0, [0], 1)
    assert (ex.table[0] & _VAL_MASK) == 0
    assert (ex.table[0] >> _VAL_BITS) == 1
