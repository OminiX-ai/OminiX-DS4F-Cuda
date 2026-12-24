"""CPU unit tests for ShmTagExchange-backed exchange_sync_rows and folded
DSpark verify-tier exchange in MLPSyncBatchInfo."""

from __future__ import annotations

import ctypes
import sys
import threading
import time
import unittest
from contextlib import nullcontext
from multiprocessing import shared_memory
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers.scheduler_components import (  # noqa: E402
    dp_attn,
    shm_tag_exchange,
)
from sglang.srt.managers.scheduler_components.shm_tag_exchange import (  # noqa: E402
    _MAX_SAFE_VAL,
    _OVERFLOW_SENTINEL,
    ShmTagExchange,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.utils import stale_shm_cleanup  # noqa: E402

register_cpu_ci(est_time=35, suite="base-a-test-cpu")


def _shm_names():
    # macOS caps POSIX shared-memory names at 30 bytes.
    if sys.platform == "darwin":
        return patch.object(stale_shm_cleanup, "_SGL_SHM_PREFIX", "s")
    return nullcontext()


def _posix_shm_permitted() -> bool:
    """Detect restricted macOS/container sandboxes that deny shm_open(2)."""
    name = f"s_probe_{time.time_ns() % 1_000_000}"
    try:
        shm = shared_memory.SharedMemory(create=True, size=64, name=name)
        shm.close()
        shm.unlink()
        return True
    except PermissionError:
        return False


def _sleep_on_idle(on: bool):
    return patch.object(
        shm_tag_exchange, "get_device", return_value=SimpleNamespace(sleep_on_idle=on)
    )


def _make_inprocess_shm_exchanges(world: int, width: int) -> list[ShmTagExchange]:
    """Create ``world`` ShmTagExchange views over one shared ctypes table so
    multi-rank concurrent protocol tests run even where shm_open(2) is blocked."""
    shared_table = (ctypes.c_int64 * (2 * world * width))()
    exchanges = []
    for r in range(world):
        ex = ShmTagExchange.__new__(ShmTagExchange)
        ex.group = None
        ex.world = world
        ex.rank = r
        ex.width = width
        ex.rows = world
        ex.seq = 0
        ex.timeout_s = 10.0
        ex.table = shared_table
        exchanges.append(ex)
    return exchanges


def _worker_shm_sync_rounds(rank: int, world: int, init_file: str) -> None:
    dist.init_process_group(
        backend="gloo", init_method=Path(init_file).as_uri(), rank=rank, world_size=world
    )
    group = dist.group.WORLD
    exchange = None
    try:
        shm_tag_exchange._EXCHANGES.clear()
        with (
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.override(True),
            _sleep_on_idle(False),
            _shm_names(),
        ):
            exchange = shm_tag_exchange.get_shm_exchange(
                group, kind="mlpsync", multihost=True, width=17
            )
            assert isinstance(exchange, ShmTagExchange)
            exchange.timeout_s = 30.0
            parallel = SimpleNamespace(
                tp_group=SimpleNamespace(
                    active_ranks_cpu=torch.ones(world, dtype=torch.int64)
                )
            )
            tiers_by_round = [
                [24, 16, 0, 32],
                [-1, 24, 0, 16],
                [0, 0, 0, 0],
                [40, 32, 24, 16],
                [None, 24, 16, 8],
            ]
            for round_idx, round_tiers in enumerate(tiers_by_round):
                if rank == (round_idx % world):
                    time.sleep(0.01)
                info = dp_attn.MLPSyncBatchInfo(
                    num_dp_ranks=world,
                    tp_size=1,
                    cp_size=1,
                    num_tokens=4 + rank + 10 * round_idx,
                    num_tokens_for_logprob=4 + rank,
                    can_run_decode_cuda_graph=(rank != 0 or round_idx % 2 == 0),
                    can_run_draft_cuda_graph=True,
                    can_run_prefill_cuda_graph=False,
                    is_extend_in_batch=False,
                    local_can_run_tbo=False,
                    local_forward_mode=ForwardMode.DECODE.value,
                    attention_pairs=34_359_738_368 + rank * 1024 + round_idx,
                    is_shutting_down=(round_idx == 4 and rank == world - 1),
                    drain_state=(rank + round_idx) % 8,
                    last_step_id=100 * round_idx + rank,
                    full_gc_vote=(round_idx == 2 and rank == 1),
                    spec_verify_tier_num_tokens=round_tiers[rank],
                )
                local = info._get_local_tensor(device="cpu")
                assert local.numel() == 17
                reference = torch.zeros(world * local.numel(), dtype=torch.int64)
                dp_attn.all_gather_single(reference, local, group=group)

                got = torch.zeros_like(reference)
                dp_attn.exchange_sync_rows(got, local, group=group)
                assert torch.equal(got, reference), (
                    f"rank={rank} round={round_idx} shm mismatch"
                )

                with patch.object(dp_attn, "get_parallel", return_value=parallel):
                    info.all_gather(device="cpu", group=group)

                expected_tiers = (
                    None if any(t is None for t in round_tiers) else round_tiers
                )
                assert info.global_spec_verify_tier_num_tokens == expected_tiers, (
                    round_idx,
                    info.global_spec_verify_tier_num_tokens,
                    expected_tiers,
                )
                assert info.global_attention_pairs == [
                    34_359_738_368 + r * 1024 + round_idx for r in range(world)
                ]
                assert info.any_full_gc_vote == (round_idx == 2)
                assert info.any_shutting_down == (round_idx == 4)

            assert exchange.seq == 2 * len(tiers_by_round), exchange.seq
    finally:
        if exchange is not None:
            exchange.close()
        shm_tag_exchange._EXCHANGES.clear()
        dist.destroy_process_group()


def _worker_shm_overflow_fallback(rank: int, world: int, init_file: str) -> None:
    dist.init_process_group(
        backend="gloo", init_method=Path(init_file).as_uri(), rank=rank, world_size=world
    )
    group = dist.group.WORLD
    exchange = None
    try:
        shm_tag_exchange._EXCHANGES.clear()
        with (
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.override(True),
            _sleep_on_idle(False),
            _shm_names(),
        ):
            exchange = shm_tag_exchange.get_shm_exchange(
                group, kind="mlpsync", multihost=True, width=17
            )
            assert isinstance(exchange, ShmTagExchange)
            exchange.timeout_s = 30.0

            cases = [
                ("normal_boundary", _MAX_SAFE_VAL, False),
                ("sentinel_exact", _OVERFLOW_SENTINEL, True),
                ("overflow_2_40", 1 << 40, True),
                ("overflow_2_50", 1 << 50, True),
                ("negative_one", -1, True),
                ("negative_large", -987_654_321, True),
                ("resume_normal", 42_000, False),
            ]
            gloo_calls = 0
            orig_gloo = dp_attn._exchange_sync_rows_gloo

            def _counting_gloo(*args, **kwargs):
                nonlocal gloo_calls
                gloo_calls += 1
                return orig_gloo(*args, **kwargs)

            with patch.object(
                dp_attn, "_exchange_sync_rows_gloo", side_effect=_counting_gloo
            ):
                for label, special_val, expect_fallback in cases:
                    row = [rank * 100 + c for c in range(17)]
                    if rank == 2:
                        row[10] = special_val
                    local = torch.tensor(row, dtype=torch.int64)
                    reference = torch.zeros(world * 17, dtype=torch.int64)
                    dp_attn.all_gather_single(reference, local, group=group)

                    before_gloo = gloo_calls
                    got = torch.zeros_like(reference)
                    dp_attn.exchange_sync_rows(got, local, group=group)

                    assert torch.equal(got, reference), (
                        f"rank={rank} case={label} mismatch: {got} vs {reference}"
                    )
                    fell_back = gloo_calls > before_gloo
                    assert fell_back == expect_fallback, (
                        f"rank={rank} case={label} fell_back={fell_back} "
                        f"expected={expect_fallback}"
                    )
            assert exchange.seq == len(cases), exchange.seq
    finally:
        if exchange is not None:
            exchange.close()
        shm_tag_exchange._EXCHANGES.clear()
        dist.destroy_process_group()


class TestDPAttnShmSync(CustomTestCase):
    def test_inprocess_multirank_shm_exchange_rounds_and_overflow_fallback(self):
        """4 concurrent ranks sharing a real ShmTagExchange ctypes table exercise
        double-buffered parity flips, 262K-ctx attention_pairs, folded verify
        tiers, and deadlock-free single-rank negative/overflow Gloo fallback."""
        world, width = 4, 17
        exchanges = _make_inprocess_shm_exchanges(world, width)
        gloo_barrier = threading.Barrier(world)
        gloo_inbox: list[Optional[torch.Tensor]] = [None] * world
        gloo_fallback_counts = [0] * world
        errors: list[BaseException] = []

        cases = [
            ("normal_262k_pairs", 34_359_738_368, False),
            ("max_safe_val", _MAX_SAFE_VAL, False),
            ("sentinel_exact", _OVERFLOW_SENTINEL, True),
            ("overflow_2_40", 1 << 40, True),
            ("overflow_2_50", 1 << 50, True),
            ("negative_one", -1, True),
            ("negative_large", -987_654_321, True),
            ("resume_normal", 42_000, False),
        ]

        def _fake_gloo(global_flat, local_row, group, *, world_size, narrowed):
            r = group.rank
            gloo_fallback_counts[r] += 1
            gloo_inbox[r] = local_row.clone()
            gloo_barrier.wait(timeout=10.0)
            global_flat.copy_(torch.stack(gloo_inbox).flatten())
            gloo_barrier.wait(timeout=10.0)

        def _rank_thread(r: int):
            try:
                fake_group = SimpleNamespace(rank=r)
                for idx, (label, special_val, expect_fallback) in enumerate(cases):
                    if r == (idx % world):
                        time.sleep(0.002)
                    row = [r * 100 + c for c in range(width)]
                    if r == 2:
                        row[10] = special_val
                    local = torch.tensor(row, dtype=torch.int64)
                    expected = torch.stack(
                        [
                            torch.tensor(
                                [
                                    special_val if (peer == 2 and c == 10) else peer * 100 + c
                                    for c in range(width)
                                ],
                                dtype=torch.int64,
                            )
                            for peer in range(world)
                        ]
                    ).flatten()

                    before = gloo_fallback_counts[r]
                    got = torch.zeros(world * width, dtype=torch.int64)
                    dp_attn.exchange_sync_rows(got, local, group=fake_group)
                    self.assertTrue(
                        torch.equal(got, expected),
                        f"rank={r} case={label} mismatch: {got} vs {expected}",
                    )
                    self.assertEqual(
                        gloo_fallback_counts[r] > before,
                        expect_fallback,
                        f"rank={r} case={label} fallback mismatch",
                    )
            except BaseException as exc:
                errors.append(exc)

        with (
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.override(True),
            patch.object(dist, "get_world_size", return_value=world),
            patch.object(
                dp_attn,
                "get_shm_exchange",
                side_effect=lambda group, **_kw: exchanges[group.rank],
            ),
            patch.object(dp_attn, "_exchange_sync_rows_gloo", side_effect=_fake_gloo),
        ):
            threads = [
                threading.Thread(target=_rank_thread, args=(r,)) for r in range(world)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=20.0)
                self.assertFalse(t.is_alive(), "rank thread deadlocked")

        if errors:
            raise errors[0]
        for r in range(world):
            self.assertEqual(exchanges[r].seq, len(cases))
            self.assertEqual(gloo_fallback_counts[r], 5)

    def test_exchange_sync_rows_shm_matches_all_gather_across_rounds(self):
        if not _posix_shm_permitted():
            self.skipTest("POSIX shared_memory is blocked in this sandbox")
        with TemporaryDirectory() as directory:
            fork_ranks(
                _worker_shm_sync_rounds,
                args=(4, str(Path(directory) / "gloo-init-rounds")),
                nprocs=4,
            )

    def test_exchange_sync_rows_overflow_and_negative_fallback_no_deadlock(self):
        if not _posix_shm_permitted():
            self.skipTest("POSIX shared_memory is blocked in this sandbox")
        with TemporaryDirectory() as directory:
            fork_ranks(
                _worker_shm_overflow_fallback,
                args=(4, str(Path(directory) / "gloo-init-overflow")),
                nprocs=4,
            )

    def test_exchange_sync_rows_bypasses_shm_when_disabled_or_narrowed(self):
        local = torch.arange(17, dtype=torch.int64)
        fake_group = object()
        with (
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.override(False),
            patch.object(dist, "get_world_size", return_value=4),
            patch.object(dp_attn, "get_shm_exchange") as mock_shm,
            patch.object(dp_attn, "_exchange_sync_rows_gloo") as mock_gloo,
        ):
            out = torch.zeros(4 * 17, dtype=torch.int64)
            dp_attn.exchange_sync_rows(out, local, group=fake_group)
            mock_shm.assert_not_called()
            mock_gloo.assert_called_once()

        with (
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.override(True),
            patch.object(dist, "get_world_size", return_value=4),
            patch.object(dp_attn, "get_shm_exchange") as mock_shm,
            patch.object(dp_attn, "_exchange_sync_rows_gloo") as mock_gloo,
        ):
            out = torch.zeros(8 * 17, dtype=torch.int64)
            dp_attn.exchange_sync_rows(out, local, group=fake_group)
            mock_shm.assert_not_called()
            mock_gloo.assert_called_once()
            self.assertTrue(mock_gloo.call_args.kwargs["narrowed"])

    def test_folded_verify_tier_encoding_and_update_gather_batch(self):
        """Column 15 encodes optional verify tier without moving departure_pending
        (col -1), and _update_gather_batch sets/resets the folded flag cleanly."""
        with patch(
            "sglang.srt.elastic_ep.elastic_ep.departure_pending", return_value=True
        ):
            for raw_tier, expected_encoded in (
                (None, 0),
                (-1, 1),
                (0, 2),
                (24, 26),
            ):
                info = dp_attn.MLPSyncBatchInfo(
                    num_dp_ranks=2,
                    tp_size=1,
                    cp_size=1,
                    num_tokens=4,
                    num_tokens_for_logprob=4,
                    can_run_decode_cuda_graph=True,
                    can_run_draft_cuda_graph=True,
                    can_run_prefill_cuda_graph=False,
                    is_extend_in_batch=False,
                    local_can_run_tbo=False,
                    local_forward_mode=ForwardMode.DECODE.value,
                    full_gc_vote=True,
                    spec_verify_tier_num_tokens=raw_tier,
                )
                row = info._get_local_tensor("cpu")
                self.assertEqual(row.numel(), 17)
                self.assertEqual(row[14].item(), 1)
                self.assertEqual(row[15].item(), expected_encoded)
                self.assertEqual(row[-1].item(), 1)

        batch = SimpleNamespace(
            global_spec_verify_tier_num_tokens=None,
            _dspark_verify_tier_folded=False,
        )
        sync_decode = SimpleNamespace(
            num_tokens=4,
            num_tokens_for_logprob=4,
            global_num_tokens=[4, 8],
            global_num_tokens_for_logprob=[4, 8],
            tp0_info_cpu=torch.zeros((2, 17), dtype=torch.int64),
            is_extend_in_batch=False,
            tbo_split_seq_index=None,
            global_forward_mode=ForwardMode.DECODE,
            global_spec_verify_tier_num_tokens=[16, 24],
            can_run_decode_cuda_graph=True,
            can_run_draft_cuda_graph=True,
            can_run_prefill_cuda_graph=False,
            prefill_cuda_graph_max_prefix_len=0,
        )
        dp_attn._update_gather_batch(batch, sync_decode, require_mlp_tp_gather=True)
        self.assertTrue(batch._dspark_verify_tier_folded)
        self.assertEqual(batch.global_spec_verify_tier_num_tokens, [16, 24])

        sync_extend = SimpleNamespace(
            **{
                **sync_decode.__dict__,
                "is_extend_in_batch": True,
                "global_spec_verify_tier_num_tokens": [0, 24],
            }
        )
        dp_attn._update_gather_batch(batch, sync_extend, require_mlp_tp_gather=True)
        self.assertFalse(batch._dspark_verify_tier_folded)
        self.assertIsNone(batch.global_spec_verify_tier_num_tokens)


if __name__ == "__main__":
    unittest.main()
