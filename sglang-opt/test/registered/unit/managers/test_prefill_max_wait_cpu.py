"""CPU unit tests for --prefill-decode-interval-max-wait-ms and chunked_req fix."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sglang.srt.managers.scheduler import Scheduler


def _make_scheduler(*, interval: int, min_bs: int = 0, max_wait_s: float = 0.0):
    s = Scheduler.__new__(Scheduler)
    s.prefill_decode_interval = interval
    s._prefill_decode_interval_remaining = 0
    s._prefill_decode_interval_armed_at = 0.0
    s.prefill_decode_interval_min_bs = min_bs
    s.prefill_decode_interval_max_wait_s = max_wait_s
    s.require_mlp_sync = False
    s.waiting_queue = []
    s.chunked_reqs = []
    return s


def _make_req(t: float):
    return SimpleNamespace(time_stats=SimpleNamespace(wait_queue_entry_time=t))


def _make_running(bs: int):
    return SimpleNamespace(
        batch_size=lambda: bs,
        is_empty=lambda: bs == 0,
        is_prefill_only=False,
    )


def _arm(s: Scheduler, now: float):
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: True))
    with patch("sglang.srt.managers.scheduler.time.perf_counter", return_value=now):
        s._arm_prefill_decode_interval(batch)


class TestPrefillMaxWaitCpu(unittest.TestCase):
    def test_queued_request_bounds_wait(self):
        s = _make_scheduler(interval=4, max_wait_s=0.5)
        s.waiting_queue = [_make_req(100.0), _make_req(100.4)]
        _arm(s, 100.0)
        with patch("sglang.srt.managers.scheduler.time.perf_counter", return_value=100.3):
            self.assertTrue(s._should_defer_prefill(_make_running(8)))
        with patch("sglang.srt.managers.scheduler.time.perf_counter", return_value=100.5):
            self.assertFalse(s._should_defer_prefill(_make_running(8)))
        self.assertEqual(s._prefill_decode_interval_remaining, 0)

    def test_chunked_req_bounds_from_last_armed_not_initial_arrival(self):
        s = _make_scheduler(interval=4, max_wait_s=0.5)
        s.chunked_reqs = [_make_req(100.0)]
        _arm(s, 102.0)
        with patch("sglang.srt.managers.scheduler.time.perf_counter", return_value=102.3):
            self.assertTrue(s._should_defer_prefill(_make_running(8)))
        with patch("sglang.srt.managers.scheduler.time.perf_counter", return_value=102.5):
            self.assertFalse(s._should_defer_prefill(_make_running(8)))
        self.assertEqual(s._prefill_decode_interval_remaining, 0)

    def test_zero_max_wait_disables_early_break(self):
        s = _make_scheduler(interval=2, max_wait_s=0.0)
        s.waiting_queue = [_make_req(100.0)]
        _arm(s, 100.0)
        with patch("sglang.srt.managers.scheduler.time.perf_counter", return_value=999.0):
            self.assertTrue(s._should_defer_prefill(_make_running(8)))
            self.assertTrue(s._should_defer_prefill(_make_running(8)))
            self.assertFalse(s._should_defer_prefill(_make_running(8)))


if __name__ == "__main__":
    unittest.main()
