"""CPU unit tests for SWA #gate-lost-token observability counter (maolin 0002)."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.managers.req import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    PrefillStats,
    SchedulerMetricsReporter,
)
from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder
from sglang.srt.mem_cache.base_prefix_cache import MatchResult
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestSwaGateLostTokens(CustomTestCase):
    def test_req_full_kv_hit_length_apply_and_retract_reset(self):
        req = SimpleNamespace(
            prefix_indices=None,
            prefix_len=0,
            last_node=None,
            last_host_node=None,
            best_match_node=None,
            host_hit_length=0,
            mamba_host_hit_length=0,
            matched_window_host_hit_lengths={},
            num_matched_prefix_tokens=0,
            swa_branching_seqlen=None,
            mamba_branching_seqlen=None,
            full_kv_hit_length=0,
            bidir_prefix_len=-1,
            extra_key=None,
            kv=SimpleNamespace(protect_prefix=lambda _n: None),
            _compute_max_prefix_len=lambda n: n,
        )
        # Full KV matched 4096 tokens, but SWA window gated usable prefix down to 1024.
        match = MatchResult(
            device_prefix_len=1024,
            last_device_node="dev",
            last_host_node=None,
            best_match_node="dev",
            full_kv_hit_length=4096,
            swa_branching_seqlen=4096,
        )
        fake_tree = SimpleNamespace(match_prefix=lambda _params: match)
        with mock.patch(
            "sglang.srt.mem_cache.common._req_radix_key", return_value=None
        ):
            match_kv_cache(req, fake_tree, token_ids=list(range(5000)))
        self.assertEqual(req.prefix_len, 1024)
        self.assertEqual(req.full_kv_hit_length, 4096)

        # Verify Req.__init__ initializes full_kv_hit_length=0 and reset_for_retract clears it.
        real_req = Req(
            rid="r0",
            origin_input_text="hi",
            origin_input_ids=[1, 2, 3],
            sampling_params=SamplingParams(),
        )
        self.assertEqual(real_req.full_kv_hit_length, 0)
        real_req.full_kv_hit_length = 4096
        real_req.reset_for_retract()
        self.assertEqual(real_req.full_kv_hit_length, 0)

    def test_prefill_adder_accumulates_gate_lost_tokens_non_negative(self):
        adder = PrefillAdder.__new__(PrefillAdder)
        adder.log_hit_tokens = 0
        adder.reprocessed_log_hit_tokens = 0
        adder.log_device_hit_tokens = 0
        adder.log_host_hit_tokens = 0
        adder.log_storage_hit_tokens = 0
        adder.log_input_tokens = 0
        adder.log_replay_tokens = 0
        adder.log_gate_lost_tokens = 0
        adder.tree_cache = SimpleNamespace(
            finish_storage_prefetch_admission=lambda *a, **kw: None
        )

        # Request 1: full_kv_hit=4096, actual prefix_len=1024 -> +3072 lost
        req1 = SimpleNamespace(
            prefix_len=1024,
            full_kv_hit_length=4096,
            retracted_stain=False,
            storage_hit_length=0,
            storage_hit_start=0,
            host_hit_is_storage=False,
            host_hit_length=0,
            host_loaded_length=0,
            cache_request_handle=None,
            materialized_host_hit_len=lambda: 0,
            fulfilled_storage_hit_len=lambda _p: 0,
            needs_host_load_back=lambda: False,
        )
        adder._account_prefill_cache_admission(req1, prefix_len=1024)
        self.assertEqual(adder.log_gate_lost_tokens, 3072)

        # Request 2: full_kv_hit <= prefix_len -> clamped at 0 (never negative)
        req2 = SimpleNamespace(
            prefix_len=2048,
            full_kv_hit_length=1024,
            retracted_stain=False,
            storage_hit_length=0,
            storage_hit_start=0,
            host_hit_is_storage=False,
            host_hit_length=0,
            host_loaded_length=0,
            cache_request_handle=None,
            materialized_host_hit_len=lambda: 0,
            fulfilled_storage_hit_len=lambda _p: 0,
            needs_host_load_back=lambda: False,
        )
        adder._account_prefill_cache_admission(req2, prefix_len=2048)
        self.assertEqual(adder.log_gate_lost_tokens, 3072)

        # Request 3: retracted_stain skips accounting
        req3 = SimpleNamespace(
            prefix_len=0,
            full_kv_hit_length=8192,
            retracted_stain=True,
            cache_request_handle=None,
        )
        adder.tree_cache.discard_storage_prefetch_accounting = lambda _h: None
        adder._account_prefill_cache_admission(req3, prefix_len=0)
        self.assertEqual(adder.log_gate_lost_tokens, 3072)

    def test_prefill_stats_and_log_message_formatting(self):
        adder = SimpleNamespace(
            log_input_tokens=512,
            log_replay_tokens=0,
            log_gate_lost_tokens=3072,
            log_hit_tokens=1024,
            reprocessed_log_input_tokens=0,
            reprocessed_log_hit_tokens=0,
            log_device_hit_tokens=1024,
            log_host_hit_tokens=0,
            log_storage_hit_tokens=0,
            new_token_ratio=0.7,
            can_run_list=["r1"],
        )
        stats = PrefillStats.from_adder(adder, running_reqs=[], num_pending_tokens=0)
        self.assertEqual(stats.log_gate_lost_tokens, 3072)

        # Fallback when an external/mocked adder omits log_gate_lost_tokens.
        adder_no_field = SimpleNamespace(
            **{k: v for k, v in vars(adder).items() if k != "log_gate_lost_tokens"}
        )
        stats_zero = PrefillStats.from_adder(
            adder_no_field, running_reqs=[], num_pending_tokens=0
        )
        self.assertEqual(stats_zero.log_gate_lost_tokens, 0)

        # Exercise SchedulerMetricsReporter.report_prefill_stats formatting directly.
        reporter = SchedulerMetricsReporter.__new__(SchedulerMetricsReporter)
        reporter.is_stats_logging_rank = True
        reporter.current_scheduler_metrics_enabled = False
        reporter.enable_mfu_metrics = False
        reporter.last_prefill_stats_tic = 0.0
        reporter.last_input_throughput = 0.0
        reporter._graph_backend_label = "CG"
        reporter.stats = SimpleNamespace(new_token_ratio=0.0)
        reporter.scheduler = SimpleNamespace(
            waiting_queue=[],
            disaggregation_mode=None,
            forward_ct=1,
            pool_stats_observer=SimpleNamespace(
                get_pool_stats=lambda: SimpleNamespace(
                    get_prefill_usage_msg_parts=lambda: ["token usage: 0.10"]
                )
            ),
            kv_events_publisher=SimpleNamespace(publish_kv_events=lambda: None),
        )
        batch = SimpleNamespace(reqs=[], forward_iter=1)

        with (
            mock.patch(
                "sglang.srt.managers.scheduler_components.metrics_reporter.get_disagg",
                return_value=SimpleNamespace(
                    language_only=False, encoder_transfer_backend=""
                ),
            ),
            mock.patch(
                "sglang.srt.managers.scheduler_components.metrics_reporter.ENABLE_METRICS_DEVICE_TIMER",
                False,
            ),
            mock.patch(
                "sglang.srt.managers.scheduler_components.metrics_reporter.logger"
            ) as mock_logger,
        ):
            reporter.report_prefill_stats(batch, stats, can_run_cuda_graph=False)
            msg_nonzero = mock_logger.info.call_args[0][0]
            self.assertIn("#gate-lost-token: 3072, ", msg_nonzero)

            mock_logger.reset_mock()
            reporter.report_prefill_stats(batch, stats_zero, can_run_cuda_graph=False)
            msg_zero = mock_logger.info.call_args[0][0]
            self.assertNotIn("#gate-lost-token", msg_zero)


if __name__ == "__main__":
    unittest.main()
