"""CPU unit tests for Phase 4 SM120 runtime optimizations:
1. DP-Spec prefill coordination hardened under compact ragged verify mode.
2. Folded DSpark verify-tier exchange (eliminating redundant per-step barriers).
3. Decode CUDA graph grid (bs=34,36,38), pure-DP draft prep fork, and
   compact-mode DsparkVerifyEpilogue (fused accept tail + in-graph Engram
   commit + in-graph FutureMap relay).
"""

from __future__ import annotations

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.arg_groups.cuda_graph_hook import (  # noqa: E402
    generate_decode_cuda_graph_batch_sizes,
)
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.layers.attention.deepseek_v4_backend import (  # noqa: E402
    DeepseekV4AttnBackend,
)
from sglang.srt.managers.overlap_utils import FutureRelayBuffers  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (  # noqa: E402
    DecodeCudaGraphRunner,
)
from sglang.srt.runtime_context import get_exec, get_parallel  # noqa: E402
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2  # noqa: E402
from sglang.srt.speculative.dp_spec_prefill_coordination import (  # noqa: E402
    DPSpecPrefillCoordinationPlan,
)
from sglang.srt.speculative.dspark_components import (  # noqa: E402
    dspark_verify,
    dspark_worker_v2,
)
from sglang.srt.speculative.dspark_components.dspark_planner import (  # noqa: E402
    DSparkVerifyPlanner,
)
from sglang.srt.speculative.dspark_components.dspark_verify import (  # noqa: E402
    CommitInjectCtx,
    DsparkVerifyEpilogue,
)
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (  # noqa: E402
    DSparkWorkerV2,
)
from sglang.srt.speculative.ragged_verify import RaggedVerifyMode  # noqa: E402
from sglang.srt.speculative.spec_tp_sync import SpecTpSync  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _no_site_tp_sync() -> SpecTpSync:
    sync = SpecTpSync.__new__(SpecTpSync)
    sync._sites = frozenset()
    return sync


def _make_draft_input(
    *, bonus_tokens: torch.Tensor, verify_token_budget: torch.Tensor | None = None
) -> DFlashDraftInputV2:
    di = DFlashDraftInputV2.create_idle_input(device="cpu")
    di.bonus_tokens = bonus_tokens
    di.verify_token_budget = verify_token_budget
    return di


def _engram_commit_reference(history, tokens, slots, commit, live_rows, gate):
    if int(gate[0]) == 0:
        return
    n = history.shape[1]
    for r in range(slots.numel()):
        if int(live_rows[r]) == 0:
            continue
        s = int(slots[r])
        window = torch.cat([history[s], tokens[r].to(history.dtype)])
        c = int(commit[r])
        history[s] = window[c : c + n]


class TestDPSpecPrefillCoordinationCompact(CustomTestCase):
    def test_plan_accepts_list_or_tensor_prefills_and_clears_verify_tiers(self):
        for prefills in ([1, 0, 0], torch.tensor([1, 0, 0])):
            plan = DPSpecPrefillCoordinationPlan.for_dspark(
                [8192, 4, 0], [1, 4, 0], prefills, 5, 5
            )
            self.assertTrue(plan.heterogeneous)
            self.assertEqual(plan.phase_counts("draft"), ([0, 20, 0], [0, 20, 0]))
            self.assertEqual(plan.phase_counts("target"), ([8192, 20, 0], [1, 20, 0]))
            batch = SimpleNamespace(global_spec_verify_tier_num_tokens=[16, 24, 0])
            plan.apply(batch, "target", 1, local_only=False)
            self.assertIsNone(batch.global_spec_verify_tier_num_tokens)
            self.assertTrue(batch.dp_spec_prefill_coordination_applied)
            self.assertEqual(batch.global_num_tokens, [8192, 20, 0])

    def test_idle_verify_ragged_layout_returns_none_when_coordinated(self):
        worker = DSparkWorkerV2.__new__(DSparkWorkerV2)
        worker._compact_attention_dp = True
        worker._verify_planner = SimpleNamespace(
            is_compact_mode=True,
            dp_idle_layout=MagicMock(return_value="should_not_be_used"),
        )
        # Small prefill (32 <= 64) would previously have fabricated a dummy compact
        # layout on the IDLE rank; coordination must suppress it.
        batch = SimpleNamespace(
            dp_spec_prefill_coordination_applied=True,
            global_num_tokens=[32, 20, 0],
            global_spec_verify_tier_num_tokens=None,
        )
        self.assertIsNone(worker._idle_verify_ragged_layout(batch))
        worker._verify_planner.dp_idle_layout.assert_not_called()

    def test_coordinated_idle_and_extend_draft_symmetry(self):
        """IDLE rank enters _draft_context(), applies target phase, and passes
        idle_layout=None; EXTEND rank gates idle draft on _draft_requires_dp_sync."""
        events = []

        @contextlib.contextmanager
        def _fake_draft_ctx():
            events.append("enter_draft_ctx")
            yield
            events.append("exit_draft_ctx")

        worker = DSparkWorkerV2.__new__(DSparkWorkerV2)
        worker.device = "cpu"
        worker._draft_is_moe = True
        worker._compact_attention_dp = True
        worker._draft_requires_dp_sync = True
        worker.draft_parallel_layout = SimpleNamespace(local_dp=False)
        worker._draft_context = _fake_draft_ctx
        worker._observers = SimpleNamespace(note_idle_decode_step=lambda: None)
        worker._verify_planner = SimpleNamespace(
            note_non_decode_step=lambda: events.append("note_non_decode")
        )
        worker._proposer = SimpleNamespace(
            run_idle_participation=lambda b: events.append(
                ("idle_draft", list(b.global_num_tokens))
            )
        )
        worker._verify_executor = SimpleNamespace(
            run_idle_participation=lambda *, batch, idle_layout: events.append(
                ("idle_verify", list(batch.global_num_tokens), idle_layout)
            )
        )
        worker._decode_idle_result = lambda *, on_publish: "idle_done"

        # Small prefill [32, 4, 0] with width=5 -> draft=[0, 20, 0], target=[32, 20, 0]
        plan = DPSpecPrefillCoordinationPlan.for_dspark(
            [32, 4, 0], [1, 4, 0], [1, 0, 0], 5, 5
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.IDLE,
            spec_info=_make_draft_input(bonus_tokens=torch.empty(0, dtype=torch.int64)),
            global_num_tokens=[32, 4, 0],
            global_num_tokens_for_logprob=[1, 4, 0],
            global_spec_verify_tier_num_tokens=[0, 16, 0],
        )
        with get_parallel().override(attn_dp_enabled=True, attn_dp_rank=2):
            res = worker._forward_decode(
                batch, on_publish=None, coordination_plan=plan
            )

        self.assertEqual(res, "idle_done")
        self.assertEqual(
            events,
            [
                "note_non_decode",
                "enter_draft_ctx",
                ("idle_draft", [0, 20, 0]),
                "exit_draft_ctx",
                ("idle_verify", [32, 20, 0], None),
            ],
        )

    def test_coordinated_active_decode_skips_compact_and_protects_sps_cost_model(self):
        """Active DECODE rank in a small-prefill [32, 4, 0] coordinated step must NOT
        trim via compact schedule_layout (which would mismatch target [32, 20, 0])
        and must notify planner.note_non_decode_step() so prefill latency does not
        poison OnlineSpsCostModel."""
        bs, width, vocab = 4, 5, 32
        plan = DPSpecPrefillCoordinationPlan.for_dspark(
            [32, bs, 0], [1, bs, 0], [1, 0, 0], width, width
        )
        worker = DSparkWorkerV2.__new__(DSparkWorkerV2)
        worker.device = "cpu"
        worker.gamma = width - 1
        worker.verify_num_draft_tokens = width
        worker._draft_is_moe = True
        worker._compact_attention_dp = True
        worker._draft_requires_dp_sync = True
        worker.draft_parallel_layout = SimpleNamespace(local_dp=False)
        worker._draft_context = contextlib.nullcontext
        worker._prepare_inputs_once = False
        worker._verify_inputs_ready = None
        worker._sim_draw_ahead = False
        worker._simulate_acc_len = 0.0
        worker._simulate_acc_greedy = False
        worker._deferred_draft_kv = None
        worker._sampling_accept_graph = None
        worker._need_mamba_verify_commit = False
        worker._verify_epilogue = None
        worker._simulated_num_correct_drafts = None
        worker._block_pos_offsets = torch.arange(width, dtype=torch.int64)

        planner_calls = []
        worker._verify_planner = SimpleNamespace(
            mode_value="compact",
            is_compact_mode=True,
            observe_decode_step=MagicMock(
                side_effect=AssertionError("must not observe coordinated prefill latency")
            ),
            note_non_decode_step=lambda: planner_calls.append("note_non_decode"),
            schedule_layout=MagicMock(
                side_effect=AssertionError("must not run compact layout when coordinated")
            ),
            plan_verify_window=MagicMock(
                return_value=SimpleNamespace(
                    positions_2d=torch.zeros(bs, width, dtype=torch.int64),
                    verify_cache_loc=torch.zeros(bs * width, dtype=torch.int64),
                    verify_cache_loc_2d=torch.zeros(bs, width, dtype=torch.int64),
                    iteration_ids=None,
                )
            ),
            dp_verify_tier_num_tokens=lambda batch: None,
        )
        worker._observers = SimpleNamespace(
            begin_step=lambda: None,
            segment=lambda _seg: contextlib.nullcontext(),
            observe_verify_step=lambda **kwargs: None,
        )
        draft_tokens = torch.ones((bs, width - 1), dtype=torch.int64)
        draft_block = SimpleNamespace(
            draft_tokens=draft_tokens, greedy_mask=torch.ones(bs, dtype=torch.bool)
        )
        proposal = SimpleNamespace(
            draft_block=draft_block,
            draft_block_ids=torch.zeros((bs, width), dtype=torch.int64),
            verify_ids=None,
            folded=False,
            confidence=None,
            confidence_raw=None,
            acceptance_features=None,
        )
        propose_seen = {}

        def _fake_propose(**kwargs):
            propose_seen["draft_global_num_tokens"] = list(
                kwargs["batch"].global_num_tokens
            )
            return proposal

        worker._proposer = SimpleNamespace(
            draft_block_ids_view=lambda **kwargs: None,
            propose=_fake_propose,
        )

        verify_seen = {}
        fake_logits = torch.zeros(bs * width, vocab)

        def _fake_run_non_compact(*, batch, draft_input, verify_ids_2d, verify_window):
            verify_seen["target_global_num_tokens"] = list(batch.global_num_tokens)
            verify_seen["verify_rows"] = verify_ids_2d.numel()
            return SimpleNamespace(
                logits_output=SimpleNamespace(
                    next_token_logits=fake_logits, hidden_states=torch.zeros(bs * width, 4)
                ),
                can_run_cuda_graph=False,
            )

        fake_accept = SimpleNamespace(
            num_correct_drafts=torch.ones(bs, dtype=torch.int64),
            bonus_tokens=torch.full((bs,), 7, dtype=torch.int64),
            cap_trim_lens=torch.zeros(bs, dtype=torch.int32),
            accept_lens=torch.full((bs,), 2, dtype=torch.int32),
            new_seq_lens=torch.full((bs,), 12, dtype=torch.int64),
            tokens=torch.zeros(bs, width, dtype=torch.int64),
        )
        worker._verify_executor = SimpleNamespace(
            verify_epilogue=None,
            begin_simulated_step=lambda: None,
            run_compact=MagicMock(
                side_effect=AssertionError("must not call run_compact when coordinated")
            ),
            run_non_compact=_fake_run_non_compact,
            accept_and_finalize=lambda **kwargs: fake_accept,
            commit_hidden=lambda **kwargs: None,
        )
        fake_verify_pipe = SimpleNamespace(
            needs_host_tree=False,
            adjust=lambda lo, **kw: (lo.next_token_logits, None),
            commit=lambda acc, **kw: acc,
        )
        engram_updates = []
        worker.model_runner = SimpleNamespace(
            ngram_embedding_manager=SimpleNamespace(
                update_after_verify=lambda **kw: engram_updates.append(kw)
            )
        )
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                model=SimpleNamespace(capture_dspark_verify_anchors=None),
                sampling_pipeline=SimpleNamespace(
                    bind_verify=lambda *a, **kw: fake_verify_pipe
                ),
            ),
            sampling_barrier=None,
        )

        draft_input = _make_draft_input(
            bonus_tokens=torch.arange(bs, dtype=torch.int64),
            verify_token_budget=None,
        )
        sampling_info = SimpleNamespace(
            facts=SimpleNamespace(
                all_greedy=True,
                edits_logits=False,
                needs_sampling_mask=False,
            ),
            has_grammar=False,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            spec_info=draft_input,
            seq_lens=torch.full((bs,), 10, dtype=torch.int64),
            seq_lens_cpu=None,
            req_pool_indices=torch.arange(1, bs + 1, dtype=torch.int64),
            reqs=[SimpleNamespace() for _ in range(bs)],
            sampling_info=sampling_info,
            global_num_tokens=[32, bs, 0],
            global_num_tokens_for_logprob=[1, bs, 0],
            global_spec_verify_tier_num_tokens=None,
            spec_verify_tier_num_tokens=0,
            hisparse_coordinator=None,
            forward_iter=1,
            dp_spec_prefill_coordination_applied=False,
        )

        fake_window = SimpleNamespace(
            positions_2d=torch.zeros(bs, width, dtype=torch.int64),
            verify_cache_loc=torch.zeros(bs * width, dtype=torch.int64),
            verify_cache_loc_2d=torch.zeros(bs, width, dtype=torch.int64),
            iteration_ids=None,
        )
        with (
            get_parallel().override(attn_dp_enabled=True, attn_dp_rank=1),
            patch.object(
                dspark_worker_v2, "alloc_verify_window", return_value=fake_window
            ),
            patch.object(
                dspark_worker_v2.SpeculativeSamplingMaskCapture,
                "from_logits",
                return_value=None,
            ),
            patch.object(
                torch,
                "get_device_module",
                return_value=SimpleNamespace(current_stream=lambda: None),
            ),
            patch.object(torch.Tensor, "record_stream", lambda self, s: None),
        ):
            out = worker._forward_decode(
                batch, on_publish=None, coordination_plan=plan
            )

        self.assertEqual(planner_calls, ["note_non_decode"])
        self.assertEqual(propose_seen["draft_global_num_tokens"], [0, bs * width, 0])
        self.assertEqual(verify_seen["target_global_num_tokens"], [32, bs * width, 0])
        self.assertEqual(verify_seen["verify_rows"], bs * width)
        self.assertEqual(len(engram_updates), 1)
        self.assertFalse(out.can_run_cuda_graph)


class TestFoldedVerifyTierPlanner(CustomTestCase):
    def _make_planner(self, *, carry_steps: int = 0) -> DSparkVerifyPlanner:
        planner = DSparkVerifyPlanner.__new__(DSparkVerifyPlanner)
        planner._dp_tier_gather_enabled = True
        planner._dp_tier_shm = None
        planner._ragged_verify_mode = RaggedVerifyMode.COMPACT
        planner.verify_num_draft_tokens = 5
        planner._schedule_cfg = SimpleNamespace(min_verify_len=1)
        planner._budget_planner = SimpleNamespace(
            carry_steps=carry_steps,
            note_non_decode_step=MagicMock(),
        )
        planner.plans_verify_budget = MagicMock(return_value=True)
        planner._budget_from_resolved = MagicMock(return_value=5)
        planner._maybe_gather_dp_verify_tier = MagicMock()
        return planner

    def test_can_fold_only_when_carry_steps_zero_and_skips_second_barrier(self):
        planner = self._make_planner(carry_steps=0)
        self.assertTrue(planner.can_fold_dp_verify_tier_into_mlp_sync())
        self.assertIsNotNone(planner.confidence_budget_tier_provider())

        # Carry steps > 0 disables folding safely
        planner_carry = self._make_planner(carry_steps=2)
        self.assertFalse(planner_carry.can_fold_dp_verify_tier_into_mlp_sync())
        self.assertIsNone(planner_carry.confidence_budget_tier_provider())

        fake_fmap = SimpleNamespace(resolve_confidence_cpu=lambda b: "resolved_conf")

        # Local tier preparation returns 0 for None/idle/extend, local tier for decode
        self.assertEqual(planner.prepare_local_verify_tier(None, fake_fmap), 0)
        idle_b = SimpleNamespace(
            forward_mode=ForwardMode.IDLE, spec_info=None, batch_size=lambda: 0
        )
        self.assertEqual(planner.prepare_local_verify_tier(idle_b, fake_fmap), 0)
        ext_b = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, spec_info=None, batch_size=lambda: 8
        )
        self.assertEqual(planner.prepare_local_verify_tier(ext_b, fake_fmap), 0)

        decode_b = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            is_extend_in_batch=False,
            batch_size=lambda: 2,
            req_pool_indices_cpu=torch.tensor([1, 2], dtype=torch.int64),
            spec_info=_make_draft_input(
                bonus_tokens=torch.tensor([1, 2]),
                verify_token_budget=None,
            ),
            spec_verify_tier_num_tokens=0,
            global_spec_verify_tier_num_tokens=None,
            _dspark_verify_tier_folded=False,
        )
        local_tier = planner.prepare_local_verify_tier(decode_b, fake_fmap)
        self.assertEqual(local_tier, 7)  # sum([3, 4])
        self.assertEqual(decode_b.spec_verify_tier_num_tokens, 7)
        self.assertIsNotNone(decode_b.spec_info.verify_token_budget)

        # Simulate MLPSyncBatchInfo folding the tiers into the batch
        decode_b.global_spec_verify_tier_num_tokens = [7, 16, 0, 24]
        decode_b._dspark_verify_tier_folded = True
        planner.prepare_verify_budget(decode_b, fake_fmap)
        planner._maybe_gather_dp_verify_tier.assert_not_called()
        self.assertFalse(decode_b._dspark_verify_tier_folded)
        self.assertEqual(decode_b.global_spec_verify_tier_num_tokens, [7, 16, 0, 24])

    def test_prepare_verify_budget_clears_stale_budget_on_coordinated_extend(self):
        planner = self._make_planner(carry_steps=0)
        fake_fmap = SimpleNamespace(resolve_confidence_cpu=lambda b: None)
        decode_b = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            is_extend_in_batch=True,
            batch_size=lambda: 2,
            spec_info=_make_draft_input(
                bonus_tokens=torch.tensor([1, 2]),
                verify_token_budget=torch.tensor([2, 2]),
            ),
            spec_verify_tier_num_tokens=24,
            global_spec_verify_tier_num_tokens=[0, 24],
            _dspark_verify_tier_folded=True,
        )
        planner.prepare_verify_budget(decode_b, fake_fmap)
        self.assertIsNone(decode_b.spec_info.verify_token_budget)
        self.assertEqual(decode_b.spec_verify_tier_num_tokens, 0)
        self.assertIsNone(decode_b.global_spec_verify_tier_num_tokens)
        self.assertFalse(decode_b._dspark_verify_tier_folded)
        planner._budget_planner.note_non_decode_step.assert_called_once()
        planner._maybe_gather_dp_verify_tier.assert_not_called()


class TestGraphGridDraftForkAndCompactEpilogue(CustomTestCase):
    def test_dense_spec_decode_graph_bs_flag_closes_34_36_38_hole(self):
        spec_args = SimpleNamespace(
            disable_cuda_graph_padding=False,
            speculative_algorithm="DSPARK",
        )
        with envs.SGLANG_OPT_SM120_DENSE_SPEC_DECODE_GRAPH_BS.override(False):
            default_grid = generate_decode_cuda_graph_batch_sizes(spec_args, max_bs=64)
            for b in (34, 36, 38):
                self.assertNotIn(b, default_grid)
            self.assertIn(32, default_grid)
            self.assertIn(40, default_grid)

        with envs.SGLANG_OPT_SM120_DENSE_SPEC_DECODE_GRAPH_BS.override(True):
            dense_grid = generate_decode_cuda_graph_batch_sizes(spec_args, max_bs=64)
            for b in (34, 36, 38):
                self.assertIn(b, dense_grid)
            capped_grid = generate_decode_cuda_graph_batch_sizes(spec_args, max_bs=36)
            self.assertIn(34, capped_grid)
            self.assertIn(36, capped_grid)
            self.assertNotIn(38, capped_grid)

    def test_draft_prep_fork_allowed_for_pure_dp_tp1_blocked_for_dp_tp2(self):
        runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
        runner.model_runner = SimpleNamespace(
            is_draft_worker=True,
            spec_algorithm=SimpleNamespace(is_dspark=lambda: True),
            lora_manager=None,
        )
        runner.capture_forward_mode = ForwardMode.TARGET_VERIFY
        runner.attn_backend = DeepseekV4AttnBackend.__new__(DeepseekV4AttnBackend)
        runner.device_module = torch.cuda
        runner.enable_torch_compile = False
        runner.enable_two_batch_overlap = False

        with (
            patch(
                "sglang.srt.layers.attention.dsv4.unified_kv_gate.is_unified_kv_triton",
                return_value=False,
            ),
            patch(
                "sglang.srt.model_executor.runner.decode_cuda_graph_runner.get_exec",
                return_value=SimpleNamespace(
                    graph=SimpleNamespace(debug_cuda_graph=False)
                ),
            ),
        ):
            with envs.SGLANG_OPT_DSV41_DSPARK_DRAFT_PREP_FORK.override(True):
                with get_parallel().override(attn_dp_enabled=True, attn_tp_size=1):
                    self.assertTrue(runner._forks_draft_metadata_prep())
                with get_parallel().override(attn_dp_enabled=True, attn_tp_size=2):
                    self.assertFalse(runner._forks_draft_metadata_prep())
                with get_parallel().override(attn_dp_enabled=False, attn_tp_size=8):
                    self.assertTrue(runner._forks_draft_metadata_prep())

            with envs.SGLANG_OPT_DSV41_DSPARK_DRAFT_PREP_FORK.override(False):
                with get_parallel().override(attn_dp_enabled=True, attn_tp_size=1):
                    self.assertFalse(runner._forks_draft_metadata_prep())

    def test_compact_accept_tail_torch_matches_separate_ops_bit_for_bit(self):
        bs, stride, vocab = 5, 5, 64
        gamma = stride - 1
        g = torch.Generator().manual_seed(42)
        target = torch.randint(0, vocab, (bs, stride), generator=g)
        logits = torch.randn(bs * stride, vocab, generator=g)
        logits[torch.arange(bs * stride), target.reshape(-1)] += 100.0
        candidates = torch.empty(bs, stride, dtype=torch.int64)
        candidates[:, 0] = torch.randint(0, vocab, (bs,), generator=g)
        candidates[:, 1:] = target[:, :-1]
        for row, stop in enumerate([4, 3, 2, 0, 4]):
            if stop < gamma:
                candidates[row, 1 + stop] = (target[row, stop] + 1) % vocab
        draft_tokens = candidates[:, 1:].contiguous()
        seq_lens = torch.tensor([10, 20, 30, 40, 1], dtype=torch.int64)
        verify_lens = torch.tensor([stride, 2, 1, stride, 0], dtype=torch.int64)

        for sim in (None, torch.tensor([0]), torch.tensor([2])):
            for gate_val in (0, 1):
                with self.subTest(sim=sim, gate=gate_val):
                    with envs.SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH.override(True):
                        epi_ref = DsparkVerifyEpilogue(
                            max_bs=bs,
                            verify_num_draft_tokens=stride,
                            device="cpu",
                            tp_sync=_no_site_tp_sync(),
                            simulated_num_correct_drafts=sim,
                            fused_accept_tail=False,
                        )
                        epi_fused = DsparkVerifyEpilogue(
                            max_bs=bs,
                            verify_num_draft_tokens=stride,
                            device="cpu",
                            tp_sync=_no_site_tp_sync(),
                            simulated_num_correct_drafts=sim,
                            fused_accept_tail=True,
                        )
                    epi_ref.begin_step(verify_lens, armed=bool(gate_val))
                    epi_fused.begin_step(verify_lens, armed=bool(gate_val))

                    ref_accept_lens = epi_ref._accept(
                        candidates=candidates,
                        logits=logits,
                        draft_tokens=draft_tokens,
                        seq_lens=seq_lens,
                        cutoff_verify_lens=verify_lens,
                    )
                    ref_gated = (
                        torch.minimum(ref_accept_lens, verify_lens.to(torch.int32))
                        * epi_ref.inject_gate_buf
                    )

                    fused_gated = epi_fused._compact_accept_tail(
                        candidates=candidates,
                        logits=logits,
                        draft_tokens=draft_tokens,
                        seq_lens=seq_lens,
                        verify_lens=verify_lens,
                        gated=True,
                    )

                    ref_dict = msgspec.structs.asdict(epi_ref.read_accept(bs))
                    got_dict = msgspec.structs.asdict(epi_fused.read_accept(bs))
                    for field, ref_val in ref_dict.items():
                        self.assertTrue(
                            torch.equal(got_dict[field], ref_val),
                            f"mismatch on {field}: {got_dict[field]} vs {ref_val}",
                        )
                    self.assertTrue(
                        torch.equal(
                            epi_fused.read_block_accept_lens(bs),
                            epi_ref.read_block_accept_lens(bs),
                        )
                    )
                    self.assertTrue(torch.equal(fused_gated, ref_gated))
                    self.assertEqual(int(fused_gated[-1]), 0)
                    if gate_val == 0:
                        self.assertTrue(bool((fused_gated == 0).all()))

    def test_compact_epilogue_fused_tail_engram_and_future_relay(self):
        bs, stride, vocab, req_pool_size = 4, 5, 48, 12
        gamma = stride - 1
        g = torch.Generator().manual_seed(99)
        target_strided = torch.randint(0, vocab, (bs, stride), generator=g)
        verify_lens = torch.tensor([5, 2, 4, 0], dtype=torch.int64)
        total_compact = int(verify_lens.sum())

        candidates_full = torch.empty(bs, stride, dtype=torch.int64)
        candidates_full[:, 0] = torch.randint(0, vocab, (bs,), generator=g)
        candidates_full[:, 1:] = target_strided[:, :-1]
        candidates_full[2, 3] = (target_strided[2, 2] + 1) % vocab

        compact_ids_parts = []
        compact_logits_parts = []
        compact_hidden_parts = []
        for r in range(bs):
            vl = int(verify_lens[r])
            if vl == 0:
                continue
            compact_ids_parts.append(candidates_full[r, :vl])
            row_logits = torch.randn(vl, vocab, generator=g)
            row_logits[torch.arange(vl), target_strided[r, :vl]] += 100.0
            compact_logits_parts.append(row_logits)
            compact_hidden_parts.append(torch.randn(vl, 4, generator=g))
        compact_ids = torch.cat(compact_ids_parts, dim=0)
        compact_logits = torch.cat(compact_logits_parts, dim=0)
        compact_hidden = torch.cat(compact_hidden_parts, dim=0)
        assert compact_ids.numel() == total_compact

        seq_lens = torch.tensor([15, 25, 35, 1], dtype=torch.int64)
        req_pool_indices = torch.tensor([3, 7, 9, 0], dtype=torch.int64)
        base_history = torch.randint(
            0, vocab, (req_pool_size, 3), generator=g, dtype=torch.int64
        )
        fake_dev_mod = SimpleNamespace(is_current_stream_capturing=lambda: False)

        def _cpu_scatter_into(
            *, compact, verify_lens, out, stride, fill_value=0.0, point_mass_fill=False
        ):
            out.fill_(fill_value)
            if point_mass_fill and out.shape[1] > 0:
                out[:, 0] = 0.0
            offset = 0
            for r in range(verify_lens.shape[0]):
                vl = int(verify_lens[r])
                if vl > 0:
                    out[r * stride : r * stride + vl].copy_(
                        compact[offset : offset + vl]
                    )
                    offset += vl

        results = {}
        with (
            envs.SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH.override(True),
            patch.object(dspark_verify, "engram_commit_history", _engram_commit_reference),
            patch.object(
                dspark_verify, "scatter_compact_to_strided_into", _cpu_scatter_into
            ),
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.object(torch, "get_device_module", return_value=fake_dev_mod),
            patch.object(dspark_verify, "offer_future_relay_buffers") as mock_offer,
        ):
            for fused in (False, True):
                history = base_history.clone()
                ctx = CommitInjectCtx(
                    draft_model=object(),
                    block_pos_offsets=torch.arange(stride, dtype=torch.int64),
                    resolve_pool=lambda: object(),
                    resolve_req_to_token=lambda: torch.zeros(
                        req_pool_size, 8, dtype=torch.int64
                    ),
                    kv_injector=None,
                    resolve_engram_hasher=lambda h=history: SimpleNamespace(history=h),
                )
                epi = DsparkVerifyEpilogue(
                    max_bs=bs,
                    verify_num_draft_tokens=stride,
                    device="cpu",
                    tp_sync=_no_site_tp_sync(),
                    commit_ctx=ctx,
                    fused_accept_tail=fused,
                    post_fold=True,
                )
                epi.draft_tokens_buf[: bs * gamma].copy_(
                    candidates_full[:, 1:].reshape(-1)
                )
                epi.begin_step(verify_lens, armed=True)
                epi(
                    compact_logits=compact_logits,
                    compact_hidden=compact_hidden,
                    input_ids=compact_ids,
                    seq_lens=seq_lens,
                    req_pool_indices=req_pool_indices,
                    bs=bs,
                )
                results[fused] = (epi, history)

            self.assertEqual(mock_offer.call_count, 2)

        epi_ref, hist_ref = results[False]
        epi_fused, hist_fused = results[True]

        self.assertTrue(torch.equal(hist_fused, hist_ref))
        self.assertTrue(torch.equal(hist_fused[0], base_history[0]))
        for live_slot in (3, 7, 9):
            self.assertFalse(torch.equal(hist_fused[live_slot], base_history[live_slot]))

        relay = epi_fused.future_relay
        self.assertIsInstance(relay, FutureRelayBuffers)
        for i, live_slot in enumerate((3, 7, 9)):
            self.assertEqual(
                int(relay.new_seq_lens[live_slot]),
                int(epi_fused.new_seq_lens_buf[i]),
            )
            self.assertEqual(
                int(relay.output_tokens[live_slot]),
                int(epi_fused.bonus_buf[i]),
            )

        hist_closed = base_history.clone()
        epi_fused.commit_ctx = CommitInjectCtx(
            draft_model=object(),
            block_pos_offsets=torch.arange(stride, dtype=torch.int64),
            resolve_pool=lambda: object(),
            resolve_req_to_token=lambda: torch.zeros(
                req_pool_size, 8, dtype=torch.int64
            ),
            resolve_engram_hasher=lambda: SimpleNamespace(history=hist_closed),
        )
        with (
            patch.object(dspark_verify, "engram_commit_history", _engram_commit_reference),
            patch.object(
                dspark_verify, "scatter_compact_to_strided_into", _cpu_scatter_into
            ),
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.object(torch, "get_device_module", return_value=fake_dev_mod),
        ):
            epi_fused.begin_step(verify_lens, armed=False)
            epi_fused(
                compact_logits=compact_logits,
                compact_hidden=compact_hidden,
                input_ids=compact_ids,
                seq_lens=seq_lens,
                req_pool_indices=req_pool_indices,
                bs=bs,
            )
        self.assertTrue(torch.equal(hist_closed, base_history))

        worker = DSparkWorkerV2.__new__(DSparkWorkerV2)
        worker._verify_executor = SimpleNamespace(verify_epilogue=epi_fused)
        worker.num_relayed_in_graph_steps = 0
        self.assertIsNone(
            worker._future_relay_in_graph(run_compact=True, folded_accept=True)
        )
        relay.adopted = True
        self.assertIs(
            worker._future_relay_in_graph(run_compact=True, folded_accept=True),
            relay,
        )
        self.assertEqual(worker.num_relayed_in_graph_steps, 1)
        self.assertIsNone(
            worker._future_relay_in_graph(run_compact=True, folded_accept=False)
        )

    def test_dspark_boot_guard_allows_compact_coordination_only_with_moe_a2a_none(self):
        """speculative_hook._handle_dspark permits COMPACT + DP prefill coordination
        when moe_a2a_backend == 'none', while still requiring STATIC whenever
        moe_a2a_backend != 'none' and rejecting cap-accept."""
        from sglang.srt.arg_groups import speculative_hook

        def _make_args(moe_a2a_backend: str):
            return SimpleNamespace(
                device="cuda",
                speculative_dspark_lm_head_dtype=None,
                attn_dp_size=8,
                enable_dp_lm_head=True,
                moe_a2a_backend=moe_a2a_backend,
                speculative_moe_a2a_backend=None,
                attn_cp_size=1,
                pp_size=1,
                disaggregation_mode="null",
                speculative_draft_model_path="dummy_draft",
                speculative_num_steps=1,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=5,
                model_path="dummy_target",
                revision=None,
                download_dir=None,
            )

        fake_model_cfg = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLM"])
        )

        class _SentinelStop(BaseException):
            pass

        def _run_guard(*, moe_a2a_backend: str, coord: bool, mode: str):
            args = _make_args(moe_a2a_backend)
            with (
                envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.override(coord),
                envs.SGLANG_RAGGED_VERIFY_MODE.override(mode),
                patch.object(
                    speculative_hook, "model_config_of", return_value=fake_model_cfg
                ),
                patch.object(
                    speculative_hook,
                    "dspark_dp_a2a_backends",
                    return_value=("none", "megamoe"),
                ),
                patch.object(
                    speculative_hook,
                    "get_platform",
                    return_value=SimpleNamespace(is_sail=False, is_sm90=False),
                ),
                patch(
                    "sglang.srt.speculative.dspark_components.dspark_config.read_draft_checkpoint_config",
                    side_effect=_SentinelStop(),
                ),
            ):
                try:
                    speculative_hook._handle_dspark(args)
                except _SentinelStop:
                    return  # Passed all DP/ragged-mode boot guards cleanly.

        # Allowed: moe_a2a_backend == "none" + coordination with compact or static
        _run_guard(moe_a2a_backend="none", coord=True, mode="compact")
        _run_guard(moe_a2a_backend="none", coord=True, mode="static")

        # Rejected: cap-accept with coordination even when moe_a2a_backend == "none"
        with self.assertRaisesRegex(ValueError, "static or compact"):
            _run_guard(moe_a2a_backend="none", coord=True, mode="cap-accept")

        # Rejected: moe_a2a_backend != "none" requires static regardless of coord flag
        for coord in (False, True):
            with self.subTest(coord=coord):
                with self.assertRaisesRegex(ValueError, "SGLANG_RAGGED_VERIFY_MODE=static"):
                    _run_guard(moe_a2a_backend="megamoe", coord=coord, mode="compact")


if __name__ == "__main__":
    unittest.main()
