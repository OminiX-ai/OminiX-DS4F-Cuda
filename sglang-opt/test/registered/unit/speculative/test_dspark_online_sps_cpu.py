"""CPU unit tests for SGLANG_DSPARK_ONLINE_SPS (OnlineSpsCostModel)."""

import unittest
import torch

from sglang.srt.environ import envs
from sglang.srt.speculative.dspark_components.dspark_planner import (
    DSparkScheduleConfig,
    DSparkVerifyPlanner,
    compute_verify_token_budget,
)
from sglang.srt.speculative.dspark_components.dspark_sps import (
    OnlineSpsCostModel,
    SpsCostTable,
    is_uninitialized_sps_table,
)


class TestOnlineSpsCostModel(unittest.TestCase):
    def test_env_default_off(self):
        self.assertFalse(envs.SGLANG_DSPARK_ONLINE_SPS.get())

    def test_cold_start_converges_and_rejects_outliers(self):
        model = OnlineSpsCostModel(min_samples=16)
        self.assertFalse(model.is_ready)
        self.assertFalse(is_uninitialized_sps_table(model))

        # True affine curve: t(m) = 20ms + 0.1ms * m
        for i in range(64):
            m = 64 if i % 2 == 0 else 256
            model.observe(batch_tokens=m, step_seconds=0.020 + 0.0001 * m)
        self.assertTrue(model.is_ready)
        self.assertAlmostEqual(model.step_time(64), 0.0264, delta=0.003)
        self.assertAlmostEqual(model.step_time(256), 0.0456, delta=0.003)

        # Spike outlier rejected
        before_rej = model.num_rejected_outliers
        self.assertFalse(model.observe(batch_tokens=128, step_seconds=0.5))
        self.assertEqual(model.num_rejected_outliers, before_rej + 1)

    def test_prior_seed_and_budget_selection(self):
        prior = SpsCostTable(
            sample_batch_tokens=[32, 64, 128, 256],
            sample_steps_per_sec=[40.0, 35.0, 28.0, 18.0],
            max_batch_tokens=512,
        )
        model = OnlineSpsCostModel.from_prior(prior)
        self.assertTrue(model.is_ready)
        # 8 reqs x 5 draft positions, decaying survival probs
        surv = torch.tensor([[0.9, 0.7, 0.4, 0.1, 0.02]] * 8, dtype=torch.float64)
        cfg = DSparkScheduleConfig(gamma=5)
        dec = compute_verify_token_budget(
            history_survival_probs=surv, sps_table=model, cfg=cfg
        )
        self.assertGreaterEqual(dec.budget, 0)
        self.assertLessEqual(dec.budget, 40)

    def test_planner_observe_decode_step_resets_on_non_decode(self):
        planner = DSparkVerifyPlanner.__new__(DSparkVerifyPlanner)
        planner._tp_rank = 0
        planner._online_sps = OnlineSpsCostModel(min_samples=4)
        planner._online_sps_last_ts = None
        planner._online_sps_last_tokens = None
        planner._budget_planner = None

        self.assertFalse(planner.observe_decode_step(verify_tokens=64, now=10.0))
        self.assertTrue(planner.observe_decode_step(verify_tokens=128, now=10.03))
        self.assertEqual(planner._online_sps.num_observations, 1)

        planner.note_non_decode_step()
        # First decode after prefill/idle must not observe the prefill gap
        self.assertFalse(planner.observe_decode_step(verify_tokens=64, now=12.5))
        self.assertEqual(planner._online_sps.num_observations, 1)


    def test_tp_synced_ranks_never_diverge_under_jitter_and_outliers(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from sglang.srt.speculative.dspark_components import dspark_planner

        shared_box = {}

        def make_planner(rank: int):
            p = DSparkVerifyPlanner.__new__(DSparkVerifyPlanner)
            p._tp_rank = rank
            p._online_sps = OnlineSpsCostModel(min_samples=4, tp_synced=True)
            p._online_sps_last_ts = None
            p._online_sps_last_tokens = None
            p._online_sps_step = 0
            p._online_sps_sync_interval = 4
            p._budget_planner = None
            return p

        p0, p1 = make_planner(0), make_planner(1)
        grp0 = SimpleNamespace(
            broadcast_object=lambda obj, src=0: shared_box.setdefault("v", obj)
        )

        def bcast0(obj, src=0):
            shared_box["v"] = obj
            return obj

        def bcast1(obj, src=0):
            return shared_box["v"]

        grp0 = SimpleNamespace(broadcast_object=bcast0)
        grp1 = SimpleNamespace(broadcast_object=bcast1)
        surv = torch.tensor([[0.9, 0.7, 0.4, 0.1, 0.02]] * 8, dtype=torch.float64)
        cfg = DSparkScheduleConfig(gamma=5)

        t0, t1 = 100.0, 200.0
        for step in range(20):
            toks = 64 if step % 2 == 0 else 192
            t0 += 0.020 + 0.0001 * toks
            # Rank 1 sees wildly different jitter + outlier spikes
            t1 += 0.45 if step % 3 == 0 else 0.005
            with patch.object(
                dspark_planner,
                "get_parallel",
                return_value=SimpleNamespace(attn_tp_size=2, attn_tp_rank=0, attn_tp_group=grp0),
            ):
                p0.observe_decode_step(verify_tokens=toks, now=t0)
            with patch.object(
                dspark_planner,
                "get_parallel",
                return_value=SimpleNamespace(attn_tp_size=2, attn_tp_rank=1, attn_tp_group=grp1),
            ):
                p1.observe_decode_step(verify_tokens=toks, now=t1)
            self.assertEqual(p0._online_sps.is_ready, p1._online_sps.is_ready)
            self.assertEqual(p0._online_sps.step_time(128), p1._online_sps.step_time(128))
            d0 = compute_verify_token_budget(
                history_survival_probs=surv, sps_table=p0._online_sps, cfg=cfg
            )
            d1 = compute_verify_token_budget(
                history_survival_probs=surv, sps_table=p1._online_sps, cfg=cfg
            )
            self.assertEqual(d0.budget, d1.budget)
        self.assertTrue(p0._online_sps.is_ready)
        self.assertTrue(p1._online_sps.is_ready)


    def test_tp_synced_ranks_never_diverge_under_jitter_and_outliers(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from sglang.srt.speculative.dspark_components import dspark_planner

        shared_box = {}

        def make_planner(rank: int):
            p = DSparkVerifyPlanner.__new__(DSparkVerifyPlanner)
            p._tp_rank = rank
            p._online_sps = OnlineSpsCostModel(min_samples=4, tp_synced=True)
            p._online_sps_last_ts = None
            p._online_sps_last_tokens = None
            p._online_sps_step = 0
            p._online_sps_sync_interval = 4
            p._budget_planner = None
            return p

        p0, p1 = make_planner(0), make_planner(1)
        grp0 = SimpleNamespace(
            broadcast_object=lambda obj, src=0: shared_box.setdefault("v", obj)
        )

        def bcast0(obj, src=0):
            shared_box["v"] = obj
            return obj

        def bcast1(obj, src=0):
            return shared_box["v"]

        grp0 = SimpleNamespace(broadcast_object=bcast0)
        grp1 = SimpleNamespace(broadcast_object=bcast1)
        surv = torch.tensor([[0.9, 0.7, 0.4, 0.1, 0.02]] * 8, dtype=torch.float64)
        cfg = DSparkScheduleConfig(gamma=5)

        t0, t1 = 100.0, 200.0
        for step in range(20):
            toks = 64 if step % 2 == 0 else 192
            t0 += 0.020 + 0.0001 * toks
            # Rank 1 sees wildly different jitter + outlier spikes
            t1 += 0.45 if step % 3 == 0 else 0.005
            with patch.object(
                dspark_planner,
                "get_parallel",
                return_value=SimpleNamespace(attn_tp_size=2, attn_tp_rank=0, attn_tp_group=grp0),
            ):
                p0.observe_decode_step(verify_tokens=toks, now=t0)
            with patch.object(
                dspark_planner,
                "get_parallel",
                return_value=SimpleNamespace(attn_tp_size=2, attn_tp_rank=1, attn_tp_group=grp1),
            ):
                p1.observe_decode_step(verify_tokens=toks, now=t1)
            self.assertEqual(p0._online_sps.is_ready, p1._online_sps.is_ready)
            self.assertEqual(p0._online_sps.step_time(128), p1._online_sps.step_time(128))
            d0 = compute_verify_token_budget(
                history_survival_probs=surv, sps_table=p0._online_sps, cfg=cfg
            )
            d1 = compute_verify_token_budget(
                history_survival_probs=surv, sps_table=p1._online_sps, cfg=cfg
            )
            self.assertEqual(d0.budget, d1.budget)
        self.assertTrue(p0._online_sps.is_ready)
        self.assertTrue(p1._online_sps.is_ready)


if __name__ == "__main__":
    unittest.main()
