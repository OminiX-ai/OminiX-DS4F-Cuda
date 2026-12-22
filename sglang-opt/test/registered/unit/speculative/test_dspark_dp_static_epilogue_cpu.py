"""CPU unit tests for SGLANG_OPT_DSV41_DP_STATIC_EPILOGUE (B4)."""

import unittest
import torch

from sglang.srt.environ import envs
from sglang.srt.speculative.dspark_components import dspark_verify
from sglang.srt.speculative.dspark_components.dspark_deferred_draft_kv import (
    defer_context_kv_refusal,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync

STRIDE = 6


def _tp_sync():
    sync = SpecTpSync.__new__(SpecTpSync)
    sync._sites = frozenset()
    return sync


class TestDsparkDpStaticEpilogueCpu(unittest.TestCase):
    def test_env_default_and_deferred_kv_refusal(self):
        self.assertFalse(envs.SGLANG_OPT_DSV41_DP_STATIC_EPILOGUE.get())
        with envs.SGLANG_OPT_DSV41_DP_STATIC_EPILOGUE.override(True):
            self.assertTrue(envs.SGLANG_OPT_DSV41_DP_STATIC_EPILOGUE.get())
        refusal = defer_context_kv_refusal(
            static_verify=True,
            draft_is_moe=True,
            unified_kv=False,
            unified_memory=False,
            hicache=False,
            disaggregated=False,
            attn_dp=True,
        )
        self.assertIsNotNone(refusal)
        self.assertIn("attention DP", refusal)

    def test_find_static_io_shared_per_bucket_and_multivariant(self):
        epi = dspark_verify.DsparkVerifyEpilogue(
            max_bs=16,
            verify_num_draft_tokens=STRIDE,
            device="cpu",
            tp_sync=_tp_sync(),
        )
        shared_logits = torch.zeros(16 * STRIDE, 8)
        shared_hidden = torch.zeros(16 * STRIDE, 4)

        def _make_io(bs, logits, hidden):
            return dspark_verify.StaticVerifyIO(
                candidates=torch.zeros(bs, STRIDE, dtype=torch.int64),
                logits=logits,
                hidden=hidden,
                seq_lens=torch.ones(bs, dtype=torch.int64),
                req_pool_indices=torch.zeros(bs, dtype=torch.int64),
                out_cache_loc=torch.zeros(bs * STRIDE, dtype=torch.int64),
                positions=torch.zeros(bs * STRIDE, dtype=torch.int64),
            )

        io4 = _make_io(4, shared_logits[: 4 * STRIDE], shared_hidden[: 4 * STRIDE])
        io16 = _make_io(16, shared_logits[: 16 * STRIDE], shared_hidden[: 16 * STRIDE])
        epi.register_static_io(4, io4)
        epi.register_static_io(16, io16)

        hit = epi.find_static_io(
            min_bs=3,
            logits_ptr=shared_logits[: 3 * STRIDE].data_ptr(),
            hidden_ptr=shared_hidden[: 3 * STRIDE].data_ptr(),
        )
        self.assertIsNotNone(hit)
        self.assertEqual(hit[0], 4)
        self.assertIs(hit[1], io4)

        # Multi-variant distinct buffer at same bs=4
        alt_logits = torch.zeros(4 * STRIDE, 8)
        alt_hidden = torch.zeros(4 * STRIDE, 4)
        io4_alt = _make_io(4, alt_logits, alt_hidden)
        epi.register_static_io(4, io4_alt)

        hit_orig = epi.find_static_io(
            min_bs=2,
            logits_ptr=shared_logits[: 2 * STRIDE].data_ptr(),
            hidden_ptr=shared_hidden[: 2 * STRIDE].data_ptr(),
        )
        self.assertIsNotNone(hit_orig)
        self.assertIs(hit_orig[1], io4)

        hit_alt = epi.find_static_io(
            min_bs=2,
            logits_ptr=alt_logits[: 2 * STRIDE].data_ptr(),
            hidden_ptr=alt_hidden[: 2 * STRIDE].data_ptr(),
        )
        self.assertIsNotNone(hit_alt)
        self.assertIs(hit_alt[1], io4_alt)

        # Hidden pointer mismatch refuses match -> safe eager fallback
        wrong_hidden = torch.zeros(4 * STRIDE, 4)
        miss = epi.find_static_io(
            min_bs=2,
            logits_ptr=alt_logits[: 2 * STRIDE].data_ptr(),
            hidden_ptr=wrong_hidden.data_ptr(),
        )
        self.assertIsNone(miss)


if __name__ == "__main__":
    unittest.main()
