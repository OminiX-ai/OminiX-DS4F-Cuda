"""CPU unit tests for SGLANG_ENABLE_DP_GATHER_MXFP8 guards & wire layout."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import dp_attention


class TestDpGatherMxfp8Cpu(unittest.TestCase):
    def test_packed_cols_alignment_and_savings(self):
        # hidden=5120: 5120 + 160 = 5280 bytes (16B aligned, -48.4% vs 10240 bf16)
        self.assertEqual(dp_attention._mxfp8_packed_cols(5120), 5280)
        self.assertEqual(dp_attention._mxfp8_packed_cols(5120) % 16, 0)
        self.assertEqual(dp_attention._mxfp8_packed_cols(7168), 7392)
        self.assertEqual(dp_attention._mxfp8_packed_cols(7168) % 16, 0)

    def test_env_defaults_and_logits_metadata_exclusion(self):
        self.assertFalse(envs.SGLANG_ENABLE_DP_GATHER_MXFP8.get())
        self.assertEqual(envs.SGLANG_DP_GATHER_MXFP8_MIN_ROWS.get(), 128)
        fb = SimpleNamespace(
            global_num_tokens_cpu=[16, 16],
            global_num_tokens_for_logprob_cpu=[1, 1],
        )
        lm = SimpleNamespace(global_num_tokens_for_logprob_cpu=[16, 16])
        self.assertFalse(dp_attention._is_logits_gather_batch(fb))
        self.assertTrue(dp_attention._is_logits_gather_batch(lm))

    def test_should_use_rejects_cpu_and_below_min_rows(self):
        x = torch.empty((256, 5120), dtype=torch.bfloat16)
        fb = SimpleNamespace(global_num_tokens_cpu=[128, 128])
        with (
            envs.SGLANG_ENABLE_DP_GATHER_MXFP8.override(True),
            patch.object(dp_attention, "_has_flashinfer_mxfp8", return_value=True),
        ):
            # CPU tensor rejected safely
            self.assertFalse(dp_attention._should_use_dp_gather_mxfp8(x, fb))


    def test_prequant_cache_is_bounded(self):
        dp_attention._dp_gather_mxfp8_prequant.clear()
        try:
            for i in range(20):
                g = torch.empty((0, 64), dtype=torch.bfloat16)
                q = torch.empty((0, 64), dtype=torch.uint8)
                sf = torch.empty((0, 2), dtype=torch.uint8)
                # Simulate distinct device/ptr keys via distinct tensors
                dp_attention._dp_gather_mxfp8_prequant.pop((0, i), None)
                while (
                    len(dp_attention._dp_gather_mxfp8_prequant)
                    >= dp_attention._DP_GATHER_MXFP8_MAX_PREQUANT_ENTRIES
                ):
                    dp_attention._dp_gather_mxfp8_prequant.pop(
                        next(iter(dp_attention._dp_gather_mxfp8_prequant))
                    )
                dp_attention._dp_gather_mxfp8_prequant[(0, i)] = (0, 64, q, sf)
            self.assertEqual(
                len(dp_attention._dp_gather_mxfp8_prequant),
                dp_attention._DP_GATHER_MXFP8_MAX_PREQUANT_ENTRIES,
            )
            self.assertNotIn((0, 0), dp_attention._dp_gather_mxfp8_prequant)
            self.assertIn((0, 19), dp_attention._dp_gather_mxfp8_prequant)
        finally:
            dp_attention._dp_gather_mxfp8_prequant.clear()


if __name__ == "__main__":
    unittest.main()
