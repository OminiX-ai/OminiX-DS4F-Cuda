"""CPU unit tests for RTX PRO 6000 Blackwell Max-Q -> Server Edition config fallback."""

import unittest
from unittest.mock import patch

from sglang.kernels.ops.gemm import fp8_kernel
from sglang.srt.environ import envs


class TestMaxQDeviceConfigFallback(unittest.TestCase):
    def tearDown(self):
        fp8_kernel.get_w8a8_block_fp8_configs.cache_clear()
        fp8_kernel.get_w8a8_channelwise_fp8_configs.cache_clear()

    def test_default_off_zero_baseline_drift(self):
        self.assertFalse(envs.SGLANG_ENABLE_MAXQ_SERVER_CONFIG_FALLBACK.get())
        fp8_kernel.get_w8a8_block_fp8_configs.cache_clear()
        with patch.object(
            fp8_kernel,
            "get_device_name",
            return_value="NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
        ):
            cfg = fp8_kernel.get_w8a8_block_fp8_configs(4096, 1280, 32, 32)
        self.assertIsNone(cfg)

    def test_maxq_finds_all_dsv41_server_edition_block32_configs_when_enabled(self):
        shapes = [
            (1152, 5120),
            (1792, 5120),
            (4096, 1280),
            (8192, 1280),
            (5120, 2048),
            (5120, 576),
            (25600, 6144),
        ]
        with envs.SGLANG_ENABLE_MAXQ_SERVER_CONFIG_FALLBACK.override(True):
            for n, k in shapes:
                fp8_kernel.get_w8a8_block_fp8_configs.cache_clear()
                with patch.object(
                    fp8_kernel,
                    "get_device_name",
                    return_value="NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
                ):
                    cfg = fp8_kernel.get_w8a8_block_fp8_configs(n, k, 32, 32)
                self.assertIsNotNone(cfg, f"Missing fallback config for N={n}, K={k}")
                self.assertGreater(len(cfg), 0)

    def test_unrelated_device_still_returns_none(self):
        fp8_kernel.get_w8a8_block_fp8_configs.cache_clear()
        with patch.object(
            fp8_kernel, "get_device_name", return_value="NVIDIA Unknown GPU"
        ):
            cfg = fp8_kernel.get_w8a8_block_fp8_configs(4096, 1280, 32, 32)
        self.assertIsNone(cfg)


if __name__ == "__main__":
    unittest.main()
