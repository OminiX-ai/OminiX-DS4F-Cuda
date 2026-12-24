"""CPU & static contract tests for Wave 5 SM120 FP8 block GEMV (opt/p5-gemv)."""

from __future__ import annotations

import ast
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import torch

    _HAS_TORCH = True
except ModuleNotFoundError:
    torch = None
    _HAS_TORCH = False

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PYTHON_ROOT = _REPO_ROOT / "python"
_QUANT_ROOT = _PYTHON_ROOT / "sglang/srt/layers/quantization"


class TestP5GemvStaticContracts(unittest.TestCase):
    """Pure-Python static/AST checks that run even in torch-less environments."""

    def test_owned_files_exist_and_parse(self):
        py_files = [
            _QUANT_ROOT / "sm120_fp8_block_gemv.py",
            _QUANT_ROOT / "fp8.py",
            _PYTHON_ROOT / "sglang/srt/models/deepseek_v2.py",
            _REPO_ROOT / "test/registered/unit/layers/verify_p5_gemv_gpu.py",
        ]
        for path in py_files:
            with self.subTest(path=str(path)):
                self.assertTrue(path.is_file(), f"Missing {path}")
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        csrc = _QUANT_ROOT / "sm120_fp8_block_gemv_csrc"
        for name in ("sm120_fp8_block_gemv.h", "sm120_fp8_block_gemv.cu", "binding.cpp"):
            p = csrc / name
            self.assertTrue(p.is_file(), f"Missing C++/CUDA source {p}")
            self.assertGreater(p.stat().st_size, 1000)

    def test_default_env_gates_are_off(self):
        src = (_QUANT_ROOT / "sm120_fp8_block_gemv.py").read_text(encoding="utf-8")
        self.assertIn('_env_bool("SGLANG_OPT_SM120_FP8_BLOCK_GEMV", False)', src)
        self.assertIn(
            '_env_bool("SGLANG_OPT_SM120_FP8_BLOCK_GEMV_FUSED_SWIGLU", False)', src
        )
        # Zero-copy (32, 32) guard present (no repeat_interleave(1) copy)
        self.assertIn("if bn == 32 and bk == 32:", src)
        self.assertIn("preallocate_split_state", src)

    def test_binding_has_capture_safe_split_state_and_slots(self):
        binding_src = (
            _QUANT_ROOT / "sm120_fp8_block_gemv_csrc/binding.cpp"
        ).read_text(encoding="utf-8")
        for token in (
            "preallocate_split_state",
            "split_state_info",
            "current_stream_slot",
            "max_split_slots",
            "cudaStreamGetCaptureInfo",
            "try_get_split_ptrs",
            "resolve_slot_locked",
            "retired_ws",
            "cudaStreamSynchronize",
            "c.gridk = 1;",
            'py::arg("slot") = -1',
            "x data_ptr must be 16-byte aligned",
            "w data_ptr must be ",
        ):
            self.assertIn(token, binding_src)

    def test_cuda_kernel_has_swiglu_limit_clamp(self):
        cu_src = (
            _QUANT_ROOT / "sm120_fp8_block_gemv_csrc/sm120_fp8_block_gemv.cu"
        ).read_text(encoding="utf-8")
        self.assertIn("g = fminf(g, limit);", cu_src)
        self.assertIn("u = fminf(fmaxf(u, -limit), limit);", cu_src)
        self.assertIn("silu_mul(v, acc[r + RT / 2][m][i], p.swiglu_limit)", cu_src)

    def test_zero_new_srt_environ_reads(self):
        """Ensure we do not touch srt/environ.py and only use local env helpers."""
        src = (_QUANT_ROOT / "sm120_fp8_block_gemv.py").read_text(encoding="utf-8")
        self.assertNotIn("from sglang.srt.environ", src)


@unittest.skipUnless(_HAS_TORCH, "PyTorch required for runtime CPU tests")
class TestP5GemvRuntimeCpu(unittest.TestCase):
    def test_defaults_and_disabled_context(self):
        from sglang.srt.layers.quantization import sm120_fp8_block_gemv as gemv

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_OPT_SM120_FP8_BLOCK_GEMV", None)
            os.environ.pop("SGLANG_OPT_SM120_FP8_BLOCK_GEMV_FUSED_SWIGLU", None)
            self.assertFalse(gemv.enabled())
            self.assertFalse(gemv.swiglu_enabled())

        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_OPT_SM120_FP8_BLOCK_GEMV": "1",
                "SGLANG_OPT_SM120_FP8_BLOCK_GEMV_FUSED_SWIGLU": "1",
            },
        ):
            self.assertTrue(gemv.enabled())
            self.assertTrue(gemv.swiglu_enabled())
            with gemv.disabled():
                self.assertFalse(gemv.enabled())
                self.assertFalse(gemv.swiglu_enabled())
            self.assertTrue(gemv.enabled())

    def test_per_shape_max_m_spec_parsing_and_clamping(self):
        from sglang.srt.layers.quantization import sm120_fp8_block_gemv as gemv

        gemv.parse_shape_caps.cache_clear()
        self.assertIsNone(gemv.parse_shape_caps("", 16))
        self.assertIsNone(gemv.parse_shape_caps("all", 16))

        caps = gemv.parse_shape_caps("32768:1280:16, 4608:5120:12, 1792:5120, 5120:15360:99", 8)
        self.assertEqual(
            caps,
            {
                (32768, 1280): 16,
                (4608, 5120): 12,
                (1792, 5120): 8,
                (5120, 15360): 64,  # clamped to _KERNEL_MAX_M=64
            },
        )
        with self.assertRaises(ValueError):
            gemv.parse_shape_caps("bad_spec", 16)

        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_OPT_SM120_FP8_BLOCK_GEMV_MAX_M": "16",
                "SGLANG_OPT_SM120_FP8_BLOCK_GEMV_SHAPES": "32768:1280:16,1792:5120:8",
            },
        ):
            self.assertEqual(gemv.shape_max_m(32768, 1280), 16)
            self.assertEqual(gemv.shape_max_m(1792, 5120), 8)
            self.assertEqual(gemv.shape_max_m(5120, 8192), 0)

    def test_prepare_zero_copy_for_32x32_and_expand_for_128x128(self):
        from sglang.srt.layers.quantization import sm120_fp8_block_gemv as gemv

        class _FakeCudaTensor:
            def __init__(self, inner: torch.Tensor):
                self._t = inner
                self.is_cuda = True
                self.device = SimpleNamespace(index=0)

            def __getattr__(self, name):
                return getattr(self._t, name)

            def data_ptr(self):
                return 0x1000  # 32-byte aligned

            def contiguous(self):
                return self

        # (32, 32): s32 MUST be the exact same tensor object (zero copy!)
        w = _FakeCudaTensor(torch.zeros((64, 128), dtype=torch.float8_e4m3fn))
        s_raw = torch.ones((2, 4), dtype=torch.float32)
        layer32 = SimpleNamespace(weight=w, weight_scale_inv=s_raw)
        with mock.patch.object(gemv, "_device_ok", return_value=True):
            res = gemv._prepare(layer32, (32, 32))
        self.assertIsNot(res, False)
        s32, exact = res
        self.assertIs(s32, s_raw)
        self.assertFalse(exact)

        # (128, 128): expands to ceil(N/32) x (K/32)
        w128 = _FakeCudaTensor(torch.zeros((160, 256), dtype=torch.float8_e4m3fn))
        s128 = torch.full((2, 2), 0.5, dtype=torch.float32)
        layer128 = SimpleNamespace(weight=w128, weight_scale_inv=s128)
        with mock.patch.object(gemv, "_device_ok", return_value=True):
            res128 = gemv._prepare(layer128, (128, 128))
        self.assertIsNot(res128, False)
        s32_128, exact128 = res128
        self.assertEqual(tuple(s32_128.shape), (5, 8))
        self.assertFalse(exact128)

    def test_maybe_apply_rejects_mxfp8_swizzled_and_uses_auto_stream_slot(self):
        from sglang.srt.layers.quantization import sm120_fp8_block_gemv as gemv
        from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput

        calls = []

        class _FakeMod:
            def preallocate_split_state(self, dev, ws_floats, slot):
                calls.append(("prealloc", dev, ws_floats, slot))

            def fp8_block_linear(
                self, x, w, s, act, limit, pdl, kw, gk, rt, lb, exact, path, xq, sx, slot
            ):
                calls.append(("linear", tuple(x.shape), act, limit, exact, path, slot))
                n_out = w.shape[0] // 2 if act else w.shape[0]
                return torch.zeros((x.shape[0], n_out), dtype=torch.bfloat16)

        w = torch.zeros((4608, 5120), dtype=torch.float8_e4m3fn)
        s = torch.ones((4608 // 32, 5120 // 32), dtype=torch.float32)
        layer = SimpleNamespace(
            weight=w,
            weight_scale_inv=s,
            bias=None,
            _sm120_fp8_block_gemv=(s, False),
            _sm120_fp8_block_gemv_checks=0,
        )
        # Pre-quantized Mxfp8SwizzledInput must fall through cleanly (return None)
        swiz = Mxfp8SwizzledInput(
            torch.zeros((8, 5120), dtype=torch.float8_e4m3fn),
            torch.full((128 * 160,), 127, dtype=torch.uint8),
        )
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_OPT_SM120_FP8_BLOCK_GEMV": "1",
                    "SGLANG_OPT_SM120_FP8_BLOCK_GEMV_FUSED_SWIGLU": "1",
                    "SGLANG_OPT_SM120_FP8_BLOCK_GEMV_MAX_M": "16",
                    "SGLANG_OPT_SM120_FP8_BLOCK_GEMV_SWIGLU_MAX_M": "16",
                },
            ),
            mock.patch.object(gemv, "_module", return_value=_FakeMod()),
            mock.patch.object(gemv, "_ensure_split_state", lambda d: calls.append(("ensure", d))),
            mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            self.assertIsNone(gemv.maybe_apply(layer, swiz, (32, 32), None))
            self.assertIsNone(
                gemv.maybe_apply_swiglu(layer, swiz, (32, 32), swiglu_limit=10.0)
            )
            x8 = torch.zeros((8, 5120), dtype=torch.bfloat16)
            y_lin = gemv.maybe_apply(layer, x8, (32, 32), None)
            self.assertEqual(tuple(y_lin.shape), (8, 4608))
            y_act = gemv.maybe_apply_swiglu(layer, x8, (32, 32), swiglu_limit=10.0)
            self.assertEqual(tuple(y_act.shape), (8, 2304))

        self.assertIn(("linear", (8, 5120), 0, 0.0, False, 1, -1), calls)
        self.assertIn(("linear", (8, 5120), 1, 10.0, False, 1, -1), calls)

    def test_deepseek_v2_mlp_swiglu_hook_respects_guards(self):
        from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
        from sglang.srt.models import deepseek_v2 as dsv2

        qm = object.__new__(Fp8LinearMethod)
        qm.block_quant = True
        qm.use_mxfp8 = False
        qm.use_marlin = False
        qm.weight_block_size = [32, 32]

        fake_mlp = SimpleNamespace(
            swiglu_limit=10.0,
            gate_up_proj=SimpleNamespace(
                quant_method=qm, gather_output=False, bias=None
            ),
        )
        x = torch.zeros((8, 5120), dtype=torch.bfloat16)

        # Default OFF -> returns None
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_OPT_SM120_FP8_BLOCK_GEMV_FUSED_SWIGLU", None)
            self.assertIsNone(dsv2.DeepseekV2MLP._sm120_gemv_gate_up_swiglu(fake_mlp, x))

        # Enabled + deterministic=True -> MUST decline
        with (
            mock.patch.dict(
                os.environ, {"SGLANG_OPT_SM120_FP8_BLOCK_GEMV_FUSED_SWIGLU": "1"}
            ),
            mock.patch.object(dsv2, "_is_cuda", True),
            mock.patch.object(dsv2, "get_forward", return_value=SimpleNamespace(sp_active=False)),
            mock.patch.object(
                dsv2, "get_lora", return_value=SimpleNamespace(enable_lora=False, lora_paths=None)
            ),
            mock.patch.object(
                dsv2,
                "get_exec",
                return_value=SimpleNamespace(
                    deterministic=SimpleNamespace(enable_deterministic_inference=True)
                ),
            ),
        ):
            self.assertIsNone(dsv2.DeepseekV2MLP._sm120_gemv_gate_up_swiglu(fake_mlp, x))


if __name__ == "__main__":
    unittest.main()
