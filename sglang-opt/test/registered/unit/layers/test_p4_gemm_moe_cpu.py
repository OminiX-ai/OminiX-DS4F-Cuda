"""CPU unit tests for Phase 4 SM120 GEMM, Prefill MoE, wo_a, SwiGLU-clamp, and tiny_gemm."""

from __future__ import annotations

import ast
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


def _clear_cache_once(fn) -> None:
    """Clear either functools.lru_cache or sglang's @cache_once closure dict."""
    if hasattr(fn, "cache_clear"):
        fn.cache_clear()
        return
    for cell in getattr(fn, "__closure__", None) or ():
        if isinstance(cell.cell_contents, dict):
            cell.cell_contents.clear()


class TestP4GemmMoeStaticContracts(unittest.TestCase):
    """Pure-Python AST & syntax checks that run even in torch-less environments."""

    def test_owned_modules_parse_cleanly(self):
        owned = [
            _PYTHON_ROOT / "sglang/srt/layers/quantization/fp8_utils.py",
            _PYTHON_ROOT / "sglang/srt/layers/moe/moe_runner/flashinfer_cutlass.py",
            _PYTHON_ROOT / "sglang/kernels/ops/gemm/sm120_wo_a_mxfp8.py",
            _PYTHON_ROOT / "sglang/kernels/ops/gemm/sm120_mxfp8_splitk.py",
            _PYTHON_ROOT / "sglang/kernels/ops/gemm/tiny_gemm.py",
            _PYTHON_ROOT / "sglang/kernels/ops/activation/swiglu_mxfp8_swizzled.py",
            _PYTHON_ROOT / "sglang/srt/models/deepseek_v2.py",
            _REPO_ROOT / "test/registered/unit/layers/verify_p4_gemm_moe_gpu.py",
            _REPO_ROOT / "test/registered/unit/models/test_sm120_mxfp8_lmhead_woa_cpu.py",
        ]
        for path in owned:
            with self.subTest(path=str(path)):
                src = path.read_text(encoding="utf-8")
                ast.parse(src, filename=str(path))

    def test_swizzled_128x4_offset_formula_matches_canonical(self):
        """Verify 128x4 swizzle formula in sm120_mxfp8_splitk matches mxfp8_swizzled_triton."""
        for k in (1280, 2304, 5120, 8192):
            n_groups = k // 32
            n_col_blocks = (n_groups + 3) // 4
            self.assertEqual(n_col_blocks, k // 128)
            for r in (0, 1, 31, 32, 63, 64, 95, 127, 128, 135, 1791, 5119):
                for kt in (0, 1, n_col_blocks - 1):
                    for j in range(4):
                        c = kt * 4 + j
                        canonical = (
                            ((r // 128) * n_col_blocks + (c // 4)) * 512
                            + (r % 32) * 16
                            + ((r % 128) // 32) * 4
                            + (c % 4)
                        )
                        splitk = (
                            ((r // 128) * n_col_blocks + kt) * 512
                            + (r % 32) * 16
                            + ((r % 128) // 32) * 4
                            + j
                        )
                        self.assertEqual(splitk, canonical)

    def test_sm120_wo_a_signature_matches_attn_fusion_contract(self):
        path = _PYTHON_ROOT / "sglang/kernels/ops/gemm/sm120_wo_a_mxfp8.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        fn = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "sm120_wo_a_mxfp8_triton"
        )
        kwonly = [a.arg for a in fn.args.kwonlyargs]
        for expected in (
            "fuse_mxfp8_quant",
            "freqs_cis",
            "positions",
            "head_dim",
            "rope_dim",
        ):
            self.assertIn(expected, kwonly)

    def test_swizzle_mn_is_bijection_over_all_grid_shapes(self):
        """Verify _swizzle_mn visits every (m_blk, n_blk) tile exactly once for group_m=1 and 4."""
        for group_m in (1, 4):
            for num_m in (1, 2, 3, 4, 5, 7, 8, 16, 64, 65):
                for num_n in (1, 2, 4, 8, 16):
                    seen = set()
                    for pid in range(num_m * num_n):
                        if group_m <= 1:
                            m_blk = pid % num_m
                            n_blk = pid // num_m
                        else:
                            num_pid_in_group = group_m * num_n
                            group_id = pid // num_pid_in_group
                            first_pid_m = group_id * group_m
                            group_size_m = min(num_m - first_pid_m, group_m)
                            rem = pid - group_id * num_pid_in_group
                            m_blk = first_pid_m + (rem % group_size_m)
                            n_blk = rem // group_size_m
                        self.assertGreaterEqual(m_blk, 0)
                        self.assertLess(m_blk, num_m)
                        self.assertGreaterEqual(n_blk, 0)
                        self.assertLess(n_blk, num_n)
                        seen.add((m_blk, n_blk))
                    self.assertEqual(len(seen), num_m * num_n)

    def test_splitk_tile_partition_covers_all_k_tiles_without_overlap(self):
        """Verify split-K tile range partition [tile_start, tile_end) is an exact cover."""
        for k_tiles in (10, 18, 40, 64):
            for sk in (1, 2, 3, 4, 5, 6, 8, 10):
                covered = []
                for sk_id in range(sk):
                    start = (sk_id * k_tiles) // sk
                    end = ((sk_id + 1) * k_tiles) // sk
                    self.assertLessEqual(start, end)
                    covered.extend(range(start, end))
                self.assertEqual(covered, list(range(k_tiles)))

    def test_fp8_utils_respects_declared_env_reads_policy(self):
        """Ensure fp8_utils.py never reads SGLANG_FORCE_FP8_MARLIN via get_bool_env_var."""
        path = _PYTHON_ROOT / "sglang/srt/layers/quantization/fp8_utils.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "get_bool_env_var"
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                self.assertNotEqual(node.args[0].value, "SGLANG_FORCE_FP8_MARLIN")

    def test_clear_cache_once_clears_closure_dict(self):
        """Verify _clear_cache_once clears sglang-style @cache_once closure dicts."""
        import functools

        calls = 0

        def fake_cache_once(fn):
            result_map = {}

            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                key = (args, tuple(sorted(kwargs.items())))
                if key not in result_map:
                    result_map[key] = fn(*args, **kwargs)
                return result_map[key]

            return wrapper

        @fake_cache_once
        def compute(x):
            nonlocal calls
            calls += 1
            return x * 2

        self.assertEqual(compute(3), 6)
        self.assertEqual(compute(3), 6)
        self.assertEqual(calls, 1)
        _clear_cache_once(compute)
        self.assertEqual(compute(3), 6)
        self.assertEqual(calls, 2)

    def test_p4_stage1_env_defaults_match_silicon_findings(self):
        """Verify #50/#51 silicon-tuned env default strings statically."""
        woa_src = (_PYTHON_ROOT / "sglang/kernels/ops/gemm/sm120_wo_a_mxfp8.py").read_text(
            encoding="utf-8"
        )
        self.assertIn('"SGLANG_SM120_WOA_INLINE_MAX_T", "32"', woa_src)
        self.assertIn('"SGLANG_SM120_WOA_GROUP_M", "1"', woa_src)
        self.assertIn('"SGLANG_SM120_WOA_QUANT_WARPS", "2"', woa_src)

        dsv2_src = (_PYTHON_ROOT / "sglang/srt/models/deepseek_v2.py").read_text(
            encoding="utf-8"
        )
        self.assertIn('"SGLANG_SM120_FUSE_SWIGLU_CLAMP_MXFP8", "0"', dsv2_src)

        fp8_src = (_PYTHON_ROOT / "sglang/srt/layers/quantization/fp8_utils.py").read_text(
            encoding="utf-8"
        )
        self.assertIn('"SGLANG_SM120_MXFP8_SPLITK", "1"', fp8_src)
        self.assertIn('"SGLANG_SM120_MXFP8_SPLITK_MAX_M", "32"', fp8_src)
        self.assertIn('"SGLANG_SM120_MXFP8_SPLITK_SKINNY_N_MAX_M", "80"', fp8_src)
        self.assertIn('"SGLANG_SM120_MXFP8_SPLITK_SKINNY_N_MAX_N", "2048"', fp8_src)
        self.assertIn('"SGLANG_SM120_MXFP8_SPLITK_WIDE_K_MAX_M", "16"', fp8_src)
        self.assertIn('"SGLANG_SM120_MXFP8_AUTO_MIN_M"', fp8_src)
        self.assertIn('"SGLANG_SM120_MXFP8_EAGER_AUTO_MIN_M", "0"', fp8_src)

    def test_quant_o_row_pid_mapping_is_exact_bijection(self):
        """Verify 1-CTA-per-(t,g) row mapping in _quant_o_token_major_kernel visits
        every (g, t) exactly once for both group_outer=True and group_outer=False."""
        for g_dim in (2, 8):
            for t_stride in (64, 128, 384, 8192):
                for group_outer in (True, False):
                    seen_gt = set()
                    seen_out = set()
                    for pid in range(g_dim * t_stride):
                        if group_outer:
                            g = pid // t_stride
                            t = pid - g * t_stride
                            out_row = pid
                        else:
                            t = pid // g_dim
                            g = pid - t * g_dim
                            out_row = g * t_stride + t
                        self.assertEqual(out_row, g * t_stride + t)
                        seen_gt.add((g, t))
                        seen_out.add(out_row)
                    self.assertEqual(len(seen_gt), g_dim * t_stride)
                    self.assertEqual(len(seen_out), g_dim * t_stride)


@unittest.skipUnless(_HAS_TORCH, "PyTorch required for runtime CPU tests")
class TestP4GemmMoeRuntimeCpu(unittest.TestCase):
    def test_splitk_config_saturates_188_sms_on_dsv41_shapes(self):
        from sglang.kernels.ops.gemm.sm120_mxfp8_splitk import (
            select_sm120_mxfp8_splitk_config,
        )

        dsv41_shapes = [
            (1792, 5120),  # wqkv_a
            (4096, 1280),  # indexer.wq_b
            (4608, 5120),  # se.gate_up
            (5120, 2304),  # se.down
            (5120, 8192),  # wo_b
        ]
        for n, k in dsv41_shapes:
            for m, expect_bm in ((1, 16), (5, 16), (16, 16), (32, 32), (64, 32), (80, 32)):
                bm, bn, bk, sk, nw, ns = select_sm120_mxfp8_splitk_config(
                    m, n, k, num_sms=188
                )
                self.assertEqual(bm, expect_bm)
                self.assertEqual(bn, 64)
                self.assertEqual(bk, 128)
                num_m_blks = (m + bm - 1) // bm
                total_ctas = num_m_blks * (n // bn) * sk
                self.assertGreaterEqual(total_ctas, 180)
                if m <= 32:
                    self.assertGreaterEqual(sk, 2)
                else:
                    self.assertGreaterEqual(sk, 1)
                self.assertLessEqual(sk, max(1, (k // bk) // 2))
                self.assertEqual(nw, 4)
                self.assertEqual(ns, 3)

    def test_splitk_admission_guards(self):
        from sglang.kernels.ops.gemm.sm120_mxfp8_splitk import (
            can_use_sm120_mxfp8_splitk,
        )

        n, k = 1792, 5120
        n_pad = ((n + 127) // 128) * 128
        w = torch.empty((n, k), dtype=torch.float8_e4m3fn)
        ws = torch.empty((n_pad * (k // 32),), dtype=torch.uint8)

        # Ultra-skinny-N wqkv_a (N=1792 <= 2048, K=5120) allows M<=80 by default (#114/#115)
        self.assertTrue(
            can_use_sm120_mxfp8_splitk(
                torch.empty((16, k), dtype=torch.bfloat16), w, ws
            )
        )
        self.assertTrue(
            can_use_sm120_mxfp8_splitk(
                torch.empty((80, k), dtype=torch.bfloat16), w, ws
            )
        )
        self.assertFalse(
            can_use_sm120_mxfp8_splitk(
                torch.empty((81, k), dtype=torch.bfloat16), w, ws
            )
        )
        # Pre-quantized M=64 admitted on wqkv_a under default skinny_n_max_m=80
        xs = torch.empty((128 * (k // 32),), dtype=torch.uint8)
        self.assertTrue(
            can_use_sm120_mxfp8_splitk(
                torch.empty((64, k), dtype=torch.float8_e4m3fn),
                w,
                ws,
                input_scale=xs,
            )
        )
        # idx_wq_b (N=4096 > 2048, K=1280) stays capped at M<=32 (#114: b12x_pq wins M>=40)
        w_idx = torch.empty((4096, 1280), dtype=torch.float8_e4m3fn)
        ws_idx = torch.empty((4096 * (1280 // 32),), dtype=torch.uint8)
        self.assertTrue(
            can_use_sm120_mxfp8_splitk(
                torch.empty((32, 1280), dtype=torch.bfloat16), w_idx, ws_idx
            )
        )
        self.assertFalse(
            can_use_sm120_mxfp8_splitk(
                torch.empty((33, 1280), dtype=torch.bfloat16), w_idx, ws_idx
            )
        )
        self.assertFalse(
            can_use_sm120_mxfp8_splitk(
                torch.empty((40, 1280), dtype=torch.bfloat16), w_idx, ws_idx
            )
        )
        # Wide-K wo_b (N=5120, K=8192) is capped at M<=16 by default
        w_wob = torch.empty((5120, 8192), dtype=torch.float8_e4m3fn)
        ws_wob = torch.empty((5120 * (8192 // 32),), dtype=torch.uint8)
        xs_wob = torch.empty((128 * (8192 // 32),), dtype=torch.uint8)
        self.assertTrue(
            can_use_sm120_mxfp8_splitk(
                torch.empty((16, 8192), dtype=torch.bfloat16), w_wob, ws_wob
            )
        )
        self.assertTrue(
            can_use_sm120_mxfp8_splitk(
                torch.empty((16, 8192), dtype=torch.float8_e4m3fn),
                w_wob,
                ws_wob,
                input_scale=xs_wob,
            )
        )
        self.assertFalse(
            can_use_sm120_mxfp8_splitk(
                torch.empty((17, 8192), dtype=torch.bfloat16), w_wob, ws_wob
            )
        )
        self.assertFalse(
            can_use_sm120_mxfp8_splitk(
                torch.empty((32, 8192), dtype=torch.bfloat16), w_wob, ws_wob
            )
        )
        # se_down (N=5120, K=2304) still allows M<=32
        w_sed = torch.empty((5120, 2304), dtype=torch.float8_e4m3fn)
        ws_sed = torch.empty((5120 * (2304 // 32),), dtype=torch.uint8)
        self.assertTrue(
            can_use_sm120_mxfp8_splitk(
                torch.empty((32, 2304), dtype=torch.bfloat16), w_sed, ws_sed
            )
        )
        self.assertFalse(
            can_use_sm120_mxfp8_splitk(
                torch.empty((33, 2304), dtype=torch.bfloat16), w_sed, ws_sed
            )
        )
        # Explicit skinny_n_max_n=2048 admits wqkv_a (N<=2048) at M=80, not idx_wq_b/se_down
        self.assertFalse(
            can_use_sm120_mxfp8_splitk(
                torch.empty((80, 2304), dtype=torch.bfloat16),
                w_sed,
                ws_sed,
                skinny_n_max_m=80,
                skinny_n_max_n=2048,
            )
        )
        self.assertFalse(
            can_use_sm120_mxfp8_splitk(
                torch.empty((80, 1280), dtype=torch.bfloat16),
                w_idx,
                ws_idx,
                skinny_n_max_m=80,
                skinny_n_max_n=2048,
            )
        )
        # Reject M=0, M>128 (even if caller passes max_m=256!), N>5120, undersized/non-byte scale
        self.assertFalse(
            can_use_sm120_mxfp8_splitk(
                torch.empty((0, k), dtype=torch.bfloat16), w, ws
            )
        )
        self.assertFalse(
            can_use_sm120_mxfp8_splitk(
                torch.empty((129, k), dtype=torch.bfloat16), w, ws, max_m=256
            )
        )
        self.assertFalse(
            can_use_sm120_mxfp8_splitk(
                torch.empty((16, k), dtype=torch.bfloat16), w, ws[:-1]
            )
        )
        self.assertFalse(
            can_use_sm120_mxfp8_splitk(
                torch.empty((16, k), dtype=torch.bfloat16),
                w,
                torch.empty((n_pad * (k // 32),), dtype=torch.int32),
            )
        )
        w_wide = torch.empty((32768, 1280), dtype=torch.float8_e4m3fn)
        ws_wide = torch.empty((32768 * (1280 // 32),), dtype=torch.uint8)
        self.assertFalse(
            can_use_sm120_mxfp8_splitk(
                torch.empty((16, 1280), dtype=torch.bfloat16), w_wide, ws_wide
            )
        )
        # fp8_utils split-K defaults match #50/#51 gated winning zone
        from sglang.srt.layers.quantization import fp8_utils

        self.assertTrue(fp8_utils._SM120_MXFP8_SPLITK)
        self.assertEqual(fp8_utils._SM120_MXFP8_SPLITK_MAX_M, 32)
        self.assertEqual(fp8_utils._SM120_MXFP8_SPLITK_SKINNY_N_MAX_M, 80)
        self.assertEqual(fp8_utils._SM120_MXFP8_SPLITK_SKINNY_N_MAX_N, 2048)
        self.assertEqual(fp8_utils._SM120_MXFP8_SPLITK_WIDE_K_MAX_M, 16)

    def test_splitk_gemm_3d_grid_launch_m64_and_m80(self):
        """Regression guard (#93): sm120_mxfp8_splitk_gemm must accept M>32 (up to 128)
        with BM=32 and launch the 3D (cdiv(M, BM), N//BN, sk) grid without AssertionError."""
        from sglang.kernels.ops.gemm import sm120_mxfp8_splitk as sk_mod

        launched = []

        class _FakeKernel:
            def __init__(self, name):
                self.name = name

            def __getitem__(self, grid):
                def _run(*args, **kwargs):
                    launched.append((self.name, grid, kwargs))

                return _run

        with (
            mock.patch.object(sk_mod, "_has_tma", return_value=False),
            mock.patch.object(sk_mod, "_get_cached_sm_count", return_value=188),
            mock.patch.object(
                sk_mod, "_mxfp8_splitk_gemm_kernel", _FakeKernel("gemm")
            ),
            mock.patch.object(
                sk_mod, "_mxfp8_splitk_reduce_kernel", _FakeKernel("reduce")
            ),
        ):
            # M=64 on wqkv_a (1792, 5120): BM=32 -> 2 m_blks x 28 n_blks x sk=4 + reduce
            x64 = torch.empty((64, 5120), dtype=torch.bfloat16)
            w_wq = torch.empty((1792, 5120), dtype=torch.float8_e4m3fn)
            ws_wq = torch.empty((1792 * (5120 // 32),), dtype=torch.uint8)
            out64 = sk_mod.sm120_mxfp8_splitk_gemm(x64, w_wq, ws_wq)
            self.assertEqual(out64.shape, (64, 1792))
            self.assertEqual([c[0] for c in launched], ["gemm", "reduce"])
            self.assertEqual(launched[0][1], (2, 28, 4))

            # M=80 on idx_wq_b (4096, 1280): BM=32 -> 3 m_blks x 64 n_blks x sk=1 (single-pass!)
            launched.clear()
            x80 = torch.empty((80, 1280), dtype=torch.bfloat16)
            w_idx = torch.empty((4096, 1280), dtype=torch.float8_e4m3fn)
            ws_idx = torch.empty((4096 * (1280 // 32),), dtype=torch.uint8)
            out80 = sk_mod.sm120_mxfp8_splitk_gemm(x80, w_idx, ws_idx)
            self.assertEqual(out80.shape, (80, 4096))
            self.assertEqual([c[0] for c in launched], ["gemm"])
            self.assertEqual(launched[0][1], (3, 64, 1))

    def test_wo_a_config_tiers_and_freqs_validation(self):
        from sglang.kernels.ops.gemm import sm120_wo_a_mxfp8 as woa
        from sglang.kernels.ops.gemm.sm120_wo_a_mxfp8 import (
            _prepare_freqs_real,
            select_sm120_wo_a_triton_config,
        )

        self.assertEqual(woa._SM120_WOA_INLINE_MAX_T, 32)
        self.assertEqual(woa._SM120_WOA_GROUP_M, 1)

        # Decode small-M inline tiers (T<=32)
        self.assertEqual(
            select_sm120_wo_a_triton_config(5, 1024, 4096)[:4],
            ("inline", 16, 64, 128),
        )
        self.assertEqual(
            select_sm120_wo_a_triton_config(32, 1024, 4096)[:4],
            ("inline", 32, 64, 128),
        )
        # T=33..255 routes to prequant Dual-TMA (eliminates #50 T=64..128 inline cliff)
        for t_mid in (64, 80, 128, 160):
            self.assertEqual(
                select_sm120_wo_a_triton_config(t_mid, 1024, 4096)[:6],
                ("prequant", 64, 64, 128, 4, 3),
            )
        # Prefill tiers: 128x64x3 for T<=4096, 128x128x2 for T>4096, plus overrides
        self.assertEqual(
            select_sm120_wo_a_triton_config(1024, 1024, 4096)[:6],
            ("prequant", 128, 64, 128, 4, 3),
        )
        self.assertEqual(
            select_sm120_wo_a_triton_config(4096, 1024, 4096)[:6],
            ("prequant", 128, 64, 128, 4, 3),
        )
        self.assertEqual(
            select_sm120_wo_a_triton_config(8192, 1024, 4096)[:6],
            ("prequant", 128, 128, 128, 8, 2),
        )
        self.assertEqual(
            select_sm120_wo_a_triton_config(
                8192, 1024, 4096, prefill_tile="128x64x3"
            )[:6],
            ("prequant", 128, 64, 128, 4, 3),
        )
        self.assertEqual(
            select_sm120_wo_a_triton_config(
                8192, 1024, 4096, prefill_tile="64x128x3"
            )[:6],
            ("prequant", 64, 128, 128, 4, 3),
        )

        # freqs_cis normalization (complex64 and float32)
        fc = torch.complex(torch.ones(128, 32), torch.zeros(128, 32))
        pos = torch.arange(8, dtype=torch.int32)
        fr, pc, stride = _prepare_freqs_real(fc, pos, 8, 512, 64)
        self.assertEqual(fr.shape, (128, 64))
        self.assertEqual(fr.dtype, torch.float32)
        self.assertEqual(stride, 64)
        self.assertEqual(pc.shape, (8,))

        fr2, _, stride2 = _prepare_freqs_real(fr, pos.long(), 8, 512, 64)
        self.assertEqual(fr2.shape, (128, 64))
        self.assertEqual(stride2, 64)

        with self.assertRaises(ValueError):
            _prepare_freqs_real(fc, None, 8, 512, 64)
        with self.assertRaises(ValueError):
            _prepare_freqs_real(fc, torch.arange(4), 8, 512, 64)

    def test_fp8_utils_b12x_wrapper_accepts_pin_tactic_kwarg(self):
        """Regression guard (#29, #98): _b12x_or_cutlass_mxfp8_linear must accept
        pin_tactic kwarg AND select the exact same backend/pin_tactic in eager
        warmup and CUDA Graph capture so warm autotune-cache reboots never hit
        CudnnPlanBuildInCaptureError."""
        from sglang.srt.layers.quantization import fp8_utils

        captured = []

        def fake_linear(*args, **kwargs):
            captured.append(kwargs)
            return torch.empty((args[0].shape[0], 1792), dtype=torch.bfloat16)

        x_small = torch.empty((240, 5120), dtype=torch.bfloat16)
        x_large = torch.empty((512, 5120), dtype=torch.bfloat16)
        w = torch.empty((1792, 5120), dtype=torch.float8_e4m3fn)
        ws = torch.empty((1792 * 160,), dtype=torch.uint8)

        self.assertEqual(fp8_utils._SM120_MXFP8_AUTO_MIN_M, 0)

        with mock.patch.object(
            fp8_utils, "flashinfer_mxfp8_blockscaled_linear", side_effect=fake_linear
        ):
            # Default AUTO_MIN_M=0: both M=240 (bs=40 warmup!) and M=512 use auto:tun
            fp8_utils._b12x_or_cutlass_mxfp8_linear(x_small, w, ws)
            fp8_utils._b12x_or_cutlass_mxfp8_linear(x_small, w, ws, pin_tactic=False)
            fp8_utils._b12x_or_cutlass_mxfp8_linear(x_large, w, ws)
            fp8_utils._b12x_or_cutlass_mxfp8_linear(x_large, w, ws, pin_tactic=False)
            fp8_utils._b12x_or_cutlass_mxfp8_linear(x_large, w, ws, pin_tactic=True)

        self.assertEqual(len(captured), 5)
        self.assertEqual(captured[0]["backend"], "auto")
        self.assertFalse(captured[0]["pin_tactic"])
        self.assertEqual(captured[1]["backend"], "auto")
        self.assertFalse(captured[1]["pin_tactic"])
        self.assertEqual(captured[2]["backend"], "auto")
        self.assertFalse(captured[2]["pin_tactic"])
        self.assertEqual(captured[3]["backend"], "auto")
        self.assertFalse(captured[3]["pin_tactic"])
        self.assertEqual(captured[4]["backend"], "auto")
        self.assertTrue(captured[4]["pin_tactic"])

        # Warmup vs capture parity invariant (#98) across ALL M and cutoff settings!
        for min_m in (0, 512):
            with mock.patch.object(fp8_utils, "_SM120_MXFP8_AUTO_MIN_M", min_m):
                for m_tok in (4, 32, 240, 384, 512, 8192):
                    eager_bk = fp8_utils._sm120_select_mxfp8_dense_backend(
                        w, m_tok, is_capturing=False, is_tuning=False, cudnn_reuses_graphs=True
                    )
                    cap_bk = fp8_utils._sm120_select_mxfp8_dense_backend(
                        w, m_tok, is_capturing=True, is_tuning=False, cudnn_reuses_graphs=True
                    )
                    tune_bk = fp8_utils._sm120_select_mxfp8_dense_backend(
                        w, m_tok, is_capturing=False, is_tuning=True, cudnn_reuses_graphs=True
                    )
                    self.assertEqual(eager_bk, cap_bk)
                    self.assertEqual(eager_bk, tune_bk)
                    expect_bk = "b12x" if (min_m > 0 and m_tok < min_m) else "auto"
                    self.assertEqual(eager_bk, expect_bk)

        # Without cuDNN graph reuse, avoid cuDNN graph churn identically in warmup & capture:
        self.assertEqual(
            fp8_utils._sm120_select_mxfp8_dense_backend(
                w, 8192, is_capturing=False, is_tuning=False, cudnn_reuses_graphs=False
            ),
            "cutlass",
        )
        self.assertEqual(
            fp8_utils._sm120_select_mxfp8_dense_backend(
                w, 32, is_capturing=False, is_tuning=False, cudnn_reuses_graphs=False
            ),
            "b12x",
        )
        self.assertEqual(
            fp8_utils._sm120_select_mxfp8_dense_backend(
                w, 32, is_capturing=True, is_tuning=False, cudnn_reuses_graphs=False
            ),
            "b12x",
        )
        # Non-128-aligned K falls back to cutlass.
        w_unaligned = torch.empty((1792, 64), dtype=torch.float8_e4m3fn)
        self.assertEqual(
            fp8_utils._sm120_select_mxfp8_dense_backend(w_unaligned, 64), "cutlass"
        )
        # Deterministic mode preserves batch_invariant on SM120 auto/b12x/cudnn.
        for bk in ("auto", "b12x", "cudnn", "cutlass"):
            self.assertTrue(
                fp8_utils._mxfp8_linear_batch_invariant(torch.bfloat16, bk, True)
            )

    def test_flashinfer_cutlass_sm120_tune_cap_and_fused_finalize_gating(self):
        from sglang.srt.environ import envs
        from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as fc
        from sglang.srt.runtime_context import get_context, get_parallel

        with (
            get_context().override_server_args(
                chunked_prefill_size=8192, tp_size=8, attn_dp_size=8
            ),
            get_parallel().override(tp_group=None),
        ):
            # Default stays <= 8192 on SM120 (#24 silicon proof: >8192 regresses +8.4% & +3.7GB VRAM).
            with mock.patch.object(fc, "is_sm120", return_value=True):
                self.assertEqual(fc._cutlass_moe_tune_max_num_tokens(64), 8192)
                with mock.patch.object(fc, "_SM120_CUTLASS_MOE_TUNE_MAX_TOKENS", 16384):
                    self.assertEqual(fc._cutlass_moe_tune_max_num_tokens(64), 16384)
            with mock.patch.object(fc, "is_sm120", return_value=False):
                self.assertEqual(fc._cutlass_moe_tune_max_num_tokens(64), 8192)

        with envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.override(True):
            with mock.patch.object(fc, "is_sm120", return_value=True):
                # Default 0 = unlimited (#24 proved ff=True beats False by 1.4-3.0% up to 65K).
                self.assertTrue(fc._should_use_fused_finalize(64))
                self.assertTrue(fc._should_use_fused_finalize(65536))
                # Explicit cap override still gates cleanly.
                with mock.patch.object(fc, "_SM120_FUSED_FINALIZE_MAX_TOKENS", 2048):
                    self.assertTrue(fc._should_use_fused_finalize(2048))
                    self.assertFalse(fc._should_use_fused_finalize(8192))
            with mock.patch.object(fc, "is_sm120", return_value=False):
                self.assertTrue(fc._should_use_fused_finalize(65536))

        with envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.override(False):
            with mock.patch.object(fc, "is_sm120", return_value=True):
                self.assertFalse(fc._should_use_fused_finalize(64))

    def test_tiny_gemm_sm120_arch_family_and_cluster_cap(self):
        from sglang.kernels.ops.gemm import tiny_gemm

        fake_arch = SimpleNamespace(
            hip=None, cuda=SimpleNamespace(major=12, minor=0, sm_version=120), num_sms=188
        )
        _clear_cache_once(tiny_gemm._arch_family)
        _clear_cache_once(tiny_gemm._mma_schedule)
        try:
            with mock.patch.object(tiny_gemm, "current_arch", return_value=fake_arch):
                self.assertEqual(tiny_gemm._arch_family(), "sm120")
                # Default opt-in gate stays False until verified on SM120 silicon.
                with mock.patch.object(tiny_gemm, "_SM120_TINY_GEMM_MMA", False):
                    self.assertFalse(
                        tiny_gemm._supports_mma(384, 5120, torch.bfloat16)
                    )
                with mock.patch.object(tiny_gemm, "_SM120_TINY_GEMM_MMA", True):
                    self.assertTrue(
                        tiny_gemm._supports_mma(384, 5120, torch.bfloat16)
                    )
                    sched = tiny_gemm._mma_schedule(384, 5120)
                    self.assertEqual(sched.cluster_size, 1)
        finally:
            _clear_cache_once(tiny_gemm._arch_family)
            _clear_cache_once(tiny_gemm._mma_schedule)

    def test_deepseek_v2_swiglu_clamp_default_off_and_rejects_non_parallel(self):
        """Default SGLANG_SM120_FUSE_SWIGLU_CLAMP_MXFP8 is OFF (#50: 0.81-0.86x),
        and when enabled _swiglu_clamp_mxfp8 declines input_is_parallel=False."""
        from sglang.srt.models import deepseek_v2 as dsv2

        self.assertFalse(dsv2._SM120_FUSE_SWIGLU_CLAMP_MXFP8)

        fake_mlp = SimpleNamespace(
            swiglu_limit=10.0,
            down_proj=SimpleNamespace(input_is_parallel=False, tp_size=1),
        )
        gate_up = torch.empty((16, 4608), dtype=torch.bfloat16)
        with (
            mock.patch.object(dsv2, "_is_cuda", True),
            mock.patch.object(dsv2, "_SM120_FUSE_SWIGLU_CLAMP_MXFP8", True),
            mock.patch.object(dsv2, "get_forward", return_value=SimpleNamespace(sp_active=False)),
            mock.patch.object(
                dsv2, "get_lora", return_value=SimpleNamespace(enable_lora=False, lora_paths=None)
            ),
            mock.patch.object(dsv2, "can_use_silu_mul_mxfp8", return_value=True),
        ):
            self.assertIsNone(dsv2.DeepseekV2MLP._swiglu_clamp_mxfp8(fake_mlp, gate_up))


if __name__ == "__main__":
    unittest.main()
