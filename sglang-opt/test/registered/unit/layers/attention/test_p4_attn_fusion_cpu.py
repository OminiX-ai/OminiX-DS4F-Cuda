"""CPU unit tests for Phase 4 SM120 attention, indexer, mHC, and fusion opts.

Runnable both with ``pytest`` and standalone ``python3 -m unittest -v``.
Bit-level math & static invariants run even without PyTorch; torch-backed
gating/fallback tests run whenever PyTorch is available.
"""

from __future__ import annotations

import os
import struct
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


def _ref_ue8m0_to_f32_bitcast(exp: int) -> float:
    """Exact Python mirror of ``_ue8m0_to_f32`` in ``fp4_indexer.py``."""
    bits = 0x00400000 if exp == 0 else (exp << 23)
    return struct.unpack("<f", struct.pack("<I", bits))[0]


class TestP4MathAndStaticInvariants(unittest.TestCase):
    """Bit-level math invariants (Tasks 3 & 4) — pure stdlib, zero GPU/torch deps."""

    def test_ue8m0_bitcast_exact_all_256(self):
        """Every uint8 UE8M0 exponent 0..255 bitcasts identically to 2^(exp - 127)."""
        for exp in range(255):
            got = _ref_ue8m0_to_f32_bitcast(exp)
            expected = 2.0 ** (exp - 127)
            self.assertEqual(got, expected, f"mismatch at exp={exp}: {got} != {expected}")
        # exp == 255 -> 0x7F800000 (+inf in IEEE 754 float32, matching exp2(128))
        self.assertEqual(_ref_ue8m0_to_f32_bitcast(255), float("inf"))

    def test_e2m1_decode_bits_exact_all_16(self):
        """Bit-level E2M1 decode matches the exact FP4 E2M1 lookup table."""
        lut = [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ]
        for nib in range(16):
            sign = (nib >> 3) & 1
            exp = (nib >> 1) & 3
            mant = nib & 1
            val = (
                float(mant) * 0.5
                if exp == 0
                else (1.0 + float(mant) * 0.5) * float(1 << (exp - 1))
            )
            got = -val if sign else val
            self.assertEqual(got, lut[nib], f"nibble {nib}: {got} != {lut[nib]}")

    def test_mhc_prefill_swizzle_and_tail_zeroing_exact(self):
        """Verify 128x4 swizzle write offsets & padding-row zeroing match decode."""
        k_groups = 5120 // 32  # 160
        k_tile_bytes = ((k_groups + 3) // 4) * 512  # 20480
        threads = 128

        for rows in (1, 2, 7, 31, 32, 64, 127, 128, 129, 255, 256, 300, 1025):
            padded_rows = (rows + 127) // 128 * 128
            sf_bytes = bytearray([0xAA] * (padded_rows * k_groups))

            written_offsets = set()
            for row in range(rows):
                for g in range(k_groups):
                    off = (
                        (row // 128) * k_tile_bytes
                        + (g // 4) * 512
                        + ((row % 32) * 4 + ((row // 32) % 4)) * 4
                        + (g % 4)
                    )
                    self.assertNotIn(off, written_offsets)
                    written_offsets.add(off)
                    sf_bytes[off] = ((row * 17 + g * 3) % 253) + 1

            # Mirror mhc_post_combine_norm_prefill.cuh tail zeroing loop (Threads=128).
            first_pad = rows % 128
            if first_pad != 0:
                stride = rows * threads
                base = (rows // 128) * k_tile_bytes
                for row in range(rows):
                    for tid in range(threads):
                        i = row * threads + tid
                        while i < k_tile_bytes // 4:
                            tile_row = (i % 4) * 32 + (i % 128) // 4
                            if tile_row >= first_pad:
                                for b in range(4):
                                    sf_bytes[base + i * 4 + b] = 0
                            i += stride

            for row in range(rows):
                for g in range(k_groups):
                    off = (
                        (row // 128) * k_tile_bytes
                        + (g // 4) * 512
                        + ((row % 32) * 4 + ((row // 32) % 4)) * 4
                        + (g % 4)
                    )
                    expected = ((row * 17 + g * 3) % 253) + 1
                    self.assertEqual(sf_bytes[off], expected)
            for off in range(len(sf_bytes)):
                if off not in written_offsets:
                    self.assertEqual(sf_bytes[off], 0)

    def test_grouped_candidate_k_reuse_invariants(self):
        """Simulate _fp4_index_logits_candidates_grouped_kernel reuse predicate."""
        # Verify dynamic K-reuse is only allowed when every valid lane of row r
        # has req_r == req0, blk_r == blk0, AND load_valid0 == True (pos < max_req0_len).
        block_size = 8
        cases = [
            # (req_rows, lens, blocks_per_row)
            ([0, 0, 0, 0, 0], [10, 11, 12, 13, 14], [[0, 1], [0, 1], [0, 1], [0, 1], [0, 1]]),
            ([0, 0, 1, 1], [16, 17, 20, 21], [[0, 1], [0, 1], [0, 1], [0, 1]]),
            ([0, 0, 0], [8, 16, 12], [[0, 1], [0, 1], [0, 2]]),
            ([0, 0], [0, 12], [[-1, 0], [0, 1]]),
        ]
        for req_rows, lens, blocks in cases:
            req0 = req_rows[0]
            max_req0_len = max(
                l for r, l in zip(req_rows, lens) if r == req0
            )
            width = len(blocks[0]) * block_size
            pos0 = [blocks[0][c // block_size] * block_size + (c % block_size) for c in range(width)]
            blk0 = [blocks[0][c // block_size] for c in range(width)]
            load_valid0 = [blk0[c] >= 0 and pos0[c] < max_req0_len for c in range(width)]
            has_k0 = any(load_valid0)
            for r in range(1, len(req_rows)):
                blk_r = [blocks[r][c // block_size] for c in range(width)]
                pos_r = [blk_r[c] * block_size + (c % block_size) for c in range(width)]
                valid_r = [blk_r[c] >= 0 and pos_r[c] < lens[r] for c in range(width)]
                can_reuse = (
                    has_k0
                    and (req_rows[r] == req0)
                    and not any(((blk_r[c] != blk0[c]) or (not load_valid0[c])) and valid_r[c] for c in range(width))
                )
                if can_reuse:
                    for c in range(width):
                        if valid_r[c]:
                            self.assertEqual(req_rows[r], req0)
                            self.assertEqual(pos_r[c], pos0[c])
                            self.assertTrue(load_valid0[c])

    def test_mhc_prefill_cuh_exposes_run_and_run_quant(self):
        cuh = (
            Path(__file__).resolve().parents[5]
            / "python/sglang/kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_prefill.cuh"
        )
        text = cuh.read_text()
        self.assertIn("MhcPostCombineNormPrefill", text)
        self.assertIn("run(", text)
        self.assertIn("run_quant(", text)
        self.assertIn("mhc_post_combine_norm_prefill_kernel<Threads, true>", text)
        self.assertIn("mhc_post_combine_norm_prefill_kernel<Threads, false>", text)

    def test_v41_and_v41_fp4_footer_page_alignment_invariants(self):
        # Footer V41 (528B, align 512) and V41_FP4 (288B, align 256) have zero
        # page padding and 16B-aligned page strides for SM120 CakeMix across
        # main_ps=256/64 and ratio-1/2/4 extra page sizes (256/128/64).
        import importlib.util

        kv_layout_path = (
            Path(__file__).resolve().parents[5]
            / "python/sglang/kernels/ops/attention/dsv4/kv_layout.py"
        )
        spec = importlib.util.spec_from_file_location("_kv_layout_standalone", kv_layout_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        KVLayout = mod.KVLayout

        self.assertEqual(KVLayout.V41.bytes_per_token, 528)
        self.assertEqual(KVLayout.V41_FP4.bytes_per_token, 288)
        for ps in (64, 256):
            pb = KVLayout.V41.page_bytes(ps)
            self.assertEqual(pb, ps * 528)
            self.assertEqual(pb % 512, 0)
            self.assertEqual(pb % 16, 0)
        for ps in (64, 128, 256):
            pb = KVLayout.V41_FP4.page_bytes(ps)
            self.assertEqual(pb, ps * 288)
            self.assertEqual(pb % 256, 0)
            self.assertEqual(pb % 16, 0)

    def test_v41_fp8_amax_floor_105_and_ptx_fp4_asm_invariants(self):
        # Upstream #55624: kv_layout.cuh floors max(amax, 1e-4) / 448 at UE8M0=105 (2^-22),
        # never the buggy 114 (2^-13) that over-scaled amax < 0.0448 tiles by up to 512x.
        root = Path(__file__).resolve().parents[5]
        cuh = (root / "python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh").read_text()
        self.assertIn(", 105);", cuh)
        self.assertNotIn(", 114);", cuh)
        # Verify exact IEEE math for amax = 1e-4 / 448 -> ceil(log2) = -22 -> biased 105
        import math

        self.assertEqual(math.ceil(math.log2(1e-4 / 448.0)) + 127, 105)
        # Verify bit-level PTX E2M1->BF16 formula matches exact E2M1 table across all 16 codes
        # and exponents 1..254 (simulating prmt+and+mad+shl+2x fma.rn.bf16x2 in #53503).
        e2m1_ref = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        for high in (False, True):
            shl = 2 if high else 6
            mag_mask = 0x70 if high else 0x07
            sign_mask = 0x80 if high else 0x08
            for code in range(16):
                byte_val = (code << 4) if high else code
                m = byte_val & mag_mask
                n = byte_val & sign_mask
                packed16 = ((n * 64 + m) << shl) & 0xFFFF
                # Reinterpret packed16 as bf16 (top 16 bits of fp32)
                f32_pre = struct.unpack("<f", struct.pack("<I", packed16 << 16))[0]
                val = f32_pre * (2.0**126)
                expected = -e2m1_ref[code & 7] if (code & 8) else e2m1_ref[code & 7]
                self.assertEqual(val, expected)
                # Sign of -0.0 must be preserved (code == 8)
                if code == 8:
                    self.assertTrue(math.copysign(1.0, val) < 0.0)


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestP4TorchGatingAndFallbacks(unittest.TestCase):
    """Torch-backed CPU gating, plumbing, and fallback tests (Tasks 2, 3, 4)."""

    def test_deepseek_v4_env_flag_defaults_and_overrides(self):
        from sglang.srt.models.deepseek_v4 import (
            _engram_embed_is_local,
            _env_flag_default,
            _sm120_dp_engram_hoist_enabled,
            _sm120_low_ratio_multi_stream_verify_enabled,
            _sm120_low_ratio_multi_stream_verify_max_tokens,
            _sm120_q_norm_mxfp8_enabled,
        )
        from sglang.srt.models.deepseek_v4_mhc import _sm120_mhc_prefill_quant_enabled

        with patch.dict(os.environ, {}, clear=False):
            for k in (
                "SGLANG_OPT_SM120_QNORM_MXFP8",
                "SGLANG_OPT_SM120_LOW_RATIO_MULTI_STREAM_VERIFY",
                "SGLANG_OPT_SM120_LOW_RATIO_MULTI_STREAM_VERIFY_MAX_TOKENS",
                "SGLANG_OPT_SM120_DP_ENGRAM_HOIST",
                "SGLANG_OPT_SM120_MHC_PREFILL_QUANT",
            ):
                os.environ.pop(k, None)
            self.assertTrue(_sm120_q_norm_mxfp8_enabled())
            self.assertTrue(_sm120_low_ratio_multi_stream_verify_enabled())
            self.assertEqual(_sm120_low_ratio_multi_stream_verify_max_tokens(), 128)
            self.assertTrue(_sm120_dp_engram_hoist_enabled())
            self.assertTrue(_sm120_mhc_prefill_quant_enabled())
            self.assertFalse(_env_flag_default("SGLANG_TEST_UNSET_BOOL", False))
            self.assertTrue(_env_flag_default("SGLANG_TEST_UNSET_BOOL", True))

        with patch.dict(
            os.environ,
            {
                "SGLANG_OPT_SM120_QNORM_MXFP8": "0",
                "SGLANG_OPT_SM120_LOW_RATIO_MULTI_STREAM_VERIFY": "false",
                "SGLANG_OPT_SM120_DP_ENGRAM_HOIST": "off",
                "SGLANG_OPT_SM120_MHC_PREFILL_QUANT": "no",
            },
        ):
            self.assertFalse(_sm120_q_norm_mxfp8_enabled())
            self.assertFalse(_sm120_low_ratio_multi_stream_verify_enabled())
            self.assertFalse(_sm120_dp_engram_hoist_enabled())
            self.assertFalse(_sm120_mhc_prefill_quant_enabled())

        self.assertFalse(_engram_embed_is_local(SimpleNamespace(embed=None)))
        self.assertTrue(
            _engram_embed_is_local(
                SimpleNamespace(embed=SimpleNamespace(_shared=True, staged_by_scheduler=False))
            )
        )
        self.assertFalse(
            _engram_embed_is_local(
                SimpleNamespace(embed=SimpleNamespace(_shared=True, staged_by_scheduler=True))
            )
        )
        self.assertFalse(
            _engram_embed_is_local(
                SimpleNamespace(
                    embed=SimpleNamespace(
                        _shared=False,
                        _offload_backend=None,
                        peer=None,
                        staged_by_scheduler=False,
                    )
                )
            )
        )
        self.assertTrue(
            _engram_embed_is_local(
                SimpleNamespace(
                    embed=SimpleNamespace(
                        _shared=False,
                        _offload_backend=object(),
                        peer=None,
                        staged_by_scheduler=False,
                    )
                )
            )
        )

    def test_sm120_mxfp8_wo_a_enabled_dspark_opt_in(self):
        from sglang.srt.layers.quantization.fp8 import Fp8Config
        from sglang.srt.models import deepseek_v4 as dsv4

        qcfg = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            weight_block_size=[32, 32],
            scale_fmt="ue8m0",
        )
        fake_platform = SimpleNamespace(is_sm120=True)
        with (
            patch.object(dsv4, "_is_cuda", True),
            patch.object(dsv4, "_is_hip", False),
            patch.object(dsv4, "_is_npu", False),
            patch.object(dsv4, "get_platform", return_value=fake_platform),
            patch.object(
                dsv4.envs.SGLANG_OPT_SM120_WOA_TRITON_MXFP8, "get", return_value=True
            ),
        ):
            self.assertTrue(dsv4.sm120_mxfp8_wo_a_enabled(qcfg))
            self.assertTrue(
                dsv4.sm120_mxfp8_wo_a_enabled(
                    qcfg, wo_a_fp8=False, wo_a_keeps_quant_config=True
                )
            )
            self.assertFalse(
                dsv4.sm120_mxfp8_wo_a_enabled(
                    qcfg, wo_a_fp8=False, wo_a_keeps_quant_config=False
                )
            )
            self.assertFalse(
                dsv4.sm120_mxfp8_wo_a_enabled(
                    qcfg, wo_a_fp8=False, wo_a_keeps_quant_config=None
                )
            )

    def test_indexer_accepts_mxfp8_swizzled_gates(self):
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            _indexer_accepts_mxfp8_swizzled as backend_accepts,
        )
        from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
        from sglang.srt.layers.quantization.fp8_utils import Mxfp8DenseGemmBackend
        from sglang.srt.models.deepseek_v4 import (
            _indexer_accepts_mxfp8_swizzled as model_accepts,
        )

        class _FakeFp8Method(Fp8LinearMethod):
            def __init__(self, backend, use_mxfp8=False):
                self.mxfp8_dense_backend = backend
                self.use_mxfp8 = use_mxfp8

        w = torch.empty((16, 32), dtype=torch.bfloat16)
        good = SimpleNamespace(
            wq_b=SimpleNamespace(
                quant_method=_FakeFp8Method(Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS, False),
                block_fp8_mxfp8_ready=True,
                weight=w,
            )
        )
        not_ready = SimpleNamespace(
            wq_b=SimpleNamespace(
                quant_method=_FakeFp8Method(Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS, False),
                block_fp8_mxfp8_ready=False,
                weight=w,
            )
        )
        wrong_backend = SimpleNamespace(
            wq_b=SimpleNamespace(
                quant_method=_FakeFp8Method(Mxfp8DenseGemmBackend.DEEP_GEMM, True),
                block_fp8_mxfp8_ready=True,
                weight=w,
            )
        )

        for fn in (model_accepts, backend_accepts):
            with (
                patch(
                    "sglang.srt.layers.quantization.batch_invariant_quant.use_flashinfer_bi_quantizers",
                    return_value=False,
                ),
                patch(
                    "sglang.srt.models.deepseek_v4.use_flashinfer_bi_quantizers",
                    return_value=False,
                ),
            ):
                self.assertTrue(fn(good))
                self.assertFalse(fn(not_ready))
                self.assertFalse(fn(wrong_backend))
                self.assertFalse(fn(None))

    def test_q_lora_quant_mxfp8_swizzled_input_plumbing(self):
        """Exercise real Mxfp8SwizzledInput(data, scales) through backend & model guards."""
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            DeepseekV4AttnBackend,
        )
        from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
        from sglang.srt.layers.quantization.fp8_utils import Mxfp8DenseGemmBackend
        from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
        from sglang.srt.model_executor.forward_mode import ForwardMode

        class _FakeFp8Method(Fp8LinearMethod):
            def __init__(self):
                self.mxfp8_dense_backend = Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS
                self.use_mxfp8 = True

        x = torch.zeros((4, 64), dtype=torch.bfloat16)
        q_lora = torch.zeros((4, 32), dtype=torch.bfloat16)
        q_quant = Mxfp8SwizzledInput(
            data=torch.zeros((4, 32), dtype=torch.uint8),
            scales=torch.zeros((128,), dtype=torch.uint8),
        )
        # Verify NamedTuple exposes .data/.scales (not .quant)
        self.assertEqual(q_quant.data.shape[0], 4)
        self.assertFalse(hasattr(q_quant, "quant"))

        captured = {}
        backend = object.__new__(DeepseekV4AttnBackend)
        backend.forward_metadata = SimpleNamespace(candidate_metadata=None)

        def _fake_make_decode(layer, x_, q_lora_, req_, pos_, mode_, index_q=None):
            captured["q_lora_for_indexer"] = q_lora_
            return SimpleNamespace()

        backend._make_low_ratio_decode_indexer_inputs = _fake_make_decode
        backend.decode_candidates = SimpleNamespace(
            consume_decode=lambda inputs, published: None,
            publish_decode=lambda inputs: None,
        )
        backend.full_topk_indexer = SimpleNamespace(topk_decode=lambda inputs: None)
        layer = SimpleNamespace(
            compress_ratio=1,
            indexer=SimpleNamespace(
                is_candidate_source=False,
                uses_candidates=False,
                wq_b=SimpleNamespace(
                    quant_method=_FakeFp8Method(),
                    block_fp8_mxfp8_ready=True,
                    weight=torch.empty((16, 32), dtype=torch.bfloat16),
                ),
            ),
        )
        forward_batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)

        with patch(
            "sglang.srt.layers.quantization.batch_invariant_quant.use_flashinfer_bi_quantizers",
            return_value=False,
        ):
            backend._low_ratio_index_topk(
                layer,
                x,
                q_lora,
                torch.zeros(4, dtype=torch.int64),
                torch.zeros(4, dtype=torch.int64),
                forward_batch,
                q_lora_quant=q_quant,
            )
            self.assertIs(captured["q_lora_for_indexer"], q_quant)

            # Row count mismatch falls back to BF16 q_lora cleanly
            q_lora_sub = q_lora[:2]
            backend._low_ratio_index_topk(
                layer,
                x[:2],
                q_lora_sub,
                torch.zeros(2, dtype=torch.int64),
                torch.zeros(2, dtype=torch.int64),
                forward_batch,
                q_lora_quant=q_quant,
            )
            self.assertIs(captured["q_lora_for_indexer"], q_lora_sub)

        # Also exercise MQALayer._forward_prepare_low_ratio_multi_stream directly
        # with a real Mxfp8SwizzledInput(data, scales) to verify .data.shape[0] plumbing.
        from contextlib import nullcontext

        from sglang.srt.models import deepseek_v4 as dsv4

        class _DummyStream:
            def wait_stream(self, other):
                pass

        mqa = object.__new__(dsv4.MQALayer)
        mqa.alt_streams = [_DummyStream(), _DummyStream(), _DummyStream()]
        mqa.fuse_wqa_wkv = False
        mqa.compressor = None
        mqa.freqs_cis = torch.zeros((8, 32), dtype=torch.complex64)
        mqa.indexer = SimpleNamespace(
            head_weights_raw=lambda inp: torch.zeros((inp.shape[0], 4)),
            wq_b=SimpleNamespace(
                quant_method=_FakeFp8Method(),
                block_fp8_mxfp8_ready=True,
                weight=torch.empty((16, 32), dtype=torch.bfloat16),
            ),
        )
        mqa._compute_q_a = lambda x_lin, qkv_a=None: (q_lora, q_quant)
        mqa._compute_q_b = lambda q_for_wqb, pos, q_out: torch.zeros((4, 4, 32))
        mqa._compute_kv_to_cache = lambda *a, **kw: None

        seen_index_q_lora = []
        seen_backend_q_quant = []
        fake_attn_backend = SimpleNamespace(
            low_ratio_decode_index_positions=lambda *, layer, positions, forward_batch: positions,
            forward_low_ratio_sources=lambda **kw: seen_backend_q_quant.append(
                kw.get("q_lora_quant")
            ),
        )
        with (
            patch("torch.cuda.current_stream", return_value=_DummyStream()),
            patch("torch.cuda.stream", side_effect=lambda s: nullcontext()),
            patch.object(dsv4, "use_flashinfer_bi_quantizers", return_value=False),
            patch.object(
                dsv4,
                "index_q_and_weights",
                side_effect=lambda **kw: (seen_index_q_lora.append(kw["q_lora"]) or ("q", "s", "w")),
            ),
        ):
            mqa._forward_prepare_low_ratio_multi_stream(
                x,
                torch.zeros(4, dtype=torch.int64),
                forward_batch,
                fake_attn_backend,
            )
        self.assertEqual(len(seen_index_q_lora), 1)
        self.assertIs(seen_index_q_lora[0], q_quant)
        self.assertEqual(len(seen_backend_q_quant), 1)
        self.assertIs(seen_backend_q_quant[0], q_quant)

    def test_mla_persistent_buffer_skips_cache_during_cuda_graph_capture(self):
        from sglang.kernels.ops.attention import flash_mla_sm120 as fmod

        fake_buffers = {}
        fake_res = SimpleNamespace(buffers=fake_buffers)
        fake_dev = SimpleNamespace(type="cuda")

        with (
            patch("sglang.srt.runtime_context.get_resources", return_value=fake_res),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
            patch(
                "torch.empty",
                side_effect=lambda shape, dtype, device: torch.zeros(shape, dtype=dtype),
            ),
        ):
            buf = fmod._get_persistent_buffer("k_test", (65,), torch.int32, fake_dev)
            self.assertEqual(tuple(buf.shape), (65,))
            self.assertNotIn("k_test", fake_buffers)

        # Pre-warmed global buffer IS reused with 0 new allocations during CG capture
        prewarmed = torch.zeros((65,), dtype=torch.int32)
        fake_buffers["k_warm"] = prewarmed
        with (
            patch("sglang.srt.runtime_context.get_resources", return_value=fake_res),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
        ):
            reused = fmod._get_persistent_buffer("k_warm", (65,), torch.int32, fake_dev)
            self.assertIs(reused, prewarmed)

    def test_preallocated_score_buffer_single_use_and_numel_calc(self):
        from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
            _alloc_score_buffer,
            use_preallocated_score_buffer,
        )
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            DeepseekV4AttnBackend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        # Single-use consumption prevents aliasing two live score tensors
        scratch = torch.zeros((4 * 64,), dtype=torch.float32)
        with patch(
            "sglang.kernels.ops.attention.dsv4.fp4_indexer.get_input_stride_alignment_bytes",
            return_value=16,
        ):
            with use_preallocated_score_buffer(scratch):
                first = _alloc_score_buffer(4, 60, scratch.device)
                second = _alloc_score_buffer(4, 60, scratch.device)
            self.assertEqual(tuple(first.shape), (4, 60))
            self.assertEqual(first.stride(), (60, 1))
            self.assertEqual(first.data_ptr(), scratch.data_ptr())
            self.assertNotEqual(second.data_ptr(), scratch.data_ptr())

        # Backend scratch numel matches aligned rows * cols (both source & consumer)
        backend = object.__new__(DeepseekV4AttnBackend)
        backend.req_to_token = torch.empty((4, 16384), dtype=torch.int32)
        backend.decode_candidates = SimpleNamespace(
            use_deep_gemm_decode_publish=False,
            use_decode_candidate_only_scores=True,
        )
        backend.full_topk_indexer = SimpleNamespace(use_deep_gemm_decode=False)
        backend.forward_metadata = SimpleNamespace(
            c1_indexer_metadata=SimpleNamespace(max_compressed_seq_len=16384),
            c2_indexer_metadata=SimpleNamespace(max_compressed_seq_len=8192),
            candidate_metadata=SimpleNamespace(
                blocks=torch.empty((8, 256), dtype=torch.int32),
                decode_mask=None,
            ),
        )
        fb = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        src_layer = SimpleNamespace(
            compress_ratio=1,
            indexer=SimpleNamespace(
                is_candidate_source=True, uses_candidates=False
            ),
        )
        cons_layer = SimpleNamespace(
            compress_ratio=1,
            indexer=SimpleNamespace(
                is_candidate_source=False, uses_candidates=True
            ),
        )
        with (
            patch(
                "sglang.srt.layers.attention.deepseek_v4_backend.get_platform",
                return_value=SimpleNamespace(is_sm90=False, is_sm120=True),
            ),
            patch(
                "sglang.srt.model_executor.runner_utils.capture_mode.skip_low_ratio_indexer",
                return_value=False,
            ),
            patch(
                "sglang.srt.model_executor.runner_utils.capture_mode.skip_candidate_filtering",
                return_value=False,
            ),
            patch(
                "sglang.kernels.ops.attention.deep_select.get_input_stride_alignment_bytes",
                return_value=128,
            ),
        ):
            self.assertEqual(
                backend.low_ratio_decode_score_scratch_numel(src_layer, 8, fb),
                8 * 16384,
            )
            # Consumer: 256 * 8 = 2048 cols (2 * 2048 <= 16384)
            self.assertEqual(
                backend.low_ratio_decode_score_scratch_numel(cons_layer, 8, fb),
                8 * 2048,
            )
            # When decode_mask is populated, consumer falls back to lmax width
            backend.forward_metadata.candidate_metadata.decode_mask = torch.empty((8, 16384))
            self.assertEqual(
                backend.low_ratio_decode_score_scratch_numel(cons_layer, 8, fb),
                8 * 16384,
            )
        # SM100 (non-SM90/SM120) returns 0 so DeepGEMM never allocates unused scratch
        with patch(
            "sglang.srt.layers.attention.deepseek_v4_backend.get_platform",
            return_value=SimpleNamespace(is_sm90=False, is_sm120=False),
        ):
            self.assertEqual(
                backend.low_ratio_decode_score_scratch_numel(src_layer, 8, fb),
                0,
            )

    def test_selector_candidate_topk_cpu_fallback(self):
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
        from sglang.srt.layers.attention.dsv4.v41_indexer.selector import TopKSelector

        selector = TopKSelector(DSATopKBackend.SGL_KERNEL, device="cpu")
        torch.manual_seed(0)
        scores = torch.randn(4, 64, dtype=torch.float32)
        scores[0, 30:] = float("-inf")
        scores[2, :] = float("-inf")
        got = selector.candidate_topk(scores, 16)
        self.assertEqual(got.dtype, torch.int32)
        self.assertEqual(tuple(got.shape), (4, 16))
        ref = scores.topk(16, dim=-1, sorted=False).indices
        for row in range(4):
            got_vals = scores[row, got[row].long()].sort(descending=True).values
            ref_vals = scores[row, ref[row]].sort(descending=True).values
            self.assertTrue(torch.equal(got_vals, ref_vals))

        empty = selector.candidate_topk(torch.empty((0, 64)), 16)
        self.assertEqual(tuple(empty.shape), (0, 16))
        self.assertEqual(empty.dtype, torch.int32)

    def test_sm120_mla_5_regime_routing_and_cpb(self):
        from sglang.kernels.ops.attention.flash_mla_sm120 import (
            _select_sm120_flashinfer_route,
            _sm120_decode_cpb,
            _sm120_mla_2wave_decode_enabled,
            _sm120_mla_direct_decode_enabled,
            _sm120_mla_prefill_pad_min_tokens,
            _sm120_mla_prefill_pad_mode,
        )

        # Default env helpers
        with patch.dict(os.environ, {}, clear=False):
            for k in (
                "SGLANG_OPT_SM120_MLA_PREFILL_PAD_MODE",
                "SGLANG_OPT_SM120_MLA_PREFILL_MIN_TOKENS",
                "SGLANG_OPT_SM120_MLA_2WAVE_DECODE",
                "SGLANG_OPT_SM120_MLA_DIRECT_DECODE",
            ):
                os.environ.pop(k, None)
            self.assertEqual(_sm120_mla_prefill_pad_mode(), "pad65")
            self.assertEqual(_sm120_mla_prefill_pad_min_tokens(), 48)
            self.assertTrue(_sm120_mla_2wave_decode_enabled())
            self.assertTrue(_sm120_mla_direct_decode_enabled())

        with patch.dict(
            os.environ,
            {
                "SGLANG_OPT_SM120_MLA_PREFILL_PAD_MODE": "decode_cpb",
                "SGLANG_OPT_SM120_MLA_PREFILL_MIN_TOKENS": "52",
                "SGLANG_OPT_SM120_MLA_2WAVE_DECODE": "0",
                "SGLANG_OPT_SM120_MLA_DIRECT_DECODE": "false",
            },
        ):
            self.assertEqual(_sm120_mla_prefill_pad_mode(), "decode_cpb")
            self.assertEqual(_sm120_mla_prefill_pad_min_tokens(), 52)
            self.assertFalse(_sm120_mla_2wave_decode_enabled())
            self.assertFalse(_sm120_mla_direct_decode_enabled())

        # Exact CPB schedule verified against SM120 live-silicon sweeps (#24/#31/#59):
        # identical in eager warmup and CUDA Graph capture to avoid FlashInfer plan miss.
        for b, expected_cpb in (
            (1, 1),
            (5, 2),
            (10, 3),
            (16, 4),
            (20, 5),
            (32, 8),
            (40, 10),
        ):
            self.assertEqual(
                _sm120_decode_cpb(b, 10, is_dual=True),
                expected_cpb,
            )
        # Clamps to num_splits=2 on single-source SWA
        self.assertEqual(_sm120_decode_cpb(40, 2, is_dual=False), 2)
        # B=48..64 decode_cpb fallback & B=95..104 2-wave cliff
        self.assertEqual(_sm120_decode_cpb(48, 10, is_dual=True), 4)
        self.assertEqual(_sm120_decode_cpb(56, 10, is_dual=True), 4)
        self.assertEqual(_sm120_decode_cpb(60, 10, is_dual=True), 8)
        self.assertEqual(_sm120_decode_cpb(64, 10, is_dual=True), 8)
        self.assertEqual(_sm120_decode_cpb(96, 10, is_dual=True), 8)
        self.assertEqual(_sm120_decode_cpb(104, 10, is_dual=True), 8)

        common = dict(
            decode_max_tokens=64,
            supported_heads=frozenset({16, 32, 64}),
            has_decode_dsv4=True,
            prefill_pad_mode="pad65",
            prefill_pad_min_tokens=48,
            enable_2wave_decode=True,
            enable_direct_decode=True,
        )
        # Regime 1: B <= 47 -> direct decode_dsv4
        self.assertEqual(_select_sm120_flashinfer_route(40, 64, 512, 512, True, **common), "decode_dsv4")
        # Regime 2: B in [48, 64] -> fused pad-to-65 1-wave prefill (single & dual)
        self.assertEqual(_select_sm120_flashinfer_route(48, 64, 512, 512, True, **common), "prefill_pad65")
        self.assertEqual(_select_sm120_flashinfer_route(60, 64, 512, 512, True, **common), "prefill_pad65")
        self.assertEqual(_select_sm120_flashinfer_route(64, 64, 512, 512, False, **common), "prefill_pad65")
        # Mode override: decode_cpb routes B=60 to decode_dsv4; off falls back to paged_attention
        self.assertEqual(
            _select_sm120_flashinfer_route(
                60, 64, 512, 512, True, **{**common, "prefill_pad_mode": "decode_cpb"}
            ),
            "decode_dsv4",
        )
        self.assertEqual(
            _select_sm120_flashinfer_route(
                60,
                64,
                512,
                512,
                True,
                **{**common, "prefill_pad_mode": "off", "enable_direct_decode": False},
            ),
            "paged_attention_decode",
        )
        # Regime 3: B in [65, 94] -> native 1-wave prefill
        self.assertEqual(_select_sm120_flashinfer_route(80, 64, 512, 512, True, **common), "prefill")
        self.assertEqual(_select_sm120_flashinfer_route(94, 64, 512, 512, True, **common), "prefill")
        # Regime 4: B in [95, 104] -> decode_dsv4_2wave ONLY for dual + H=64
        self.assertEqual(_select_sm120_flashinfer_route(95, 64, 512, 512, True, **common), "decode_dsv4_2wave")
        self.assertEqual(_select_sm120_flashinfer_route(96, 64, 512, 512, True, **common), "decode_dsv4_2wave")
        self.assertEqual(_select_sm120_flashinfer_route(104, 64, 512, 512, True, **common), "decode_dsv4_2wave")
        # Single-source or H!=64 stays on prefill
        self.assertEqual(_select_sm120_flashinfer_route(96, 64, 512, 512, False, **common), "prefill")
        self.assertEqual(_select_sm120_flashinfer_route(96, 32, 512, 512, True, **common), "prefill")
        # Regime 5: B >= 105 -> native prefill
        self.assertEqual(_select_sm120_flashinfer_route(105, 64, 512, 512, True, **common), "prefill")
        self.assertEqual(_select_sm120_flashinfer_route(160, 64, 512, 512, True, **common), "prefill")
        self.assertEqual(_select_sm120_flashinfer_route(240, 64, 512, 512, True, **common), "prefill")
        # Older FlashInfer without decode_dsv4 degrades cleanly
        self.assertEqual(
            _select_sm120_flashinfer_route(
                96, 64, 512, 512, True, **{**common, "has_decode_dsv4": False}
            ),
            "prefill",
        )
        self.assertEqual(
            _select_sm120_flashinfer_route(
                40, 64, 512, 512, True, **{**common, "has_decode_dsv4": False}
            ),
            "paged_attention_decode",
        )

    def test_sm120_v41_cake_kv_layout_selection(self):
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.srt.mem_cache import deepseek_v4_memory_pool as mp

        fake_exec = SimpleNamespace(kernel=SimpleNamespace(dsv4_attn_backend="auto"))
        fake_sm120 = SimpleNamespace(is_sm=lambda major: major == 12)
        saved = {
            k: os.environ.get(k)
            for k in (
                "SGLANG_OPT_SM120_V41_CAKE_KV",
                "SGLANG_DSV4_KV_LAYOUT",
                "SGLANG_DSV4_COMPRESSED_KV_LAYOUT",
            )
        }
        try:
            for k in saved:
                os.environ.pop(k, None)
            self.assertFalse(mp._sm120_v41_cake_kv_enabled())

            def _run(mode="auto", opt="auto", cake_avail=True, unified=False):
                with (
                    patch.object(mp, "_is_hip", False),
                    patch.object(mp, "get_exec", return_value=fake_exec),
                    patch.object(mp, "current_arch", return_value=fake_sm120),
                    patch.object(mp, "_has_sm120_cake_mla", return_value=cake_avail),
                    patch.object(mp.envs.SGLANG_DSV4_KV_LAYOUT, "get", return_value=mode),
                    patch.object(
                        mp.envs.SGLANG_DSV4_COMPRESSED_KV_LAYOUT, "get", return_value=opt
                    ),
                    patch(
                        "sglang.srt.layers.attention.dsv4.unified_kv_gate.is_unified_kv_triton",
                        return_value=unified,
                    ),
                ):
                    return mp.select_dsv4_kv_layout()

            # Default (SGLANG_OPT_SM120_V41_CAKE_KV=0): 100% intact V4 fallback
            self.assertEqual(_run("v4", "auto"), (KVLayout.V4, None))
            self.assertEqual(_run("auto", "auto"), (KVLayout.V4, None))

            # Enabled on SM120 with SGLANG_DSV4_KV_LAYOUT unset (environ.py default "v4")
            # -> promotes to "auto" and selects footer V41 main + lossless V41_FP4 on ratio 1/2
            os.environ["SGLANG_OPT_SM120_V41_CAKE_KV"] = "1"
            self.assertTrue(mp._sm120_v41_cake_kv_enabled())
            layout, comp_opt = _run("v4", "auto")
            self.assertEqual((layout, comp_opt), (KVLayout.V41, "auto"))
            self.assertEqual(_run("auto", "auto"), (KVLayout.V41, "auto"))
            self.assertEqual(
                mp.resolve_compressed_kv_layout(layout, 1, comp_opt), KVLayout.V41_FP4
            )
            self.assertEqual(
                mp.resolve_compressed_kv_layout(layout, 2, comp_opt), KVLayout.V41_FP4
            )
            self.assertEqual(
                mp.resolve_compressed_kv_layout(layout, 4, comp_opt), KVLayout.V41
            )
            self.assertEqual(
                mp.resolve_compressed_kv_layout(layout, 128, comp_opt), KVLayout.V41
            )

            # Explicit SGLANG_DSV4_KV_LAYOUT=v4 always forces V4 even when opt-in is 1
            os.environ["SGLANG_DSV4_KV_LAYOUT"] = "v4"
            self.assertEqual(_run("v4", "auto"), (KVLayout.V4, None))
            os.environ.pop("SGLANG_DSV4_KV_LAYOUT", None)

            # Missing CakeMix or unified_kv degrades cleanly to V4
            self.assertEqual(_run("v4", "auto", cake_avail=False), (KVLayout.V4, None))
            self.assertEqual(_run("v4", "auto", unified=True), (KVLayout.V4, None))
            # Explicit v41 works even when opt-in flag is 0; v41_new rejected on SM120
            os.environ["SGLANG_OPT_SM120_V41_CAKE_KV"] = "0"
            self.assertEqual(_run("v41", "auto"), (KVLayout.V41, "auto"))
            with self.assertRaises(ValueError):
                _run("v41_new", "auto")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_sm120_v41_cake_routing_split_plan_and_scratch_isolation(self):
        from sglang.kernels.ops.attention import flash_mla_sm120 as fmod

        # Layout classification from bytes-per-token
        self.assertEqual(fmod._detect_sm120_kv_format(584, False, 0), ("v4", False))
        self.assertEqual(fmod._detect_sm120_kv_format(584, True, 584), ("v4", False))
        self.assertEqual(fmod._detect_sm120_kv_format(528, False, 0), ("v41", False))
        self.assertEqual(fmod._detect_sm120_kv_format(528, True, 288), ("v41", True))
        self.assertEqual(fmod._detect_sm120_kv_format(528, True, 528), ("v41", False))
        with self.assertRaises(ValueError):
            fmod._detect_sm120_kv_format(528, True, 584)

        # V41 routing: single (V41+None) and mixed (V41+V41_FP4) -> cake_dsv41_mixed;
        # dual FP8 (V41+V41) -> v41_paged_fp8
        for h in (8, 16, 32, 48, 64, 80, 96, 112, 128):
            self.assertEqual(
                fmod._select_sm120_v41_route(40, h, 512, 512, False, False, has_cake=True),
                "cake_dsv41_mixed",
            )
            self.assertEqual(
                fmod._select_sm120_v41_route(8192, h, 512, 512, True, True, has_cake=True),
                "cake_dsv41_mixed",
            )
        self.assertEqual(
            fmod._select_sm120_v41_route(40, 64, 512, 512, True, False, has_cake=True),
            "v41_paged_fp8",
        )
        self.assertEqual(
            fmod._select_sm120_v41_route(40, 24, 512, 512, True, True, has_cake=True),
            "v41_paged_fp8",
        )

        # Split-K plan: B<=64 uses auto splits with scratch=num_chunks; B>=65 uses num_splits=1 (0 scratch)
        self.assertEqual(fmod._cake_split_plan(1, 64, 0, split_max_tokens=64), (1, 0))
        self.assertEqual(fmod._cake_split_plan(16, 128, 0, split_max_tokens=64), (None, 2))
        self.assertEqual(fmod._cake_split_plan(64, 128, 512, split_max_tokens=64), (None, 10))
        self.assertEqual(fmod._cake_split_plan(65, 128, 512, split_max_tokens=64), (1, 0))
        self.assertEqual(fmod._cake_split_plan(4096, 128, 512, split_max_tokens=64), (1, 0))
        self.assertEqual(fmod._cake_split_plan(8192, 128, 512, split_max_tokens=64), (1, 0))
        # Large topk (>16 chunks): B=80 requires ceil(18/16)=2 splits
        self.assertEqual(fmod._cake_split_plan(80, 128, 1024, split_max_tokens=64), (2, 2))

        # Persistent flat scratch: never caches during capture, reuses pre-warmed slice
        fake_buffers = {}
        fake_res = SimpleNamespace(buffers=fake_buffers)
        fake_dev = torch.device("cuda", 0)
        real_empty = torch.empty
        with (
            patch("sglang.srt.runtime_context.get_resources", return_value=fake_res),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
            patch(
                "torch.empty",
                side_effect=lambda shape, **kw: real_empty(shape, dtype=kw.get("dtype")),
            ),
        ):
            tmp = fmod._get_persistent_flat_buffer("k_v41", 1024, 4096, torch.bfloat16, fake_dev)
            self.assertEqual(tmp.numel(), 1024)
            self.assertNotIn("k_v41", fake_buffers)

        prewarmed = torch.zeros((4096,), dtype=torch.bfloat16)
        fake_buffers["k_v41"] = prewarmed
        with (
            patch("sglang.srt.runtime_context.get_resources", return_value=fake_res),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
        ):
            sl = fmod._get_persistent_flat_buffer("k_v41", 1024, 4096, torch.bfloat16, fake_dev)
            self.assertEqual(sl.numel(), 1024)
            self.assertEqual(sl.data_ptr(), prewarmed.data_ptr())

        # Growing an existing global buffer pins the old tensor in :retired (no CG UAF)
        with (
            patch("sglang.srt.runtime_context.get_resources", return_value=fake_res),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
            patch(
                "torch.empty",
                side_effect=lambda shape, **kw: real_empty(shape, dtype=kw.get("dtype")),
            ),
        ):
            grown = fmod._get_persistent_flat_buffer("k_v41", 8192, 8192, torch.bfloat16, fake_dev)
            self.assertEqual(grown.numel(), 8192)
            self.assertIn("k_v41:retired", fake_buffers)
            self.assertIs(fake_buffers["k_v41:retired"][0], prewarmed)

        # Native heads helper matches CakeMix route (single V41 & mixed V41+V41_FP4 only)
        with patch.object(fmod, "_get_flashinfer_cake_dsv41_mixed", return_value=object()):
            self.assertTrue(fmod.sm120_supports_native_heads(528, 32, 0))
            self.assertTrue(fmod.sm120_supports_native_heads(528, 32, 288))
            self.assertFalse(fmod.sm120_supports_native_heads(528, 32, 528))
            self.assertFalse(fmod.sm120_supports_native_heads(584, 32, 0))

    def test_p5_ptx_fp4_guard_inplace_reduce_and_v41_amax_ref(self):
        from sglang.kernels.ops.attention.dsv4 import fp4_indexer as fp4_mod
        from sglang.kernels.ops.attention.dsv4.index_score_reduce import (
            reduce_head_scores,
        )
        from sglang.test.kernels.deepseek_v4.dsv41_kv_quant_reference import (
            ceil_pow2_scale,
        )

        # 1. #55624 reference: amax=1e-4 -> scale = 2^-22 (ue8m0=105), amax=1e-3 -> 2^-18 (109)
        scales = ceil_pow2_scale(torch.tensor([0.0, 1e-5, 1e-4, 1e-3, 0.0448, 448.0]))
        exps = scales.to(torch.float8_e8m0fnu).view(torch.uint8).tolist()
        self.assertEqual(exps[0], 105)
        self.assertEqual(exps[1], 105)
        self.assertEqual(exps[2], 105)
        self.assertLess(exps[3], 114)  # 109 under fix vs buggy 114
        self.assertEqual(exps[5], 127)

        # 2. #53503 PTX decode alignment/env/arch guard
        aligned = SimpleNamespace(is_cuda=True, data_ptr=lambda: 0x1000, stride=lambda d: 4352)
        unaligned_ptr = SimpleNamespace(is_cuda=True, data_ptr=lambda: 0x1002, stride=lambda d: 4352)
        unaligned_stride = SimpleNamespace(is_cuda=True, data_ptr=lambda: 0x1000, stride=lambda d: 4350)
        cpu_tbl = SimpleNamespace(is_cuda=False, data_ptr=lambda: 0x1000, stride=lambda d: 4352)
        sm120 = SimpleNamespace(is_sm_at_least=lambda m: m <= 12)
        sm70 = SimpleNamespace(is_sm_at_least=lambda m: m <= 7)
        saved = os.environ.get("SGLANG_OPT_SM120_FP4_INDEXER_PTX")
        try:
            os.environ.pop("SGLANG_OPT_SM120_FP4_INDEXER_PTX", None)
            with (
                patch.object(fp4_mod, "is_hip_runtime", return_value=False),
                patch.object(fp4_mod, "current_arch", return_value=sm120),
            ):
                self.assertTrue(fp4_mod._can_use_ptx_fp4_decode(aligned))
                self.assertFalse(fp4_mod._can_use_ptx_fp4_decode(unaligned_ptr))
                self.assertFalse(fp4_mod._can_use_ptx_fp4_decode(unaligned_stride))
                self.assertFalse(fp4_mod._can_use_ptx_fp4_decode(cpu_tbl))
            with (
                patch.object(fp4_mod, "is_hip_runtime", return_value=True),
                patch.object(fp4_mod, "current_arch", return_value=sm120),
            ):
                self.assertFalse(fp4_mod._can_use_ptx_fp4_decode(aligned))
            with (
                patch.object(fp4_mod, "is_hip_runtime", return_value=False),
                patch.object(fp4_mod, "current_arch", return_value=sm70),
            ):
                self.assertFalse(fp4_mod._can_use_ptx_fp4_decode(aligned))
            os.environ["SGLANG_OPT_SM120_FP4_INDEXER_PTX"] = "0"
            with (
                patch.object(fp4_mod, "is_hip_runtime", return_value=False),
                patch.object(fp4_mod, "current_arch", return_value=sm120),
            ):
                self.assertFalse(fp4_mod._can_use_ptx_fp4_decode(aligned))
        finally:
            if saved is None:
                os.environ.pop("SGLANG_OPT_SM120_FP4_INDEXER_PTX", None)
            else:
                os.environ["SGLANG_OPT_SM120_FP4_INDEXER_PTX"] = saved

        # 3. #56180 overwrite_scores=True is bit-exact and preserves non-overwrite path
        torch.manual_seed(17)
        s0 = torch.randn((4, 16, 64), dtype=torch.bfloat16)
        w = torch.randn((4, 16), dtype=torch.bfloat16)
        s_copy = s0.clone()
        ref = reduce_head_scores(s0, w, overwrite_scores=False)
        self.assertTrue(torch.equal(s0, s_copy))  # untouched when False
        inp = reduce_head_scores(s_copy, w, overwrite_scores=True)
        self.assertTrue(torch.equal(ref, inp))
        self.assertFalse(torch.equal(s_copy, s0))  # overwritten in-place when True


if __name__ == "__main__":
    unittest.main()
