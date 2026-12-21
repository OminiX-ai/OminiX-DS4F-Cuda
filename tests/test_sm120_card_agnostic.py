"""Pure-Python / AST verification tests for card-count-agnostic SM120 optimizations.
Runs cleanly without GPU or optional C-extension dependencies (e.g. orjson/torch) on Mac, C0, and G1."""
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SGLANG = ROOT / "sglang-opt/python/sglang"


class Sm120CardAgnosticTests(unittest.TestCase):
    def _parse(self, rel: str) -> tuple[str, ast.Module]:
        p = SGLANG / rel
        self.assertTrue(p.is_file(), f"missing {p}")
        src = p.read_text(encoding="utf-8")
        return src, ast.parse(src, filename=str(p))

    def test_sm120_env_flags_default_off_and_present(self):
        src, _ = self._parse("srt/environ.py")
        for flag in (
            "SGLANG_ENABLE_MAXQ_SERVER_CONFIG_FALLBACK = EnvBool(False)",
            "SGLANG_OPT_SM120_MHC_BF16X3 = EnvBool(False)",
            "SGLANG_OPT_SM120_MHC_BF16X3_MIN_TOKENS = EnvInt(1)",
            "SGLANG_OPT_SM120_MHC_DP_PREFILL_FUSION = EnvBool(False)",
            "SGLANG_OPT_SM120_WOA_TRITON_MXFP8 = EnvBool(False)",
            "SGLANG_OPT_SM120_TARGET_LM_HEAD_MXFP8 = EnvBool(False)",
        ):
            self.assertIn(flag, src)

    def test_dp8_shared_expert_cg_fix_present(self):
        src, _ = self._parse("srt/models/deepseek_v2.py")
        self.assertIn("if not skip_shared_experts and self._can_dual_stream_graph(hidden_states):", src)
        self.assertIn("not skip_shared_experts\n                and self.alt_stream is not None", src)

    def test_fp4_indexer_enables_sm12_grouped_kernel(self):
        src, _ = self._parse("kernels/ops/attention/dsv4/fp4_indexer.py")
        self.assertIn("and (current_arch().is_sm(9) or current_arch().is_sm(12))", src)

    def test_maxq_fp8_fallback_parses_cleanly(self):
        src, _ = self._parse("kernels/ops/gemm/fp8_kernel.py")
        self.assertIn("SGLANG_ENABLE_MAXQ_SERVER_CONFIG_FALLBACK", src)

    def test_mhc_bf16x3_kernel_and_cuh_present(self):
        src, _ = self._parse("kernels/ops/layernorm/mhc.py")
        self.assertIn("_hc_mix_stats_bf16x3_kernel", src)
        mhc_mod, _ = self._parse("srt/models/deepseek_v4_mhc.py")
        self.assertIn("SGLANG_OPT_SM120_MHC_BF16X3", mhc_mod)
        cuh = SGLANG / "kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_prefill.cuh"
        self.assertTrue(cuh.is_file())

    def test_sm120_wo_a_mxfp8_and_shared_lm_head_present(self):
        self._parse("kernels/ops/gemm/sm120_wo_a_mxfp8.py")
        dspark_src, _ = self._parse("srt/models/dspark.py")
        self.assertIn("def ensure_mxfp8_lm_head_cache(", dspark_src)
        self.assertIn("get_platform().is_sm120", dspark_src)
        lp_src, _ = self._parse("srt/layers/logits_processor.py")
        self.assertIn("def _sm120_target_lm_head_mxfp8_applies(", lp_src)

    def test_tier0_probe_script_parses_cleanly(self):
        for rel in (
            "scripts/sglang_opt/microbench/sm120_tier0_probe.py",
            "scripts/sglang_opt/microbench/sm120_comm_probe.py",
            "scripts/sglang_opt/microbench/sm120_routed_gather_probe.py",
            "scripts/sglang_opt/microbench/sm120_engram_vmm_probe.py",
        ):
            p = ROOT / rel
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    def test_sm120_p2_comm_and_oasp_kv_pin_routes_present(self):
        comm_src, _ = self._parse("srt/distributed/device_communicators/sm120_p2_comm.py")
        self.assertIn("class PinnedShmPairWorkspace:", comm_src)
        self.assertIn("class IntraNumaSparseIpcWorkspace:", comm_src)
        gather_src, _ = self._parse("srt/models/deepseek_common/sm120_routed_mxfp8_gather.py")
        self.assertIn("def _quantize_and_pack_routed_rows_kernel(", gather_src)
        self.assertIn("def _unpack_and_swizzle_routed_rows_kernel(", gather_src)
        http_src, _ = self._parse("srt/entrypoints/http_server.py")
        self.assertIn('@app.get("/internal/kv/pin_stats")', http_src)
        self.assertIn('@app.post("/internal/kv/pin")', http_src)
        self.assertIn('@app.post("/internal/kv/unpin")', http_src)
        env_src, _ = self._parse("srt/environ.py")
        self.assertIn("SGLANG_ENABLE_OASP_KV_PIN = EnvBool(False)", env_src)
        self.assertIn("SGLANG_SM120_ROUTED_MXFP8_FUSED_PACK = EnvBool(False)", env_src)

    def test_engram_vmm_and_moe_transport_wiring_present(self):
        engram_src, _ = self._parse("srt/layers/engram.py")
        self.assertIn("class _VmmHostAllocation:", engram_src)
        self.assertIn("def _alloc_host_numa_vmm_shared(", engram_src)
        self.assertIn("EngramReplication.PER_NUMA_VMM", engram_src)
        std_src, _ = self._parse("srt/layers/moe/token_dispatcher/standard.py")
        self.assertIn("class GatheredMxfp8Scale(", std_src)
        layer_src, _ = self._parse("srt/layers/moe/fused_moe_triton/layer.py")
        self.assertIn("isinstance(pre_quant_input, GatheredMxfp8Scale)", layer_src)
        fi_src, _ = self._parse("srt/layers/moe/moe_runner/flashinfer_cutlass.py")
        self.assertIn("pre_sf = dispatch_output.hidden_states_scale", fi_src)
        dsv2_src, _ = self._parse("srt/models/deepseek_v2.py")
        self.assertIn("def _forward_routed_prequant(", dsv2_src)
        mt_src, _ = self._parse("srt/models/deepseek_common/moe_transport.py")
        self.assertIn("sm120_routed_mxfp8_gather_applies(", mt_src)
