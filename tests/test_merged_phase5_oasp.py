"""0-GPU verification of merged Phase 4/5 + Real CakeMix + OASP L1 + HiCache L2 wiring."""

from __future__ import annotations

import ast
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SGLANG_PY = ROOT / "sglang-opt/python/sglang"


class TestMergedPhase5Oasp(unittest.TestCase):
    def test_phase4_5_and_cakemix_symbols_present(self):
        # Phase 4 3D split-K MXFP8 module
        splitk = SGLANG_PY / "kernels/ops/gemm/sm120_mxfp8_splitk.py"
        self.assertTrue(splitk.is_file())
        ast.parse(splitk.read_text())

        # Phase 4 Real CakeMix V41 + V41_FP4 decode kernel
        mla = (SGLANG_PY / "kernels/ops/attention/flash_mla_sm120.py").read_text()
        self.assertIn("cake_sparse_mla_sm120_dsv41_mixed_decode", mla)

        # Phase 4 ShmTagExchange & Dual-CE comm
        shm = (SGLANG_PY / "srt/managers/scheduler_components/shm_tag_exchange.py").read_text()
        self.assertIn("ShmTagExchange", shm)
        p2 = (SGLANG_PY / "srt/distributed/device_communicators/sm120_p2_comm.py").read_text()
        cls_names = {n.name for n in ast.walk(ast.parse(p2)) if isinstance(n, ast.ClassDef)}
        self.assertTrue({"PinnedShmPairWorkspace", "IntraNumaSparseIpcWorkspace", "IntraNumaSparseIpcAgWorkspace"} <= cls_names)

        # Phase 5 #55624 KV amax floor 105, #53503 PTX FP4 indexer, #54412 preadv Engram, hardened GEMV
        idx = (SGLANG_PY / "kernels/ops/attention/dsv4/fp4_indexer.py").read_text()
        self.assertIn("_fp4_bf16x2_asm", idx)
        engram = (SGLANG_PY / "srt/layers/engram.py").read_text()
        self.assertIn("preadv", engram)
        gemv_cpp = (SGLANG_PY / "srt/layers/quantization/sm120_fp8_block_gemv_csrc/binding.cpp").read_text()
        self.assertIn("kMaxSlots", gemv_cpp)

    def test_ominix_oasp_and_hicache_symbols_present(self):
        # OASP physical KV pin manager & endpoints
        self.assertTrue((SGLANG_PY / "srt/mem_cache/kv_pin_manager.py").is_file())
        env_src = (SGLANG_PY / "srt/environ.py").read_text()
        self.assertIn("SGLANG_ENABLE_OASP_KV_PIN", env_src)
        self.assertIn("SGLANG_OPT_SM120_DENSE_SPEC_DECODE_GRAPH_BS", env_src)

        sched_src = (SGLANG_PY / "srt/managers/scheduler.py").read_text()
        self.assertIn("def handle_oasp_kv_pin", sched_src)
        self.assertIn("def _get_local_spec_verify_tier", sched_src)
        self.assertIn("fold_verify_tier=True", sched_src)

        http_src = (SGLANG_PY / "srt/entrypoints/http_server.py").read_text()
        self.assertIn("/internal/kv/pin", http_src)
        dp_src = (SGLANG_PY / "srt/managers/data_parallel_controller.py").read_text()
        self.assertIn("SGLANG_ENABLE_OASP_KV_PIN", dp_src)

        # Upstream HiCache L2 fixes #60529 & #59194
        grp_src = (SGLANG_PY / "srt/mem_cache/pool_host/group.py").read_text()
        self.assertIn("shortfall = need_size - host_pool.available_size()", grp_src)
        tree_src = (SGLANG_PY / "srt/mem_cache/unified_cache/unified_tree_core.py").read_text()
        self.assertIn("_ongoing_backup_leaf", tree_src)

    def test_unified_launcher_modes_and_safety_invariants(self):
        launcher = str(ROOT / "scripts/launch_unified_ds4f.py")

        # 1. Default DP8 mode: CakeMix + P4 comm + OASP + stream-interval=1 + tok=1, no breakable prefill CG
        r_dp8 = subprocess.run([sys.executable, launcher, "--mode", "dp8", "--dry-run"], capture_output=True, text=True)
        self.assertEqual(r_dp8.returncode, 0, r_dp8.stderr)
        self.assertIn("cake_kv=1", r_dp8.stdout)
        self.assertIn("p4_comm=1", r_dp8.stdout)
        self.assertIn("oasp_kv_pin=1", r_dp8.stdout)
        self.assertIn("fp8_gemv=0", r_dp8.stdout)
        self.assertIn("--stream-interval 1", r_dp8.stdout)
        self.assertIn("--tokenizer-worker-num 1", r_dp8.stdout)
        self.assertIn("--enable-priority-scheduling", r_dp8.stdout)
        self.assertNotIn("--schedule-policy shortest-prefill-first", r_dp8.stdout)
        self.assertNotIn("--cuda-graph-backend-prefill breakable", r_dp8.stdout)

        # 2. DP8 SPF mode: never mixes shortest-prefill-first with --enable-priority-scheduling
        r_spf = subprocess.run(
            [sys.executable, launcher, "--mode", "dp8", "--schedule-policy", "shortest-prefill-first", "--dry-run"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_spf.returncode, 0, r_spf.stderr)
        self.assertIn("--schedule-policy shortest-prefill-first", r_spf.stdout)
        self.assertNotIn("--enable-priority-scheduling", r_spf.stdout)

        # 3. TP8 / perf low-concurrency mode: GEMV ON, CakeMix/P4 DP comm OFF
        for alias in ("tp8", "perf"):
            r_tp8 = subprocess.run([sys.executable, launcher, "--mode", alias, "--dry-run"], capture_output=True, text=True)
            self.assertEqual(r_tp8.returncode, 0, r_tp8.stderr)
            self.assertIn("fp8_gemv=1", r_tp8.stdout)
            self.assertIn("oasp_kv_pin=1", r_tp8.stdout)
            self.assertNotIn("--attn-dp-size", r_tp8.stdout)

        # 4. DP2 / throughput dual-NUMA isolated mode: --dp 2 --tp 4 --ep-size 4 + GEMV + OASP
        for alias in ("dp2", "throughput"):
            r_dp2 = subprocess.run([sys.executable, launcher, "--mode", alias, "--dry-run"], capture_output=True, text=True)
            self.assertEqual(r_dp2.returncode, 0, r_dp2.stderr)
            self.assertIn("--dp 2", r_dp2.stdout)
            self.assertIn("--tp 4", r_dp2.stdout)
            self.assertIn("--ep-size 4", r_dp2.stdout)
            self.assertIn("fp8_gemv=1", r_dp2.stdout)
            self.assertIn("oasp_kv_pin=1", r_dp2.stdout)
            self.assertNotIn("--attn-dp-size", r_dp2.stdout)

    def test_dynamic_oasp_routing_and_controller_present(self):
        http_src = (SGLANG_PY / "srt/entrypoints/http_server.py").read_text()
        self.assertIn("def _resolve_oasp_target_dp_rank", http_src)
        self.assertIn("x-data-parallel-rank", http_src)
        self.assertIn("routed_dp_rank=target_dp", http_src)
        self.assertIn('@app.post("/v1/oasp/chat")', http_src)
        self.assertTrue((SGLANG_PY / "srt/entrypoints/oasp_ctx_store.py").is_file())

        sgl_rs = (ROOT / "src/sglang.rs").read_text()
        self.assertIn("x-data-parallel-rank", sgl_rs)
        self.assertIn("v1/oasp/chat", sgl_rs)

        dp_router = (ROOT / "src/dp_router.rs").read_text()
        self.assertIn("select_target_dp", dp_router)
        self.assertIn("cold_burst_spreads_across_all_dp8_ranks", dp_router)

        ctl = ROOT / "scripts/ominix-cuda-ctl.sh"
        self.assertTrue(ctl.is_file())
        r_ctl = subprocess.run(["bash", "-n", str(ctl)], capture_output=True, text=True)
        self.assertEqual(r_ctl.returncode, 0, r_ctl.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
