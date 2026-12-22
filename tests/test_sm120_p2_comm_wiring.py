"""0-GPU unit tests for Step 1: CUDA routed-MXFP8 gather fix & Sm120HierarchicalReduceScatter wiring."""
import ast
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestSm120P2CommWiring(unittest.TestCase):
    def test_moe_transport_cuda_path_calls_sm120_routed_mxfp8_and_hier_rs(self):
        src = (ROOT / "sglang-opt/python/sglang/srt/models/deepseek_common/moe_transport.py").read_text()
        tree = ast.parse(src)
        # Ensure sm120_routed_mxfp8_gather_applies is NOT trapped inside `if _is_hip:`
        # Find the `if _is_hip:` block inside MoeRowTransport.__init__
        found_else_sm120 = False
        found_hier_rs = "Sm120HierarchicalReduceScatter" in src
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "_is_hip":
                body_src = "\n".join(ast.unparse(stmt) for stmt in node.body)
                else_src = "\n".join(ast.unparse(stmt) for stmt in node.orelse)
                if "routed_mxfp8_gather_applies" in body_src:
                    self.assertNotIn("sm120_routed_mxfp8_gather_applies", body_src)
                    self.assertIn("sm120_routed_mxfp8_gather_applies", else_src)
                    found_else_sm120 = True
        self.assertTrue(found_else_sm120, "sm120_routed_mxfp8_gather_applies must be in CUDA (else) branch")
        self.assertTrue(found_hier_rs, "Sm120HierarchicalReduceScatter must be wired in moe_transport.py")

    def test_sm120_p2_comm_defines_hierarchical_rs(self):
        src = (ROOT / "sglang-opt/python/sglang/srt/distributed/device_communicators/sm120_p2_comm.py").read_text()
        tree = ast.parse(src)
        cls_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
        self.assertIn("PinnedShmPairWorkspace", cls_names)
        self.assertIn("IntraNumaSparseIpcWorkspace", cls_names)
        self.assertIn("Sm120HierarchicalReduceScatter", cls_names)

    def test_environ_and_start_ds4f_enable_p2_comm_rs_on_dp8(self):
        env_src = (ROOT / "sglang-opt/python/sglang/srt/environ.py").read_text()
        self.assertIn("SGLANG_ENABLE_SM120_P2_COMM_RS", env_src)
        start_src = (ROOT / "scripts/start_ds4f.py").read_text()
        self.assertIn("SGLANG_ENABLE_SM120_P2_COMM_RS", start_src)

    def test_start_ds4f_max_context_262144_dry_run_both_engines(self):
        for engine, extra in [
            ("base", []),
            ("opt", ["--sm120-opt-profile"]),
            ("opt", ["--sm120-opt-profile", "--attention-dp", "8", "--dp-lm-head"]),
        ]:
            cmd = [
                sys.executable,
                str(ROOT / "scripts/start_ds4f.py"),
                "--engine", engine,
                "--model-path", "/tmp",
                "--context", "262144",
                "--chunk", "8192",
                "--running", "128",
                "--decode-bs", "128",
                "--dry-run",
                *extra,
            ]
            # Dry-run requires sglang-opt or base checkout; skip base if absent on C0
            r = subprocess.run(cmd, capture_output=True, text=True)
            if engine == "base" and "missing SGLang checkout" in r.stderr:
                continue
            self.assertEqual(r.returncode, 0, f"{cmd} failed: {r.stderr}")
            self.assertIn("--context-length 262144", r.stdout)
            self.assertIn("--max-running-requests 128", r.stdout)
            self.assertIn("--cuda-graph-max-bs-decode 128", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
