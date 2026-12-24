"""0-GPU unit tests for SM120 Phase 3/4/5 hierarchical comm & routed-MXFP8 gather wiring."""
import ast
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestSm120P2CommWiring(unittest.TestCase):
    def test_moe_transport_cuda_path_calls_sm120_routed_mxfp8(self):
        src = (ROOT / "sglang-opt/python/sglang/srt/models/deepseek_common/moe_transport.py").read_text()
        tree = ast.parse(src)
        found_else_sm120 = False
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "_is_hip":
                body_src = "\n".join(ast.unparse(stmt) for stmt in node.body)
                else_src = "\n".join(ast.unparse(stmt) for stmt in node.orelse)
                if "routed_mxfp8_gather_applies" in body_src:
                    self.assertNotIn("sm120_routed_mxfp8_gather_applies", body_src)
                    self.assertIn("sm120_routed_mxfp8_gather_applies", else_src)
                    found_else_sm120 = True
        self.assertTrue(found_else_sm120, "sm120_routed_mxfp8_gather_applies must be in CUDA (else) branch")

    def test_sm120_p2_comm_defines_phase4_workspaces(self):
        src = (ROOT / "sglang-opt/python/sglang/srt/distributed/device_communicators/sm120_p2_comm.py").read_text()
        tree = ast.parse(src)
        cls_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
        self.assertIn("PinnedShmPairWorkspace", cls_names)
        self.assertIn("IntraNumaSparseIpcWorkspace", cls_names)
        self.assertIn("IntraNumaSparseIpcAgWorkspace", cls_names)

    def test_unified_launcher_max_context_262144_dry_run(self):
        for extra in [
            ["--mode", "dp8"],
            ["--mode", "tp8"],
        ]:
            cmd = [
                sys.executable,
                str(ROOT / "scripts/launch_unified_ds4f.py"),
                "--model-path", "/tmp",
                "--context", "262144",
                "--dry-run",
                *extra,
            ]
            r = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{cmd} failed: {r.stderr}")
            self.assertIn("--context-length 262144", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
