"""Tests cover parsing, read-only model inspection, and capacity hand examples."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("preflight", ROOT / "scripts/preflight.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PreflightTests(unittest.TestCase):
    def test_qwen_06b_two_session_kv_hand_calculation(self):
        self.assertEqual(module.dense_kv_bytes(28,8,128,2,2048,2),469762048)
        self.assertEqual(module.dense_kv_bytes(28,8,128,2,2048,2) / 2**30,0.4375)

    def test_qwen_4b_two_session_kv_hand_calculation(self):
        self.assertEqual(module.dense_kv_bytes(36,8,128,2,4096,2),1207959552)
        self.assertEqual(module.dense_kv_bytes(36,8,128,2,4096,2) / 2**30,1.125)

    def test_invalid_capacity_input_is_rejected(self):
        with self.assertRaises(ValueError):
            module.dense_kv_bytes(28,8,128,2,0,2)

    def test_gpu_query_units_and_capability_are_preserved(self):
        gpu=module.parse_gpus("0, NVIDIA GeForce RTX 3090, 24576, 9085, 590.48.01, 8.6\n")[0]
        self.assertEqual(gpu["memory_free_mib"],9085)
        self.assertEqual(gpu["compute_capability"],"8.6")
        self.assertEqual(gpu["driver"],"590.48.01")

    def test_gpu_query_failure_shape_does_not_become_ready(self):
        with self.assertRaises(ValueError):
            module.parse_gpus("NVIDIA driver not available")
        self.assertEqual(module.parse_gpus(""),[])

    def test_meminfo_kib_is_converted_to_bytes(self):
        result=module.parse_meminfo("MemTotal: 32765508 kB\nMemAvailable: 1000 kB\nCached: 20 kB")
        self.assertEqual(result["MemTotal_bytes"],32765508*1024)
        self.assertEqual(result["MemAvailable_bytes"],1024000)
        self.assertNotIn("Cached_bytes",result)

    def test_missing_project_probe_does_not_create_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            missing=Path(directory)/"not-created"/"project"
            self.assertEqual(module.existing_parent(missing),Path(directory))
            self.assertFalse(missing.parent.exists())

    def test_model_inspection_reads_config_and_sizes_without_loading_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"config.json").write_text(json.dumps({"model_type":"qwen3","num_hidden_layers":28}))
            (root/"model.safetensors").write_bytes(b"12345678")
            result=module.model_inventory(root)
            self.assertEqual(result["config"]["model_type"],"qwen3")
            self.assertEqual(result["safetensors_total_bytes"],8)
            self.assertFalse(result["weights_loaded"])
            self.assertFalse(result["weight_hashes_computed"])
            self.assertEqual(len(result["config_sha256"]),64)

    def test_missing_model_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            result=module.model_inventory(Path(directory)/"missing")
            self.assertFalse(result["exists"])
            self.assertFalse(result["weights_loaded"])

    def test_invalid_model_config_is_recorded_not_assumed_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory)/"config.json").write_text("broken")
            self.assertIn("config_error",module.model_inventory(directory))


if __name__ == "__main__":
    unittest.main()
