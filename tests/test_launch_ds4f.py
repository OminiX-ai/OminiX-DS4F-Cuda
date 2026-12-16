"""No GPU. Inspect the command and import roots passed to a recording interpreter."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "OminiX-ds4f-SGLang-base"


class LaunchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = Path(tmp.name)
        (p / "config.json").write_text("{}")
        binary = p / "capture"
        binary.write_text("""#!/usr/bin/env python3
import json, os, sys
print(json.dumps([os.getcwd(), os.environ['PYTHONPATH'].split(':')[0], sys.argv[1:],
    os.environ.get('SGLANG_ENABLE_PCIE_IPC_ALLREDUCE'), os.environ.get('NCCL_P2P_READ_ENABLE'),
    os.environ.get('SGLANG_INT8_AG_ALLREDUCE_MIN_TOKENS')]))
""")
        binary.chmod(0o700)
        self.env = dict(os.environ, DEEPSEEK_MODEL_PATH=str(p), SGLANG_PYTHON=str(binary),
                        SGLANG_INT8_AG_ALLREDUCE_MIN_TOKENS="769", PYTHONDONTWRITEBYTECODE="1")
        self.env.pop("DEEPSEEK_PROJECT_ROOT", None)
        self.env.pop("SGLANG_BASE_ROOT", None)

    def launch(self, *args):
        return json.loads(subprocess.check_output(args, env=self.env, cwd="/tmp"))

    def test_optimized_and_base_are_distinct(self):
        for option, expected, port in [("opt", ROOT/"sglang-opt", "31010"), ("base", BASE, "31000")]:
            with self.subTest(option=option):
                cwd, pythonpath, argv, ar, read, int8 = self.launch(
                    sys.executable, ROOT/"scripts/start_ds4f.py", "--engine", option)
                self.assertEqual((cwd, pythonpath), (str(expected), str(expected/"python")))
                self.assertEqual(argv[argv.index("--port")+1],port)
                self.assertIn("--enable-cache-report",argv)
                self.assertEqual([ar, read, int8], [None, None, None])

    def test_optional_a05(self):
        result = self.launch(sys.executable,ROOT/"scripts/start_ds4f.py","--engine","base","--a05")
        self.assertEqual(result[-3:],["1","1",None])

    def test_baseline_checkout(self):
        cwd, pythonpath, args, *_ = self.launch("bash",BASE/"scripts/sglang_repro/start_sglang_official_rtx6000.sh")
        self.assertEqual((cwd,pythonpath), (str(BASE), str(BASE/"python")))
        self.assertEqual(args[args.index("--tp")+1],"8")
        self.assertEqual(args[args.index("--ep-size")+1],"8")
