import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
ATOMIC_RUN = REPO_ROOT / "ops" / "phase1" / "atomic_run.sh"


class AtomicRunTest(unittest.TestCase):
    def test_success_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = subprocess.run(
                [
                    "bash",
                    str(ATOMIC_RUN),
                    "--run-id",
                    "p1-unit-ok-01",
                    "--work-root",
                    tmp,
                    "--no-gpu-check",
                    "--timeout",
                    "10",
                    "--",
                    "python3",
                    "-c",
                    "import os; print(os.environ['OMX_ATOMIC_RUN_ID'])",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stdout.strip(), "p1-unit-ok-01")
            meta = json.loads((Path(tmp) / ".phase1" / "records" / "p1-unit-ok-01" / "atomic.json").read_text())
            self.assertEqual(meta["status"], "ok")
            self.assertEqual(meta["exit_code"], 0)
            self.assertFalse(meta["timed_out"])

    def test_rejects_duplicate_run_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [
                "bash",
                str(ATOMIC_RUN),
                "--run-id",
                "p1-unit-dup-01",
                "--work-root",
                tmp,
                "--no-gpu-check",
                "--timeout",
                "10",
                "--",
                "true",
            ]
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            second = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(second.returncode, 2)
            self.assertIn("already exists", second.stderr)

    def test_timeout_kills_child_process_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "child.pid"
            script = (
                "import os, time; "
                f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
                "time.sleep(60)"
            )
            res = subprocess.run(
                [
                    "bash",
                    str(ATOMIC_RUN),
                    "--run-id",
                    "p1-unit-timeout-01",
                    "--work-root",
                    tmp,
                    "--no-gpu-check",
                    "--timeout",
                    "1",
                    "--kill-after",
                    "1",
                    "--",
                    "python3",
                    "-c",
                    script,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 124, res.stderr)
            meta = json.loads((Path(tmp) / ".phase1" / "records" / "p1-unit-timeout-01" / "atomic.json").read_text())
            self.assertTrue(meta["timed_out"])
            self.assertEqual(meta["status"], "timeout")
            self.assertTrue(pid_file.exists(), "child should have started before timeout")
            cpid = int(pid_file.read_text().strip())
            time.sleep(0.3)
            with self.assertRaises(ProcessLookupError):
                os.kill(cpid, 0)

    def test_concurrent_lock_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = subprocess.Popen(
                [
                    "bash",
                    str(ATOMIC_RUN),
                    "--run-id",
                    "p1-unit-lock-01",
                    "--work-root",
                    tmp,
                    "--no-gpu-check",
                    "--timeout",
                    "10",
                    "--",
                    "python3",
                    "-c",
                    "import time; time.sleep(3)",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                lock_file = Path(tmp) / ".phase1" / "records" / "p1-unit-lock-01" / "atomic.json"
                deadline = time.monotonic() + 3
                while not lock_file.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                second = subprocess.run(
                    [
                        "bash",
                        str(ATOMIC_RUN),
                        "--run-id",
                        "p1-unit-lock-02",
                        "--work-root",
                        tmp,
                        "--no-gpu-check",
                        "--timeout",
                        "5",
                        "--",
                        "true",
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(second.returncode, 2)
                self.assertIn("another atomic_run", second.stderr)
            finally:
                first.send_signal(signal.SIGTERM)
                first.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
