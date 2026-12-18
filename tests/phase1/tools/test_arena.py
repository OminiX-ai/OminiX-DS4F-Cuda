"""Offline Linux integration tests for container process isolation."""
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"ops/phase1"))
import arena_runtime as runtime
import resources


@unittest.skipUnless(sys.platform == "linux" and hasattr(os, "pidfd_open"), "Linux pidfd")
class ArenaTests(unittest.TestCase):
    def test_isolation_duplicate_and_stop(self):
        with tempfile.TemporaryDirectory() as td, patch.object(runtime, "P", Path(td)), patch.dict(os.environ, OMX_ARENA="1"):
            path = Path(td)
            (path/"run").mkdir()
            name = "phase1-engine"
            peer = subprocess.Popen(["sleep","30"])
            cmd = ["sleep","30"]
            try:
                pid = runtime.spawn(name,cmd,path/"job.log")
                self.assertEqual(runtime.mainpid(name),pid)
                self.assertTrue(runtime.owns(name,pid))
                self.assertFalse(runtime.owns(name,peer.pid))
                with self.assertRaises(RuntimeError):
                    runtime.spawn(name,cmd,path/"collision.log")
                cards = [[str(i),str(i),"4096"] for i in range(8)]
                jobs = [[str(i),str(pid)] for i in range(8)]
                with patch.object(resources,"query",side_effect=[cards,jobs]):
                    self.assertEqual(resources.verify(name,dict(tp_size=8,ep_size=8))["own_compute"],list(range(8)))
                with patch.object(resources,"query",side_effect=[cards,jobs+[["2",str(peer.pid)]]]):
                    with self.assertRaises(RuntimeError):
                        resources.verify(name,dict(tp_size=8,ep_size=8))
                runtime.stop(name)
                self.assertFalse(runtime.mainpid(name))
                self.assertIsNone(peer.poll())
            finally:
                runtime.stop(name)
                peer.terminate()
                peer.wait()

    def test_reject_invalid_unit(self):
        with self.assertRaises(ValueError):
            runtime.marker("../agent")


if __name__=="__main__":
    unittest.main()

