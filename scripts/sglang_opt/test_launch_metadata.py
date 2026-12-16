import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import common


class LaunchMetadataTests(unittest.TestCase):
    def test_key_is_private_and_absent_from_serialized_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(common, 'OUT', root / 'output'):
                key = common.admin_key()
                self.assertEqual((root / 'output/.admin_key').stat().st_mode & 0o777, 0o600)
                metadata = common.write_engine_cmd(root / 'launch', {'src': 'baseline'}, 31010, root / 'engine.log')
                self.assertNotIn(key, json.dumps(metadata))
                launcher = root / 'launch/engine_cmd.sh'
                self.assertIn(key, launcher.read_text())
                self.assertEqual(launcher.stat().st_mode & 0o777, 0o600)



class FrozenSourceTests(unittest.TestCase):
    def test_subtree_export_does_not_add_git_state(self):
        import subprocess
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            pkg = root / "sglang-opt/python/sglang"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").write_text("# committed\n")
            (root / "outside").write_text("keep outside")
            def git(*args):
                return subprocess.check_output(["git","-C",str(root),*args], text=True)
            git("init","-q")
            git("add",".")
            git("-c","user.name=Test","-c","user.email=test@localhost",
                "-c","commit.gpgsign=false","commit","-q","-m","fixture")
            (pkg / "__init__.py").write_text("# local edit\n")
            with patch.object(common,"ROOT",root), patch.object(common,"RUNS_DIR",root/"snapshots"):
                sha, pythonpath = common.ensure_worktree("HEAD")
                self.assertEqual(sha,git("rev-parse","HEAD").strip())
                self.assertEqual(common.ensure_worktree("HEAD"), (sha,pythonpath))
                self.assertEqual((pythonpath/"sglang/__init__.py").read_text(),"# committed\n")
                self.assertFalse((pythonpath.parent/".git").exists())
                self.assertFalse((pythonpath.parent/"outside").exists())


if __name__ == '__main__':
    unittest.main()
