"""Checks for the private GPU evidence channel. No real credentials required."""
from pathlib import Path
import tempfile
import json
import io
import zipfile
import unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"ops/phase1"))
import arena_mirror as sync
import arena_report


class Mirror(unittest.TestCase):
    def test_smoke_and_http_transfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            src=base/"source"
            dst=base/arena_report.CAMPAIGN/"g1"
            exp=src/"p1-b0-seed-12"/"http"
            exp.mkdir(parents=True)
            (src/"plan.json").write_text(json.dumps(dict(campaign=arena_report.CAMPAIGN,start=10,phase="RUNNING",epoch=12,prior_epoch=10)))
            (src/"private.key").write_text("omitted")
            (exp/"requests.jsonl").write_text("{}\nunfinished")
            (exp/"load.json").write_text("{}")
            (exp/"summary.json").symlink_to(src/"private.key")
            data=sync.make_archive(src)
            self.assertEqual(sync.accept_archive(data,dst),"RUNNING")
            receipt=json.loads((dst/"receipt.json").read_text())
            self.assertEqual(len(receipt["sha256"]),3)
            self.assertEqual((dst/"records"/exp.relative_to(src)/"requests.jsonl").read_text(),"{}\n")
            html=arena_report.page(dst/"records")
            self.assertIn("arena-gpu1",html)
            self.assertNotIn("p1-b0-2",html)
            with self.assertRaises(ValueError):
                sync.accept_archive(data,base/"unrelated"/"g1")

    def test_untrusted_path(self):
        payload=io.BytesIO()
        with zipfile.ZipFile(payload,"w") as z:
            z.writestr("../bad","sample")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                sync.accept_archive(payload.getvalue(),Path(tmp)/"g1")

