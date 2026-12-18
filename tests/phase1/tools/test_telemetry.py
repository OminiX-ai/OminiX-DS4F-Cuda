"""Standalone offline checks for GPU evidence, including interference and missing rows."""
import json
from pathlib import Path
from unittest.mock import patch
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'ops/phase1'))
import telemetry, report


class EvidenceTests(unittest.TestCase):
    def test_ownership_and_activity(self):
        gpus=[list(map(str,(i,90+i,12000,180,300,1810,55))) for i in reversed(range(8))]
        owned=dict(own_compute=list(range(8)),other_compute=[],used_MiB=[12000]*8)
        with patch.object(telemetry,'snapshot',return_value=owned),patch.object(telemetry,'query',return_value=gpus):
            r=telemetry.capture('p1-test-1',dict(agent={}))
            self.assertEqual(r['stage'],'http')
            self.assertEqual(r['utilization.gpu'],list(range(90,98)))
            self.assertEqual(telemetry.capture('test',dict(agent={},http=[]))['stage'],'oasp')
            gpus.pop()
            with self.assertRaises(ValueError):
                telemetry.capture('test',{})
        with tempfile.TemporaryDirectory() as path:
            log=Path(path)/'gpu.jsonl'
            self.assertIsNone(report.activity(log))
            fixtures=[r,r|dict(stage='cleanup'),r|dict(other_compute=[4]),r|{'utilization.gpu':[None]+[90]*7}]
            log.write_text(''.join(json.dumps(v)+'\n' for v in fixtures)+'{')
            self.assertEqual(report.activity(log),dict(samples=3,busy=1,foreign=1,incomplete=1))

    def test_do_not_poll_other_tasks(self):
        with patch.object(telemetry,'capture') as poll:
            for phase,key in [('WAIT_GPU','p1-b0-1'),('RUNNING','other'),('REVIEW','p1-b0-1')]:
                telemetry.observe(dict(phase=phase,current=dict(id=key)))
            poll.assert_not_called()


if __name__=='__main__':
    unittest.main()

