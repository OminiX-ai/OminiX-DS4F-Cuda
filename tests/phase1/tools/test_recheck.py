"""Offline safety checks for the optional rerun and paired reporting."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'ops/phase1'))
import report, recheck


class RecheckTests(unittest.TestCase):
    def test_rearm_only_an_eligible_failure(self):
        with TemporaryDirectory() as d:
            db=Path(d)/'plan.json'
            def switch(op,unit):
                if unit=='plan':
                    db.write_text(json.dumps(dict(calibration={'seed':1214})))
            for phase,eligible,count in [('BLOCKED',None,0),('PAUSED',True,0),('BLOCKED',True,2)]:
                db.write_text(json.dumps(dict(phase=phase)))
                with patch.multiple(recheck, DB=db, calibration_sources=lambda *_:eligible,active=lambda _:False), \
                     patch.object(recheck,'switch',side_effect=switch) as log:
                    recheck.main()
                    self.assertEqual(log.call_count,count)

    def test_no_mixed_pair(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            def record(key,token,seed):
                (root/key).mkdir(exist_ok=True)
                x=dict(tokens=[10,token],id='plain',tokenize=True,actual=True,prompt_ids=[3])
                m=dict(length=512,concurrency=1,inputs='abc',sent=16,peak_inflight=1,tok_s=120)
                data=dict(id=key,checks=[x]*5,ok=True,unit='phase1-engine',profile='quick',
                    optimizations=dict(flags=dict(random_seed=seed)),http=[m],oasp=dict(metrics=[m]))
                (root/key/'result.json').write_text(json.dumps(data))
            record('p1-b0-4',11,42)
            record('p1-b1-5',12,43)
            record('p1-b0-seed-7',13,1214)
            self.assertTrue(all(x['pct'] is None for x in report.collect(root)['matched']))
            record('p1-b1-seed-8',13,1214)
            report_data=report.collect(root)
            self.assertEqual([x['pct'] for x in report_data['matched']],[None,None,0,0])
            self.assertEqual({row[3] for row in report_data['mismatches']},{2})


if __name__=='__main__':
    unittest.main()
