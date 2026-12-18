"""Offline regression tests for phase-one report evidence."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'ops/phase1'))
import report


class ReportTests(unittest.TestCase):
    def test_same_prompts_different_generations(self):
        def trial(name, token):
            return dict(id=name, checks=[
                dict(id=str(i), prompt_ids=[i], tokens=[token]) for i in range(5)
            ])
        left, right = trial('b0', 1), trial('b1', 2)
        result = report.compare_checks(left, right)
        self.assertEqual((result['inputs'], result['outputs'], result['complete']), (5, 0, True))
        self.assertEqual(report.compare_checks(left, left)['outputs'], 5)
        left['checks'][0]['tokens'] = []
        self.assertEqual(report.compare_checks(left, left)['outputs'], 4)
        right['checks'].pop()
        self.assertFalse(report.compare_checks(left, right)['complete'])

    def test_review_only_describes_matching_plan(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(report, 'OUT', Path(tmp)):
            data = Path(tmp) / 'g1'
            data.mkdir()
            self.assertFalse(report.collect(data)['review'])
            plan = data / 'plan.json'
            plan.write_text('{"epoch": 8}')
            snapshot = dict(plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest())
            (Path(tmp) / 'review.json').write_text(json.dumps(snapshot))
            self.assertEqual(report.collect(data)['review'], snapshot)
            plan.write_text('{"epoch": 9}')
            self.assertFalse(report.collect(data)['review'])
            report.render()
            html = (Path(tmp) / 'index.html').read_text()
            self.assertIn('id="tasks"', html)
            self.assertNotIn('/*DATA*/', html)


if __name__ == '__main__':
    unittest.main()
