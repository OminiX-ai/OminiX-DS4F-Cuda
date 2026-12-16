import unittest
from repetition_score import repetition_summary
from repetition_score import SCORE_METRICS, score as campaign_score


def score(cells, base):
    return cells['value'] / base['value'], {}


class RepetitionTests(unittest.TestCase):
    def summary(self, records):
        return repetition_summary(records, {'value': 1}, score)

    def test_one_plus_two_repetitions_are_three_samples(self):
        result = self.summary([
            {'id': 'first', 'score': 9, 'reps_raw': [{'value': 1.2}]},
            {'id': 'confirm', 'score': 8, 'reps_raw': [{'value': 1.0}, {'value': 1.1}]},
        ])
        self.assertEqual(result['n_reps'], 3)
        self.assertEqual(result['confirmed_score'], 1.1)

    def test_even_sample_count_uses_middle_average(self):
        result = self.summary([{'reps_raw': [{'value': 1}, {'value': 2}]}])
        self.assertEqual(result['confirmed_score'], 1.5)

    def test_aggregate_score_is_not_a_repetition(self):
        result = self.summary([{'score': 5}])
        self.assertIsNone(result['confirmed_score'])
        self.assertEqual(result['n_reps'], 0)

    def test_invalid_repetition_blocks_confirmation(self):
        for value in (0, -1, float('nan'), float('inf')):
            with self.subTest(value=value):
                result = self.summary([{'reps_raw': [{'value': 1}, {'value': value}]}])
                self.assertIsNone(result['confirmed_score'])
                self.assertTrue(result['aggregation_errors'])

    def test_missing_metric_blocks_confirmation(self):
        self.assertIsNone(self.summary([{'reps_raw': [{}]}])['confirmed_score'])

    def test_empty(self):
        self.assertEqual(self.summary([])['n_reps'], 0)
        self.assertIsNone(self.summary([])['confirmed_score'])

    def test_campaign_score_uses_all_five_metrics(self):
        baseline, candidate = {}, {}
        for cell, metric, _ in SCORE_METRICS:
            baseline.setdefault(cell, {})[metric] = 10
            candidate.setdefault(cell, {})[metric] = 20
        self.assertEqual(campaign_score(candidate, baseline)[0], 2)
        candidate['agentx_c4'].pop('interactivity_p90')
        self.assertIsNone(campaign_score(candidate, baseline)[0])


if __name__ == '__main__':
    unittest.main()
