import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bts_workbench as workbench
import published_context


class PublishedReference(unittest.TestCase):
    def test_exact_published_denominators_and_not_frame(self):
        r = published_context.load_context()
        self.assertEqual(r['period'], '2026-09')
        self.assertEqual([(a['airport'], a['reported_arrivals']) for a in r['airports']],
                         [('ATL', 25422), ('DEN', 27024), ('DFW', 26382), ('ORD', 32290)])
        self.assertEqual(r['airport_arrivals_sum_for_four_airports_only'], 111118)
        self.assertEqual(r['system'], {'page': 29, 'airports': 353, 'scheduled': 570266, 'cancelled': 4864})
        self.assertEqual(r['system_cancellation_pct_computed'], '0.853')
        for label in ('can_be_used_as_frame', 'can_support_flight_holdout', 'representativeness_verified'):
            self.assertIs(r[label], False)

    def test_tampered_and_missing_context_withheld_without_replay_effect(self):
        original = published_context.load_context()
        raw = (Path(published_context.__file__).with_name('reference') / 'atcr-2026-09.json').read_bytes()
        with self.assertRaises(ValueError):
            published_context.context(raw + b' ')
        with tempfile.TemporaryDirectory() as d:
            with patch.object(published_context, '__file__', str(Path(d) / 'some.py')):
                self.assertIsNone(workbench.reviewed_monthly_context())
        model = {'source': 'an unrelated archive', 'fit': [1, 2], 'score': 0.3}
        frozen = json.dumps(model, sort_keys=True)
        shown = published_context.attach_context(model, original)
        self.assertIs(shown.pop('published_aggregate_context'), original)
        self.assertEqual(json.dumps(shown, sort_keys=True), frozen)
        withheld = published_context.attach_context(model, None)
        self.assertEqual(withheld.pop('published_aggregate_context_status'), 'unavailable')
        self.assertEqual(json.dumps(withheld, sort_keys=True), frozen)
        self.assertEqual(json.dumps(model, sort_keys=True), frozen)


if __name__ == '__main__':
    unittest.main()
