from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import bts_verified_month as month
import bts_workbench as workbench


class ExactMonth(unittest.TestCase):
    def test_review_names_predeclared_scope_and_exact_relationship(self):
        path = Path(month.__file__).with_name('reference') / 'BTS-2026-09-REVIEW.json'
        review = json.loads(month.read_pinned(path, month.REVIEW_HASH, 32768))
        self.assertEqual((review['selected_projection_rows'], review['directional_routes'],
                          review['observed_reporting_carriers'], review['calendars_days']),
                         (6798, 12, 6, 30))
        self.assertTrue(review['full_month_archive_counts']['archive_scheduled_equals_publication_value'])
        self.assertTrue(review['full_month_archive_counts']['archive_cancelled_equals_publication_value'])
        for i in review['airport_published_denominator_check'].values():
            self.assertEqual(i['scheduled_minus_reported_arrivals_uninterpreted'], 0)
            self.assertLess(i['completed_minus_reported_arrivals_uninterpreted'], 0)

    def test_missing_changed_and_symlinked_input_refused_without_fetch(self):
        with TemporaryDirectory() as d:
            base = Path(d)
            with self.assertRaisesRegex(ValueError, 'regular local'):
                month.load(base)
            p = base / month.FILENAME
            p.write_bytes(b'unaudited')
            with self.assertRaisesRegex(ValueError, 'differs'):
                month.load(base)
            p.unlink()
            raw = base / 'raw'
            raw.write_bytes(b'unaudited')
            p.symlink_to(raw)
            with self.assertRaisesRegex(ValueError, 'regular local'):
                month.load(base)

    def test_date_sensitivity_only_for_reviewed_source_scope(self):
        b = workbench.demo_bytes()
        r = workbench.assessment(b, 'fictional', '2024-06-01')
        self.assertNotIn('holdout_date_sensitivity', r)
        actual_path = Path(month.__file__).with_name('reference')/'BTS-2026-09-REVIEW.json'
        fixture_review = json.loads(actual_path.read_bytes())
        labelled_private_demo = workbench.assessment(b, 'official-month-projected', '2024-06-01',
                                                     official_receipt=fixture_review)
        s = labelled_private_demo['holdout_date_sensitivity']
        self.assertGreater(s['observed_dates'], 1)
        self.assertEqual(s['rows'], labelled_private_demo['test_combined']['raw']['rows'])
        self.assertAlmostEqual(s['flight_weighted_brier']['raw'],
                               labelled_private_demo['test_combined']['raw']['brier'], places=6)
        self.assertNotIn('confidence_interval', s)


if __name__=='__main__':
    unittest.main()
