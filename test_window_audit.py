from dataclasses import replace
from datetime import date
import unittest

import bts_workbench as w
import window_audit as a

class FrozenSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=w.demo_bytes()
        cls.rows=w.parse(cls.raw,date(2024,6,1))
        cls.source=w.assessment(cls.raw,'fictional','2024-06-01')['source']
        a0=w.assessment(cls.raw,'fictional','2024-06-01')['folds'][-1]['dates']
        vals=[d for k in a.SETS for d in a0[k]]
        cls.base=dict(zip(a.CONTROL_KEYS,vals))

    def trial(self, choices=None, rows=None):
        return a.trial(w,rows if rows is not None else self.rows,self.source,choices or {},self.base)

    def test_split_capacity_and_denom(self):
        r=self.trial()
        assert r['metrics']
        for b in r['blocks']:
            self.assertLessEqual(b['observed_days'],b['days'])
            self.assertEqual(b['imported_rows'],sum(b[k] for k in w.REASONS))
        h=r['blocks'][2]['labelled']
        self.assertEqual(r['metrics']['calibrated']['rows'],h)
        self.assertTrue(all(sum(x[k] for k in ('unseen','sparse','supported'))==h for x in r['support']))
        self.assertEqual(sum(v['n'] for v in r['calibration_bins'].values()),r['blocks'][1]['labelled'])

    def test_daily_calendar_reconciles_and_embargo_outcomes_are_hidden(self):
        r=self.trial()
        self.assertGreaterEqual(r['embargo']['dates'],2)
        for block in r['blocks']:
            dated=[d for d in r['calendar'] if d['role']==block['name']]
            self.assertEqual(len(dated),block['days'])
            self.assertEqual(sum(x['imported_rows'] for x in dated),block['imported_rows'])
            self.assertEqual(sum(x['labelled'] for x in dated),block['labelled'])
            self.assertEqual(sum(x['late15'] for x in dated),block['late15'])
        embargo=[d for d in r['calendar'] if d['role']=='embargo']
        self.assertTrue(all(d['late15'] is None and not d['eligible_for_role'] for d in embargo))
        self.assertEqual(sum(d['imported_rows'] for d in embargo),r['embargo']['excluded_scoped_rows'])
        empty=self.trial({'origin':'NONEXIST'})
        self.assertTrue(any(x['coverage']=='No imported rows in selected scope' for x in empty['calendar']))
        self.assertIsNone(empty['metrics'])

    def test_holdout_label_perturbation_cannot_change_frozen_state(self):
        before=self.trial()
        after=self.trial(rows=[replace(x,late=1-x.late) if x.status=='labelled' and self.base['ho0']<=str(x.schedule.when)<=self.base['ho1'] else x for x in self.rows])
        self.assertEqual(before['model_sha256'],after['model_sha256'])
        self.assertEqual(before['calibration_bins'],after['calibration_bins'])
        self.assertEqual(before['support'],after['support'])
        self.assertNotEqual(before['metrics'],after['metrics'])
        self.assertNotEqual(a.token(before),a.token(after))

    def test_degenerate_holdout_does_not_remove_unchanged_earlier_state(self):
        before=self.trial()
        after=self.trial(rows=[replace(x,late=0) if x.status=='labelled' and self.base['ho0']<=str(x.schedule.when)<=self.base['ho1'] else x for x in self.rows])
        self.assertEqual(before['model_sha256'],after['model_sha256'])
        self.assertEqual(before['calibration_bins'],after['calibration_bins'])
        self.assertIsNone(after['metrics'])
        self.assertTrue(any('Holdout scoring withheld' in s for s in after['warnings']))
        html=a.page(after,dict(origin=(),dest=(),carrier=()))
        self.assertIn(before['model_sha256'],html)
        self.assertIn('No later metric is released',html)

    def test_calibration_label_perturbation_changes_fingerprint(self):
        before=self.trial()
        after=self.trial(rows=[replace(x,late=1-x.late) if x.status=='labelled' and self.base['ca0']<=str(x.schedule.when)<=self.base['ca1'] else x for x in self.rows])
        self.assertNotEqual(before['model_sha256'],after['model_sha256'])
        self.assertEqual(before['support'],after['support'])
        self.assertEqual(before['metrics']['raw'],after['metrics']['raw'])

    def test_no_overlap_or_no_gap_and_empty_scope(self):
        for bad in ({'ho0':self.base['ca1']},{'ca0':'2024-06-01'},{'tr0':self.base['tr1']}):
            with self.subTest(bad=bad),self.assertRaises(ValueError): self.trial(bad)
        r=self.trial({'origin':'NONEXIST'})
        self.assertIsNone(r['model_sha256'])
        self.assertIsNone(r['metrics'])
        self.assertIn('inadequate',r['warnings'][0])

if __name__=='__main__': unittest.main()
