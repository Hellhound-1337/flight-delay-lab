from html import unescape
import re
import unittest
from urllib.parse import parse_qs,urlsplit

import bts_workbench as w

class ScopeContinuity(unittest.TestCase):
    def setUp(self):
        self.start=dict(origin='XAA',dest=None,carrier='ZX',start='2024-02-01',end='2024-04-01')

    def test_partial_preserves_and_explicit_blank_clears_only_target_field(self):
        self.assertEqual(w.scope_query('format=json',self.start)[0],self.start)
        accepted=w.scope_query('origin=&compare_destination=XDD&format=json',self.start)[0]
        self.assertEqual(accepted,{**self.start,'origin':None})
        self.assertEqual(w.scope_query('origin=XDD',self.start)[0],{**self.start,'origin':'XDD'})
        for invalid in ('origin=ORD&origin=DEN','extra=yes','format=bogus'):
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):w.scope_query(invalid,self.start)

    def test_operator_windows_are_explicit_bounded_and_partial(self):
        launch={**self.start,'train_days':14,'cal_days':5,'test_days':3,'folds':4}
        effective,_,_=w.scope_query('cal_days=7&folds=2',launch)
        self.assertEqual(effective,{**launch,'cal_days':7,'folds':2})
        for invalid in ('cal_days=2','test_days=','train_days=181','folds=0','folds=1&folds=2','folds=1.0'):
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):w.scope_query(invalid,launch)

    def test_rendered_export_and_audit_both_keep_effective_zero_or_defined_scope(self):
        # Demo's bounds choose an explicitly unfiltered primary origin even if launch would otherwise restrict.
        result=w.assessment(w.demo_bytes(),'fictional','2024-06-01',dest='XDD')
        markup=w.markup(result,live_controls=True)
        exported=unescape(re.search(r'href="([^"]+)">Export aggregate JSON for this exact scope',markup)[1])
        got=w.scope_query(urlsplit(exported).query,self.start)[0]
        self.assertIsNone(got['origin'])
        self.assertEqual(got['dest'],'XDD')
        self.assertIsNone(got['carrier'])
        self.assertEqual(got['train_days'],14)
        self.assertEqual(got['cal_days'],5)
        self.assertEqual(got['test_days'],5)
        self.assertEqual(got['folds'],3)
        link=w.audit_from_scope(result)
        q=parse_qs(urlsplit(link).query,keep_blank_values=True)
        self.assertEqual(q['origin'],[''])
        self.assertEqual(q['destination'],['XDD'])
        self.assertEqual(q['ca0'],[result['folds'][-1]['dates']['calibration'][0]])
        self.assertEqual(q['ho1'],[result['folds'][-1]['dates']['holdout'][1]])

if __name__=='__main__': unittest.main()
