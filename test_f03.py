from dataclasses import replace
import unittest
import f03 as f

class TestReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records=list(f.fixture())
        cls.report=f.build(cls.records)
    def test_split(self):
        s=self.report['split'];self.assertEqual([x['all_scheduled'] for x in s.values()],[1344,672,672])
        self.assertLess(s['train']['date_end'],s['calibration']['date_start'])
        self.assertLess(s['calibration']['date_end'],s['final_holdout']['date_start'])
    def test_unmeasured_reconcile(self):
        for x in self.report['split'].values():
            self.assertEqual(x['all_scheduled'],x['eligible']+x['cancelled']+x['diverted'])
        b=f.Before(0,12,0,0)
        self.assertIsNone(f.label(f.Record(0,b,'cancelled',None)))
        self.assertIsNone(f.label(f.Record(0,b,'diverted',None)))
        with self.assertRaises(ValueError):f.label(f.Record(0,b,'cancelled',0))
    def test_target_inclusive(self):
        b=f.Before(0,12,0,0)
        self.assertEqual(f.label(f.Record(0,b,'arrived',14)),0)
        self.assertEqual(f.label(f.Record(0,b,'arrived',15)),1)
    def test_predeparture_boundary(self):
        with self.assertRaises(TypeError):f.predict(self.report['model_weights'],self.records[0])
        with self.assertRaises(ValueError):f.predict(self.report['model_weights'],f.Before(3,24,0,0))
    def test_final_label_permutation_cannot_change_model(self):
        mutated=[replace(r,minutes=(0 if r.minutes>=15 else 25)) if r.day>=63 and r.outcome=='arrived' else r
                 for r in self.records]
        other=f.build(mutated)
        for k in ('model_weights','calibration_values','calibration_bin_counts'):
            self.assertEqual(other[k],self.report[k])
        self.assertEqual(other['raw']['mean_probability'],self.report['raw']['mean_probability'])
        self.assertNotEqual(other['holdout_prevalence'],self.report['holdout_prevalence'])
    def test_ap_ties(self):
        self.assertAlmostEqual(f.grouped_ap([.9,.8,.8],[1,0,1]),.5+1/3)
        self.assertAlmostEqual(f.grouped_ap([.5,.5,.5],[1,0,0]),1/3)
        self.assertIsNone(f.grouped_ap([.2],[0]))
    def test_calibration_and_reliability(self):
        n=self.report['split']['final_holdout']['eligible']
        self.assertEqual(sum(x['count'] for x in self.report['calibrated']['reliability']),n)
        self.assertAlmostEqual(self.report['baseline']['avg_precision_step'],self.report['holdout_prevalence'])
        self.assertEqual(f.metrics([1.,0.],[1,0])['brier'],0)
        self.assertTrue(all(0<=q<=1 for q in self.report['calibration_values']))
    def test_real_markup_sections(self):
        html=f.render(self.report)
        self.assertIn('Final holdout reliability',html);self.assertIn('scope="col"',html)
        self.assertIn('Not actual flight predictions',html)
if __name__=='__main__':unittest.main()
