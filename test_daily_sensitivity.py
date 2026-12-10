import unittest

from daily_sensitivity import audit

class DateSensitivity(unittest.TestCase):
    def test_authored_date_weight_sign_reversal_and_omission(self):
        # First date: per-flight improvement 5/16. Two smaller dates:
        # each per-flight improvement -1/2. No modeling or fitting involved.
        rows=[('2025-01-01',1,.25,.25,.5)]*20
        rows += [('2025-01-02',0,.25,.25,.75)]*2+[('2025-01-03',0,.25,.25,.75)]*2
        r=audit(rows)
        self.assertAlmostEqual(r['flight_weighted_improvement'],(20*(5/16)-4/2)/24)
        self.assertAlmostEqual(r['equal_date_improvement'],((5/16)-1)/3)
        self.assertEqual(r['excluded_date_improvement_range'][0],-.5)
        self.assertAlmostEqual(r['excluded_date_improvement_range'][1],(20*(5/16)-1)/22)
        self.assertTrue(r['weighting_direction_disagrees'])
        self.assertTrue(r['single_date_omission_can_flip'])
        self.assertAlmostEqual(r['max_date_share'],20/24)

    def test_one_or_no_observed_date_never_claims_sensitivity(self):
        r=audit([('2025-01-01',1,.2,.3,.4),('2025-01-01',0,.2,.3,.4)])
        self.assertEqual(r['observed_dates'],1)
        self.assertIsNone(r['equal_date_brier'])
        self.assertIsNone(r['excluded_date_improvement_range'])
        self.assertIsNone(audit([]))

if __name__=='__main__': unittest.main()
