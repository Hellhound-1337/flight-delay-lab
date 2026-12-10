import csv
from datetime import date
from io import StringIO
import unittest

from bts_workbench import SCHEMA, counts, parse
from outcome_coverage import envelope, description

class OutcomeEnvelope(unittest.TestCase):
    def test_authored_disjoint_source_states_and_exact_identification(self):
        out=StringIO(newline='')
        writer=csv.writer(out);writer.writerow(SCHEMA)
        cases=[('0730','0','0','18'),('0730','0','0','15')]+[('0730','0','0','0')]*4
        cases += [('0730','1','0',''),('0730','0','1',''),('0730','1','1',''),
                  ('0730','0','0',''),('','0','0','20'),('0730','','0','20')]
        for i,(dep,cancel,divert,late) in enumerate(cases):
            writer.writerow(['2025-01-06','ZZ',str(i+100),'AAA','BBB',dep,59,cancel,divert,late])
        n=counts(parse(out.getvalue().encode(),date(2025,2,1)))
        r=envelope(n)
        self.assertEqual(sum(n[k] for k in ('cancelled','diverted','cancelled_and_diverted')),3)
        self.assertEqual(r['known_nondisrupted_no_usable_label'],2)
        self.assertEqual(r['disruption_eligibility_unresolved'],1)
        self.assertEqual(r['observed_fraction'],[2,6])
        self.assertEqual(r['possible_late_fraction_bounds'],[[2,9],[5,9]])
        self.assertIn('no unknown outcome is imputed',description(r))

    def test_missing_only_withholds_point_and_disrupted_only_withholds_all(self):
        base=dict(imported_rows=1,labelled=0,late15=0,cancelled=0,diverted=0,
                  cancelled_and_diverted=0,missing_arrival_label=0,invalid_schedule=0,missing_disruption_flag=0)
        partial=envelope({**base,'missing_disruption_flag':1})
        structural=envelope({**base,'cancelled_and_diverted':1})
        self.assertIsNone(partial['observed_fraction'])
        self.assertEqual(partial['possible_late_fraction_bounds'],[[0,1],[1,1]])
        self.assertIsNone(structural['observed_fraction'])
        self.assertIsNone(structural['possible_late_fraction_bounds'])
        self.assertIn('Bounds withheld',description(structural))
        with self.assertRaises(ValueError):
            envelope(base)

if __name__=='__main__': unittest.main()
