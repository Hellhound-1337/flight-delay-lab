import csv
from datetime import date
import io
import subprocess
import sys
import unittest

from bts_workbench import assessment, clock, demo_bytes, parse


def transform(fn):
    inp=csv.DictReader(io.StringIO(demo_bytes().decode()))
    out=io.StringIO(newline='')
    w=csv.DictWriter(out,inp.fieldnames)
    w.writeheader()
    for i,r in enumerate(inp):
        w.writerow(fn(i,r))
    return out.getvalue().encode()


class WorkbenchTests(unittest.TestCase):
    def test_post_departure_fields_not_features(self):
        def update(i,r):
            r.update(DepDelay=str(i),WeatherDelay=str(i),Tail_Number='n/a')
            if r['Cancelled']=='1' or r['Diverted']=='1':
                r['ArrDelay']='222'
            return r
        a=assessment(demo_bytes(),'fictional','2024-06-01')
        b=assessment(transform(update),'fictional','2024-06-01')
        for key in ('counts','folds','test_combined'):
            self.assertEqual(a[key],b[key])
        self.assertNotEqual(a['source']['snapshot_sha256'],b['source']['snapshot_sha256'])

    def test_explicit_outcomes_duplicate_and_missing(self):
        def update(i,r):
            if i==0:r.update(Cancelled='1.00',Diverted='1.0',ArrDelay='34')
            if i==1:r.update(Cancelled='',Diverted='0',ArrDelay='34')
            if i==2:r.update(Cancelled='0',Diverted='0',ArrDelay='')
            if i==3:r.update(Cancelled='0',Diverted='0',CRSDepTime='1260',ArrDelay='15')
            return r
        y=parse(transform(update),date(2024,6,1))
        self.assertEqual([r.status for r in y[:4]],['cancelled_and_diverted','missing_disruption_flag','missing_arrival_label','invalid_schedule'])
        self.assertTrue(all(r.late is None for r in y[:4]))
        broken=demo_bytes()+demo_bytes().splitlines(keepends=True)[1]
        with self.assertRaisesRegex(ValueError,'Duplicate'):parse(broken,date(2024,6,1))
        with self.assertRaisesRegex(ValueError,'BTS Reporting Carrier'):parse(b'Origin,Dest\nAUS,DFW\n',date(2024,6,1))
        self.assertEqual((clock('5'),clock('2400'),clock('2380')),(5,1439,None))

    def test_temporal_disjoint_and_frozen(self):
        a=assessment(demo_bytes(),'fictional','2024-06-01')
        end=date(2024,5,17)
        def alter(i,r):
            if r['FlightDate']=='2024-05-17' and r['Cancelled']=='0' and r['Diverted']=='0':
                r['ArrDelay']='440'
            return r
        b=assessment(transform(alter),'fictional','2024-06-01')
        self.assertEqual(a['folds'][:-1],b['folds'][:-1])
        self.assertEqual(a['folds'][-1]['calibration_bins'],b['folds'][-1]['calibration_bins'])
        self.assertEqual(a['folds'][-1]['training_prior'],b['folds'][-1]['training_prior'])
        intervals=[f['dates']['holdout'] for f in a['folds']]
        self.assertTrue(all(x[1]<y[0] for x,y in zip(intervals,intervals[1:])))
        self.assertEqual(intervals[-1][-1],str(end))
        h=a['test_combined']['raw']
        self.assertEqual(sum(h['confusion_at_0_20'].values()),h['rows'])

    def test_filters_vintage_and_cli(self):
        a=assessment(demo_bytes(),'fictional','2024-06-01',origin='XZZ')
        self.assertEqual(a['counts']['imported_rows'],0)
        self.assertFalse(a['test_combined'])
        with self.assertRaisesRegex(ValueError,'fingerprint'):
            assessment(demo_bytes(),'fictional','2024-06-01',expected='f'*64)
        with self.assertRaisesRegex(ValueError,'range'):
            assessment(demo_bytes(),'fictional','2024-06-01',start='2024-01-01')
        out=subprocess.run([sys.executable,'-B','f03.py','historical','--demo','--format','html'],
                           check=True,capture_output=True,text=True).stdout
        self.assertIn('FICTIONAL FIXTURE',out)
        self.assertIn('Disjoint test windows combined',out)


if __name__=='__main__':unittest.main()
