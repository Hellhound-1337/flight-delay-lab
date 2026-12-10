from fractions import Fraction as F
import json
from pathlib import Path
import subprocess
import sys
import unittest

HERE=Path(__file__).resolve().parent


class FrozenHistoricalCalibration(unittest.TestCase):
    def cli(self,*args,rc=0):
        p=subprocess.run([sys.executable,"-B","historical_calibration.py",*args],cwd=HERE,
                         capture_output=True,text=True,timeout=10)
        self.assertEqual(p.returncode,rc,p.stderr)
        if rc:self.assertEqual(p.stdout,"")
        return p

    def test_actual_full_held_prior_calibration_and_hypothetical_bounds(self):
        d=json.loads(self.cli("--start","2024-10-01","--extra","20").stdout)
        self.assertEqual(d["observed_rows"],{"returned":1447,"labelable":1447,"late15":187})
        a=d["assessment"]
        self.assertEqual((a["labelled"],a["late15"]),(416,54))
        p=F(56,489)
        self.assertEqual(F(a["prior_comparison"]["brier"]["exact"]),(54*(1-p)**2+362*p*p)/416)
        c=a["frozen_candidate"]
        self.assertEqual(c["status"],"archived_full_held_panel_only")
        self.assertAlmostEqual(c["brier"],0.1087515018647576)
        self.assertEqual(sum(x["labelled"] for x in c["calibrated_reliability"]["bins"]),416)
        self.assertEqual(sum(x["late15"] for x in c["calibrated_reliability"]["bins"]),54)
        self.assertEqual(sum(x["support"]=="unobserved" for x in c["calibrated_reliability"]["bins"]),3)
        ss=d["unobserved_schedule_sensitivity"]["scenarios"]
        self.assertEqual([x["hypothetical_extra_outside_labellable_grid"] for x in ss],[0,20])
        self.assertEqual([x["exact"] for x in ss[1]["if_all_extra_are_label_eligible_late_fraction_bounds"]],["27/218","37/218"])
        low,high=ss[1]["if_all_extra_are_scoreable_calibrated_minus_prior_brier_bounds"]
        self.assertLess(low,0)
        self.assertGreater(high,0)
        self.assertTrue(ss[0]["observed_lower_brier_robust_to_this_bound"])
        self.assertFalse(ss[1]["observed_lower_brier_robust_to_this_bound"])
        self.assertIsNone(d["known_vs_unknown"]["verified_cancellations"])
        self.assertEqual(d["chronology"]["fit_updates"],0)

    def test_actual_slice_and_small_panel_never_borrow_candidate(self):
        s=json.loads(self.cli("--through","2024-10-13").stdout)["assessment"]
        self.assertEqual((s["labelled"],s["late15"]),(294,40))
        self.assertEqual(s["frozen_candidate"]["status"],"withheld_on_partial_held_panel")
        all_omit=s["prior_comparison"]["calendar_day_deletion_sensitivity"]["rows"]
        self.assertEqual([x["reported_rate"]["exact"] for x in all_omit],["12/173","34/225","17/95"])
        tiny=json.loads(self.cli("--through","2024-10-11").stdout)
        self.assertEqual(tiny["assessment"]["conditional_observed_late_fraction"]["exact"],"28/121")
        self.assertIsNone(tiny["assessment"]["prior_comparison"])
        self.assertEqual(tiny["assessment"]["frozen_candidate"]["status"],"withheld_for_support")
        early=json.loads(self.cli("--start","2024-10-07","--through","2024-10-09").stdout)
        self.assertEqual(early["observed_rows"]["labelable"],315)
        self.assertEqual(early["assessment"]["labelled"],0)
        self.assertEqual(early["assessment"]["scoring_dates"],[])
        self.assertIsNone(early["assessment"]["prior_comparison"])

    def test_actual_format_and_invalid_date_recovery(self):
        self.assertIn("forward inclusive range",self.cli("--through","2024-10-20",rc=2).stderr)
        self.assertIn("hypothetical",self.cli("--extra","501",rc=2).stderr)
        html=self.cli("--format","html","--extra","20").stdout
        for tag in ("Held-only assessment","Hypothetical values, not records","not a confidence interval","Frozen calibrated reliability"):
            self.assertIn(tag,html)
        self.assertNotIn("<script",html)
