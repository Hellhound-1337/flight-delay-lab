import json,unittest
import bts_smoke,temporal_bts as m

def synthetic(*,alter_test=False,metadata="001",short=False):
    out=[
      "Destination Airport: Austin, TX: Austin - Bergstrom International (AUS)",
      "Airline: Southwest Airlines Co. (WN)","Month(s): October",
      "Day(s): "+", ".join(str(x) for x in range(1,14))+" and 14","Year(s): 2024",bts_smoke.HEAD]
    for day in range(1,15):
      for i in range(1,7 if short else 41):
       y=(i+day)%5==0
       if alter_test and day>=11:y=not y
       time="18:30" if i%2 else "06:15"
       out.append(f"WN,10/{day:02d}/2024,{i},{metadata},AAA,{time},{60+i},{18 if y else -4}")
    out.append("SOURCE: Bureau of Transportation Statistics")
    return ("\n".join(out)+"\n").encode()

class Temporal(unittest.TestCase):
 def test_feature_boundary_and_no_test_updates(self):
    a=m.run(synthetic(),"2026-12-08"); b=m.run(synthetic(alter_test=True),"2026-12-08")
    self.assertEqual(a["fit"],b["fit"])
    self.assertNotEqual(a["test"],b["test"])
    x,d=m.project(synthetic()); self.assertEqual(x,m.project(synthetic(metadata="DIFFERENT"))[0])
    self.assertTrue(all(len(k)==2 for item in x.values() for k,y in item))
    self.assertTrue(all(x["labelable"]==40 for x in d.values()))
 def test_splits_and_known_prior_ap_and_reliability(self):
    d=m.run(synthetic(),"2026-12-08",560)
    self.assertEqual([(r["labelable"],r["late15"]) for r in d["splits"].values()],[(200,40),(80,16),(120,24),(160,32)])
    self.assertAlmostEqual(d["test"]["training_prior"]["average_precision"],.2)
    self.assertAlmostEqual(d["test"]["training_prior"]["brier"],.16)
    self.assertEqual(sum(v["rows"] for v in d["test"]["raw"]["reliability"]),160)
    self.assertEqual(d["test_day_resampling"]["candidate_minus_training_prior"]["raw"]["brier"]["replicates"],256)
    self.assertIsNone(d["true_scheduled_denominator"])
 def test_support_and_provenance_fail_closed(self):
    self.assertNotIn("test",m.run(synthetic(short=True),"2026-12-08"))
    for r in (synthetic().replace(b" and 14",b" and 15",1),synthetic().replace(b"SOURCE:",b"WAS:",1)):
      with self.assertRaises(ValueError):m.project(r)
    with self.assertRaises(ValueError):m.run(synthetic(),"2026-12-08",559)
if __name__=="__main__":unittest.main()
