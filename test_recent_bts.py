import io
import json
from datetime import date,datetime,timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import bts_recent as r
from bts_workbench import SCHEMA,assessment,compare_scope,demo_bytes,parse


def zip_sample():
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        data=','.join(SCHEMA)+'\n'
        data+='2025-11-03,OO,12,ORD,MKE,1200,55,0,0,18\n'
        data+='2025-11-03,OO,13,ORD,MSN,1200,55,0,0,18\n'
        data+='2025-11-03,OO,13,ORD,MSN,1200,55,0,0,18\n'
        data+='2025-11-03,OO,16,ORD,DTW,1200,60,1,0,\n'
        z.writestr('On_Time_Reporting_Carrier_On_Time_Performance_(1987_present)_2025_11.csv',data)
    return buf.getvalue()


class RecentTests(unittest.TestCase):
    def test_prefix_grain_and_exact_flags(self):
        raw=zip_sample()
        p,s=r.projection(raw,SCHEMA)
        self.assertEqual(s['raw_complete_records'],4)
        self.assertEqual(s['excluded_ambiguous_rows'],2)
        rows=parse(p,date(2026,2,10))
        self.assertEqual(len(rows),2)
        self.assertEqual([x.status for x in rows],['labelled','cancelled'])
        self.assertEqual(s['source_sha256'],r.hash_bytes(raw))

    def test_whole_response_aborted_before_read(self):
        class RejectFull:
            status=200
            def __enter__(self):return self
            def __exit__(self,*_):return False
            def read(self,*_):raise AssertionError('No full source body should be read')
        class Opener:
            def open(self,req,timeout):
                self.asserted=req.get_header('Range')
                return RejectFull()
        o=Opener()
        with patch('bts_recent.build_opener',return_value=o):
            with self.assertRaisesRegex(r.Refused,'rather than a bounded partial response'):
                r.obtain_range()
        self.assertEqual(o.asserted,f'bytes=0-{r.RANGE_BYTES-1}')

    def test_one_receipt_and_hash_refusal(self):
        with tempfile.TemporaryDirectory() as d,patch.object(r,'RANGE_BYTES',len(zip_sample())):
            state=Path(d);now=datetime(2026,2,11,tzinfo=timezone.utc)
            e=r.acquire(state,SCHEMA,parse,zip_sample,now)
            decoded,receipt=r.load(state,SCHEMA)
            self.assertEqual(e['projection_sha256'],r.hash_bytes(decoded))
            self.assertEqual(receipt['source_sha256'],e['source_sha256'])
            with self.assertRaisesRegex(r.Refused,'already attempted'):
                r.acquire(state,SCHEMA,parse,lambda:self.fail('unexpected retry'),now)
            rec=state/r.RECEIPT
            receipt_bytes=rec.read_bytes()
            v=json.loads(receipt_bytes);v['fetched_utc']='2026-02-19T00:00:00+00:00';rec.write_text(json.dumps(v))
            with self.assertRaisesRegex(r.Refused,'separate verified acquisition receipt'):r.load(state,SCHEMA)
            rec.unlink()
            with self.assertRaisesRegex(r.Refused,'Separate verified acquisition receipt'):r.load(state,SCHEMA)
            rec.write_bytes(receipt_bytes)
            p=state/r.CACHE_NAME;x=json.loads(p.read_bytes());x['source_sha256']='0'*64;p.write_text(json.dumps(x))
            with self.assertRaisesRegex(r.Refused,'fingerprint'):r.load(state,SCHEMA)

    def test_same_archive_scope_denominator_and_calendar_gaps(self):
        raw=demo_bytes()
        a=assessment(raw,'fictional','2024-06-01',origin='XAA')
        b=assessment(raw,'fictional','2024-06-01',dest='XDD')
        j=compare_scope(a,b)
        self.assertEqual(a['counts']['imported_rows'],940)
        self.assertEqual(b['counts']['imported_rows'],940)
        self.assertEqual(a['scope_detail']['directional_routes'],1)
        self.assertEqual(j['comparison']['filters']['destination'],'XDD')
        self.assertEqual(sum(x['imported_rows'] for x in a['scope_detail']['source_calendar_counts'].values()),940)
        with self.assertRaises(ValueError):compare_scope(a,{**b,'source':{'snapshot_sha256':'0'*64}})


if __name__=='__main__':unittest.main()
