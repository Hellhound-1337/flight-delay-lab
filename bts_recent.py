"""One approved, bounded HTTP-range sample of the official BTS November 2025 CSV."""
from __future__ import annotations
import base64
import csv
from datetime import date,datetime,timezone
import hashlib
import io
import json
import os
import re
import struct
import tempfile
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler,Request,build_opener
import zlib

ZIP_URL='https://www.transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2025_11.zip'
ZIP_MONTH='2025-11'
EXPECTED_SIZE=28_847_755
RANGE_BYTES=1_572_864
DECODED_BYTES=8*1024*1024
BTS_INDEX='https://www.transtats.bts.gov/PREZIP/'
CACHE_NAME='bts-2025-11-prefix.json'
RECEIPT='bts-2025-11-acquisition.json'


class Refused(ValueError):pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*_args,**_kw):
        raise Refused('BTS returned an unexpected redirect. No redirect followed and no retry.')


def obtain_range():
    req=Request(ZIP_URL,headers={'Range':f'bytes=0-{RANGE_BYTES-1}','Accept-Encoding':'identity',
                                 'User-Agent':'F03-HistoricalFlightResearch/0.8.1'})
    try:
        with build_opener(NoRedirect).open(req,timeout=12) as r:
            if r.status!=206:
                raise Refused(f'BTS returned HTTP {r.status} rather than a bounded partial response; no body downloaded')
            m=re.fullmatch(r'bytes 0-(\d+)/(\d+)',r.headers.get('Content-Range',''),re.ASCII)
            if not m or int(m[1])+1!=RANGE_BYTES or int(m[2])!=EXPECTED_SIZE:
                raise Refused('BTS range response does not match the exact predeclared archive span')
            if r.headers.get('Content-Encoding','identity')!='identity':
                raise Refused('Unexpected content encoding for ZIP bytes')
            body=r.read(RANGE_BYTES+1)
            if len(body)!=RANGE_BYTES:
                raise Refused('Archive span missing bytes or exceeds the limit')
            return body
    except HTTPError as e:
        raise Refused(f'BTS HTTP {e.code}; no retry or full archive download') from None
    except (URLError,TimeoutError,OSError):
        raise Refused('BTS range acquisition could not complete; no automatic retry') from None


def hash_bytes(raw):return hashlib.sha256(raw).hexdigest()


def extract_prefix(raw):
    if not 30<=len(raw)<=RANGE_BYTES:
        raise Refused('Invalid compressed sample size')
    fields=struct.unpack_from('<4s5H3I2H',raw)
    sign,version,flags,method,_,_,crc,payload_size,unpacked,nlen,xlen=fields
    if sign!=b'PK\x03\x04' or flags&1 or method!=8 or not 1<=nlen<=250 or xlen>4096 or 30+nlen+xlen>=len(raw):
        raise Refused('Unexpected first ZIP member: only unencrypted DEFLATE CSV is admitted')
    first=raw[30:30+nlen].decode('ascii','strict')
    if not re.fullmatch(r'On_Time_Reporting_Carrier_On_Time_Performance_(?:1987_present|\(1987_present\))_2025_11[.]csv',first):
        raise Refused('First ZIP member does not identify the exact expected monthly CSV')
    data=zlib.decompressobj(-zlib.MAX_WBITS).decompress(raw[30+nlen+xlen:],DECODED_BYTES)
    if not data or b'\n' not in data:
        raise Refused('No complete CSV record in the bounded decompressed prefix')
    # Intentionally no full member or CRC claim. Only complete record lines are admitted.
    return first,data[:data.rfind(b'\n')+1]


def projection(raw,columns):
    member,data=extract_prefix(raw)
    rd=csv.reader(io.StringIO(data.decode('utf-8-sig'),newline=''),strict=True)
    heads=next(rd,[])
    if len(heads)!=len(set(heads)) or not set(columns)<=set(heads) or len(heads)>150:
        raise Refused('Unexpected official BTS reporting-carrier header')
    idx=[heads.index(k) for k in columns]
    by_identity={}
    counts={}
    projected=0
    for line in rd:
        if len(line)!=len(heads) or projected>=30_000:
            raise Refused('Unexpected BTS record count or shape')
        p=tuple(line[k] for k in idx)
        if not re.fullmatch(r'2025-11-\d\d',p[0]):
            raise Refused('A flight falls outside the requested November archive')
        date.fromisoformat(p[0])
        k=(p[0],p[1],int(p[2]),p[3],p[4])
        counts[k]=counts.get(k,0)+1
        by_identity.setdefault(k,p)
        projected+=1
    if not projected:
        raise Refused('No complete flight records in the authorized prefix')
    out=io.StringIO(newline='')
    w=csv.writer(out);w.writerow(columns)
    w.writerows(r for k,r in by_identity.items() if counts[k]==1)
    result=out.getvalue().encode()
    return result,{'decoded_prefix_bytes':len(data),'source_member':member,'empty_zip_terminator_not_required':True,
                    'raw_complete_records':projected,'excluded_ambiguous_rows':sum(v for v in counts.values() if v>1),
                    'source_sha256':hash_bytes(raw),'projection_sha256':hash_bytes(result)}


def atomic_new(path,raw):
    fd,temp=tempfile.mkstemp(prefix='.incoming-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(raw); f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if os.path.exists(temp):os.unlink(temp)


def acquire(state,columns,validate,fetch=obtain_range,now=None):
    state.mkdir(parents=True,exist_ok=True,mode=0o700)
    r=state/RECEIPT
    if r.exists():
        raise Refused('One acquisition already attempted for this approved snapshot. Use its verified local cache or authorized file; do not repeat.')
    at=(now or datetime.now(timezone.utc)).isoformat()
    with r.open('x') as f:
        json.dump({'state':'started','fetched_utc':at,'scope':ZIP_MONTH},f); f.flush();os.fsync(f.fileno())
    try:
        raw=fetch()
        body,proof=projection(raw,columns)
        rows=validate(body,date.fromisoformat(at[:10]))
        e={'schema':'f03.official-range.v1','fetched_utc':at,'source_url':ZIP_URL,
           'source_index':BTS_INDEX,'monthly_archive_size':EXPECTED_SIZE,'requested_bytes':RANGE_BYTES,
           'fetched_bytes':len(raw),'sample_month':ZIP_MONTH,'source_file_index_date':'2026-02-10',
           'prefix_scope':'Beginning of the first compressed CSV member only, not probability-sampled or complete; whole-file CRC not verified.',
           'n_admitted':len(rows),**proof}
        atomic_new(state/CACHE_NAME,json.dumps({**e,'payload':base64.b64encode(raw).decode()},separators=(',',':')).encode())
        atomic_new(r,json.dumps({'state':'verified',**e},indent=2).encode())
        return e
    except Refused as e:
        atomic_new(r,json.dumps({'state':'not_acquired','fetched_utc':at,'scope':ZIP_MONTH,'reason':str(e)}).encode())
        raise
    except (ValueError,TypeError,KeyError,OSError,UnicodeError,zlib.error,struct.error,csv.Error) as e:
        atomic_new(r,json.dumps({'state':'validation_refused','fetched_utc':at,'scope':ZIP_MONTH,
                                 'reason':type(e).__name__}).encode())
        raise Refused('Official range was not admitted by the archive or reporting-carrier schema checks; no retry') from None


def load(state,columns):
    path=state/CACHE_NAME
    if not path.is_file() or path.is_symlink():
        raise Refused('No verified official range cache on this computer')
    with path.open('rb') as f:b=f.read(2_200_001)
    if len(b)>2_200_000:raise Refused('Cache exceeds byte cap')
    x=json.loads(b)
    if x.get('schema')!='f03.official-range.v1' or x.get('source_url')!=ZIP_URL or x.get('sample_month')!=ZIP_MONTH:
        raise Refused('Cache does not match the one approved official archive')
    raw=base64.b64decode(x.pop('payload'),validate=True)
    if len(raw)!=RANGE_BYTES or len(raw)!=x['fetched_bytes'] or hash_bytes(raw)!=x['source_sha256']:
        raise Refused('Cached raw-byte fingerprint or requested span mismatch')
    projected,proof=projection(raw,columns)
    if any(x.get(k)!=v for k,v in proof.items()):
        raise Refused('Cached projection does not match its receipt')
    receipt=state/RECEIPT
    if not receipt.is_file() or receipt.is_symlink():
        raise Refused('Separate verified acquisition receipt is required for official cache mode')
    with receipt.open('rb') as f:
        written=f.read(8193)
    if len(written)>8192:
        raise Refused('Acquisition receipt exceeds byte cap')
    record=json.loads(written)
    if not isinstance(record,dict) or record!={'state':'verified',**x} or x.get('state') is not None:
        raise Refused('Cache does not match its separate verified acquisition receipt')
    chronology=datetime.fromisoformat(x['fetched_utc'])
    if (chronology.utcoffset()!=timezone.utc.utcoffset(chronology) or
            x['requested_bytes']!=RANGE_BYTES or x['monthly_archive_size']!=EXPECTED_SIZE or
            x['source_index']!=BTS_INDEX or x['n_admitted']!=proof['raw_complete_records']-proof['excluded_ambiguous_rows']):
        raise Refused('Cached archive chronology, scope or admitted accounting did not verify')
    return projected,x
