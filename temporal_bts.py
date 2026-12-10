"""Aggregate-only BTS chronological validation of an explicitly bounded public vintage."""
import argparse,collections,csv,datetime as dt,hashlib,itertools,json,math,re,statistics,sys
from pathlib import Path
import bts_smoke,f03
DATES=tuple(f"2024-10-{d:02d}" for d in range(1,15))
SPLITS={"train":DATES[:5],"embargo_unused":(DATES[5],DATES[9]),"calibration":DATES[6:9],"test":DATES[10:]}
LIMIT=900000
SMOOTH=12
CAL_SMOOTH=20
BINS=(0,.05,.10,.15,.20,.30,.5,1.01)
SOURCE="https://www.transtats.bts.gov/ONTIME/Arrivals.aspx"

def day(s):
    return dt.datetime.strptime(s,"%m/%d/%Y").date().isoformat()

def project(raw):
    if not 0<len(raw)<=LIMIT:raise ValueError("BTS CSV exceeds fixed limit or empty.")
    text=raw.decode("utf-8-sig",errors="strict").splitlines()
    terms=("Destination Airport: Austin, TX: Austin - Bergstrom International (AUS)",
      "Airline: Southwest Airlines Co. (WN)","Month(s): October","Year(s): 2024")
    if not all(k in text[:9] for k in terms):raise ValueError("Unexpected provenance header.")
    days=[line for line in text[:9] if line.startswith("Day(s):")]
    if len(days)!=1 or tuple(map(int,re.findall(r"[0-9]+",days[0])))!=tuple(range(1,15)):
        raise ValueError("Unexpected calendar filter.")
    start=text.index(bts_smoke.HEAD); tail=[x for x in text[start+1:] if x.strip()]
    if not tail or not tail[-1].strip().startswith("SOURCE: Bureau of Transportation Statistics"):
        raise ValueError("Unexpected export footer.")
    observations={d:[] for d in DATES}; n={d:collections.Counter(returned=0,labelable=0,invalid_scheduled=0,blank_delay=0,invalid_delay=0,late15=0) for d in DATES}
    keys=set()
    for row in csv.reader(tail[:-1],strict=True):
        if len(row)!=8:raise ValueError("Unexpected export row shape.")
        carrier,date,flight,_,origin,arr,duration,delay=row
        d=day(date)
        if d not in DATES or carrier!="WN" or not re.fullmatch("[A-Z]{3}",origin) or not re.fullmatch("[0-9]{1,5}",flight):
            raise ValueError("Row lies outside declared scope.")
        key=(d,flight,origin)
        if key in keys:raise ValueError("Duplicate candidate key; sample grain unclear.")
        keys.add(key)
        c=n[d];c["returned"]+=1
        ok=bts_smoke.clock(arr) and re.fullmatch(r"[0-9]{1,4}",duration) and 1<=int(duration)<=1440
        numeric=bool(re.fullmatch(r"[+-]?[0-9]{1,5}",delay))
        c["invalid_scheduled"]+=not ok;c["blank_delay"]+=not delay.strip()
        c["invalid_delay"]+=not numeric and bool(delay.strip())
        if ok and numeric:
            target=int(int(delay)>=15)
            c["labelable"]+=1;c["late15"]+=target
            observations[d].append(((int(arr[:2])%24//6,int(duration)//120),target))
    if any(not c["returned"] for c in n.values()):raise ValueError("No records returned on a required predeclared date.")
    return observations,n

def band(s):
    return next(i for i in range(len(BINS)-1) if BINS[i]<=s<BINS[i+1])

def triplets(items,score,cal_fn,prior):
    return [(score(x),cal_fn(score(x)),prior,y) for x,y in items]

def metric(t,index):
    p=[r[index] for r in t];y=[r[3] for r in t]
    return {"average_precision":f03.grouped_ap(p,y),"brier":statistics.mean((a-b)**2 for a,b in zip(p,y))}

def reliability(t,idx):
    out=[]
    for i in range(len(BINS)-1):
        rows=[x for x in t if band(x[idx])==i]
        out.append({"range":[BINS[i],BINS[i+1]],"rows":len(rows),"mean_score":statistics.mean(x[idx] for x in rows) if rows else None,
           "late15":sum(x[3] for x in rows),"observed_rate":statistics.mean(x[3] for x in rows) if rows else None})
    return out

def run(raw,vintage,grid_total=None):
    slices,counts=project(raw)
    returned=sum(n["returned"] for n in counts.values())
    if grid_total is not None and returned!=grid_total:raise ValueError("Export count differs from selected grid total.")
    combine=lambda a:[x for d in SPLITS[a] for x in slices[d]]
    meta={"scope":"Exploratory offline BTS reported-arrival rows only, not an operational model or travel advice.",
      "source":SOURCE,"snapshot_date_utc":vintage,"snapshot_bytes":len(raw),"snapshot_sha256":hashlib.sha256(raw).hexdigest(),
      "selection":{"carrier":"WN","destination":"AUS","dates":DATES,"grid_total":grid_total},
      "true_scheduled_denominator":None,"verified_cancellations":None,"verified_diversions":None,
      "temporal_availability_verified":False,
      "prediction_feature_allowlist":["scheduled destination-local arrival hour (6h buckets)","scheduled elapsed minutes (120min buckets)"],
      "target":"reported signed arrival delay >=15 minutes, conditional on valid reported rows only",
      "excluded":"Flight/tail/origin identities, actual fields and all post-event values are not scoring inputs. Missing outcomes not reclassified.",
      "by_day":counts,"splits":{a:{"dates":ds,"returned":sum(counts[d]["returned"] for d in ds),
        "labelable":len(combine(a)),"late15":sum(y for _,y in combine(a)),
        "prevalence":statistics.mean(y for _,y in combine(a)) if combine(a) else None} for a,ds in SPLITS.items()}}
    train,cal,test=[combine(k) for k in ("train","calibration","test")]
    if any(len(x)<75 or sum(y for _,y in x)<10 or sum(not y for _,y in x)<10 for x in (train,cal,test)):
        return {**meta,"gate":"insufficient per-block class support; no scoring or calibration"}
    prior=statistics.mean(y for _,y in train)
    n=collections.Counter(x for x,_ in train);k=collections.Counter(x for x,y in train if y)
    def score(x):return (k[x]+SMOOTH*prior)/(n[x]+SMOOTH)
    pools=collections.defaultdict(list)
    for x,y in cal:pools[band(score(x))].append((score(x),y))
    estimates={}
    bm=[]
    for i in range(len(BINS)-1):
        pool=pools[i]
        v=(sum(y for _,y in pool)+CAL_SMOOTH*statistics.mean(p for p,_ in pool))/(len(pool)+CAL_SMOOTH) if pool else None
        if pool:estimates[i]=v
        bm.append({"range":[BINS[i],BINS[i+1]],"rows":len(pool),"late15":sum(y for _,y in pool),"mapping":v})
    def calibrated(s):return estimates.get(band(s),s)
    byday={d:triplets(slices[d],score,calibrated,prior) for d in SPLITS["test"]}
    t=sum(byday.values(),[])
    methods=("raw","calibrated","training_prior")
    observed={m:{**metric(t,i),"reliability":reliability(t,i)} for i,m in enumerate(methods)}
    span=collections.defaultdict(list)
    for keys in itertools.product(byday,repeat=len(byday)):
        rows=sum((byday[d] for d in keys),[])
        if {r[3] for r in rows}!={0,1}:continue
        base=metric(rows,2)
        for i,m in enumerate(methods[:2]):
            x=metric(rows,i)
            for k in x:span[(m,k)].append(x[k]-base[k])
    def envelope(v):
        vals=sorted(v); n=len(vals)
        return {"replicates":n,"p2_5":vals[max(0,math.ceil(.025*n)-1)],"p97_5":vals[math.ceil(.975*n)-1]} if n else None
    return {**meta,"gate":"exploratory retrospective evaluation only; no qualification",
      "fit":{"train_prior":prior,"conditional_shrinkage":SMOOTH,"unseen_test_rows":sum(x not in n for x,_ in test),
             "calibration_shrinkage":CAL_SMOOTH,"calibration_bins":bm},
      "test":observed,"test_day_resampling":{"interpretation":"Exhaustive paired four-day resample sensitivity bands, not reliable population confidence intervals; low day count, dependent rows, fixed fit.",
        "candidate_minus_training_prior":{m:{k:envelope(span[(m,k)]) for k in ("average_precision","brier")} for m in methods[:2]}},
      "limits":["BTS original as-of schedule revisions/availability unverified","Target conditions on published numeric label and valid scheduled values","One carrier/destination and brief vintage. No performance generalization."]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path);p.add_argument("--expected-sha256",required=True);p.add_argument("--vintage",required=True)
    a=p.parse_args()
    try:
        if not a.csv.is_file() or a.csv.is_symlink():raise ValueError("Use a regular locally authorized CSV.")
        with a.csv.open("rb") as f:r=f.read(LIMIT+1)
        if hashlib.sha256(r).hexdigest()!=a.expected_sha256:raise ValueError("Snapshot digest mismatch.")
        dt.date.fromisoformat(a.vintage)
        print(json.dumps(run(r,a.vintage),indent=2,allow_nan=False))
    except (OSError,ValueError,csv.Error) as e:p.exit(2,f"F03: {e}\n")
if __name__=="__main__":main()
