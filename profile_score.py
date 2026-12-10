"""Offline F03 seeded fictional profile scoring; never an operational forecast."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import re
import stat
import sys
import f03

SEED=72514
SCHEMA="f03-closed-fictional-profiles-v1"
MAX_BYTES=16384
MODEL_FROZEN=datetime.combine(f03.FIRST+timedelta(days=63),datetime.min.time(),timezone.utc)
SCOPE="Seeded fictional teaching only. No real flight, route, weather, complete schedule, travel advice or operational probability."

def digest(blob):
    return sha256(blob).hexdigest()

def stable(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def uniq(pairs):
    obj=dict(pairs)
    if len(obj)!=len(pairs):
        raise ValueError("Duplicate field in fictional packet.")
    return obj

def read(path):
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),"rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise ValueError("Use a regular fictional JSON packet.")
        raw=f.read(MAX_BYTES+1)
    if not 0<len(raw)<=MAX_BYTES:
        raise ValueError("Use a nonempty fictional packet of at most 16 KiB.")
    try:
        return raw,json.loads(raw.decode("utf-8"),object_pairs_hook=uniq)
    except (UnicodeError,json.JSONDecodeError,RecursionError):
        raise ValueError("Invalid bounded UTF-8 JSON packet.") from None

def clock(text):
    if type(text) is not str or not re.fullmatch(r"2042-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z",text):
        raise ValueError("Use strict fictional 2042 timestamps, YYYY-MM-DDTHH:MM:SSZ.")
    try:
        return datetime.fromisoformat(text[:-1]+"+00:00")
    except ValueError:
        raise ValueError("Use a real calendar instant on the fictional 2042 UTC clock.") from None

def validate(packet):
    if type(packet) is not dict or set(packet)!={"schema","profiles"} or packet["schema"]!=SCHEMA:
        raise ValueError("Use only the fictional profile schema and the profiles list.")
    rows=packet["profiles"]
    if type(rows) is not list or not 1<=len(rows)<=24:
        raise ValueError("Supply 1–24 fictional profiles.")
    fields={"id","route_code","scheduled_hour","scheduled_departure","schedule_issued","weather_issued","forecast_precipitation","as_of"}
    seen=set()
    for n,r in enumerate(rows,1):
        if type(r) is not dict or set(r)!=fields:
            raise ValueError(f"Profile {n}: use the exact allowlisted pre-departure fields.")
        key,route,hour,rain=(r[x] for x in ("id","route_code","scheduled_hour","forecast_precipitation"))
        if type(key) is not str or not re.fullmatch(r"fiction-[0-9]{2}",key) or key in seen:
            raise ValueError(f"Profile {n}: use a distinct fiction-NN identifier.")
        seen.add(key)
        if type(route) is not str or route not in ("R0","R1","R2","R3") or type(hour) is not int or not 6<=hour<=22 or type(rain) is not bool:
            raise ValueError(f"Profile {n}: choose R0–R3, hour 6–22 and a Boolean fictional precipitation flag.")
        departure,schedule,weather,asof=(clock(r[k]) for k in ("scheduled_departure","schedule_issued","weather_issued","as_of"))
        if departure.hour!=hour:
            raise ValueError(f"Profile {n}: scheduled hour must agree with the fictional departure clock.")
        if not MODEL_FROZEN<=asof<departure:
            raise ValueError(f"Profile {n}: as-of must be after model freeze and strictly before departure.")
        if schedule>asof or weather>asof:
            raise ValueError(f"Profile {n}: schedule and weather issue times must be available as of the cutoff.")
    return rows

def frozen_fit():
    # Read exactly the seed's first 63 blocks; never consume any final-holdout outcome.
    past=list(islice(f03.fixture(SEED),63*32))
    if len(past)!=63*32 or [r.day for r in past]!=[i//32 for i in range(63*32)]:
        raise ValueError("Original fictional fit tape changed shape.")
    training=f03.rows(past,0,42)
    calibration=f03.rows(past,42,63)
    weights=f03.fit(training)
    bins,counts=f03.build_calibrator(weights,calibration)
    prior=sum(y for _,y in training)/len(training)
    def tape(lo,hi,labels):
        block=[asdict(r) for r in past if lo<=r.day<hi]
        return {"days_start_inclusive":lo,"days_end_exclusive":hi,"sha256":digest(stable(block)),
                "synthetic_records":len(block),"eligible_arrivals":len(labels),"late":sum(y for _,y in labels)}
    meta={"fixture_seed":SEED,"train":tape(0,42,training),"calibration":tape(42,63,calibration),
          "weights":weights,"raw_bin_edges":f03.BINS,"calibration_bin_values":bins,"calibration_bin_counts":counts,
          "model_frozen_utc":MODEL_FROZEN.isoformat().replace("+00:00","Z"),
          "fit_source_sha256":digest(Path(f03.__file__).read_bytes()),"holdout_rows_read":0,
          "calibration_adopted":False,"primary":"raw_logistic",
          "reason":"Original fixed synthetic final holdout worsened Brier and average precision after calibration; comparison only."}
    return prior,weights,bins,counts,{**meta,"fit_evidence_sha256":digest(stable(meta))}

def report(raw,rows):
    prior,weights,bins,counts,evidence=frozen_fit()
    scored=[]
    for r in rows:
        route=int(r["route_code"][1]);hour=r["scheduled_hour"]
        peak=hour in (7,8,17,18,19)
        features=f03.Before(route,hour,int(r["forecast_precipitation"]),int(peak))
        score=f03.predict(weights,features); cell=f03.index(score)
        scored.append({"profile":r,"profile_sha256":digest(stable(r)),"derived_scheduled_peak":peak,
                       "raw_logistic":score,"calibrated_comparison_only":bins[cell],"training_prevalence_baseline":prior,
                       "calibration_bin_index":cell,"calibration_bin_count":counts[cell],
                       "calibration_uses_prevalence_fallback":counts[cell]==0})
    return {"schema":"f03-fictional-profile-scores-v1","scope":SCOPE,
            "target":"At least 15 minutes late, conditional on a non-diverted arrival; excludes cancellations and diversions.",
            "input_sha256":digest(raw),"fit":evidence,"profiles":scored,
            "limitations":["Fictional UTC clock doubles as the schedule-hour clock; no timezone conversion or feature verification against real records.",
                           "Probabilities are seeded teaching outputs. Bin counts describe held-past calibration support, not intervals, confidence, real uncertainty or coverage.",
                           "The source is synthetic only. BTS archival aggregate assessment is separate and unused here."]}

def emit_csv(r):
    writer=csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(("id","route_code","scheduled_hour","scheduled_departure","as_of","schedule_issued","weather_issued","forecast_precipitation","derived_scheduled_peak","raw_logistic","calibrated_comparison_only","training_prevalence_baseline","calibration_bin_index","calibration_bin_count","calibration_adopted","profile_sha256","input_sha256","fit_evidence_sha256","scope","target"))
    for x in r["profiles"]:
        p=x["profile"]
        writer.writerow((p["id"],p["route_code"],p["scheduled_hour"],p["scheduled_departure"],p["as_of"],p["schedule_issued"],p["weather_issued"],p["forecast_precipitation"],x["derived_scheduled_peak"],x["raw_logistic"],x["calibrated_comparison_only"],x["training_prevalence_baseline"],x["calibration_bin_index"],x["calibration_bin_count"],False,x["profile_sha256"],r["input_sha256"],r["fit"]["fit_evidence_sha256"],r["scope"],r["target"]))

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--profiles",type=Path,required=True)
    cli.add_argument("--format",choices=("json","csv"),default="json")
    a=cli.parse_args()
    try:
        raw,obj=read(a.profiles)
        result=report(raw,validate(obj))
        if a.format=="csv":
            emit_csv(result)
        else:
            print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
    except OSError:
        cli.exit(2,"F03 profiles refused: could not use the bounded fictional input or local output.\n")
    except ValueError as e:
        cli.exit(2,f"F03 profiles refused: {e}\n")

if __name__=="__main__":
    main()
