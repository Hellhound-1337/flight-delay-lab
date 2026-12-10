"""Aggregate-only F03 audit for a bounded, fixed Bureau of Transportation Statistics CSV."""
import argparse
from collections import Counter
import csv
import datetime as dt
from hashlib import sha256
import json
from pathlib import Path
import re

HEAD="Carrier Code,Date (MM/DD/YYYY),Flight Number,Tail Number,Origin Airport,Scheduled Arrival Time,Scheduled Elapsed Time (Minutes),Arrival Delay (Minutes)"
DATES=("2024-10-01","2024-10-02","2024-10-03")
EXPECTED="26e763d9b21cc4c0c1a4d6eceb320d2ae097fdb8b97e961749332712764d81cc"


def read_csv(raw):
    if len(raw)>900000:
        raise ValueError("export exceeds authorized fixture size")
    lines=raw.decode("utf-8-sig",errors="strict").splitlines()
    for term in ("Destination Airport: Austin, TX: Austin - Bergstrom International (AUS)",
                 "Airline: Southwest Airlines Co. (WN)","Month(s): October","Day(s): 1, 2 and 3","Year(s): 2024"):
        if term not in lines[:7]:
            raise ValueError("unexpected case or source filters")
    pos=lines.index(HEAD)
    if not lines[-1].strip().startswith("SOURCE: Bureau of Transportation Statistics"):
        raise ValueError("missing BTS footer")
    return list(csv.reader([s for s in lines[pos+1:-1] if s.strip()],strict=True))


def clock(s):
    return re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]|24:00",s) is not None


def audit(raw, pin=True):
    identifier=sha256(raw).hexdigest()
    if pin and identifier!=EXPECTED:
        raise ValueError("the export is not the audited snapshot; a revision requires a separate report")
    days={d:Counter() for d in DATES}
    origin=set()
    seen=set()
    rows=read_csv(raw)
    for i,x in enumerate(rows,1):
        if len(x)!=8:
            raise ValueError(f"unexpected column count in row {i}")
        carrier,date,flight,_,orig,arr_sched,elapsed,label=x
        d=dt.datetime.strptime(date,"%m/%d/%Y").date().isoformat()
        if d not in days or carrier!="WN" or not re.fullmatch("[A-Z]{3}",orig):
            raise ValueError(f"unexpected filter in row {i}")
        origin.add(orig)
        c=days[d]
        k=(carrier,d,flight,orig)
        c["duplicate_candidate_key"]+=k in seen
        seen.add(k)
        c["rows"]+=1
        c["scheduled_arrival_valid"]+=clock(arr_sched)
        c["scheduled_elapsed_positive_integer"]+=bool(re.fullmatch(r"[0-9]+",elapsed)) and int(elapsed)>0
        has_label=re.fullmatch(r"[+-]?[0-9]+",label) is not None
        c["numeric_reported_arr_delay"]+=has_label
        c["blank_reported_arr_delay"]+=not label.strip()
        c["nonnumeric_nonblank_arr_delay"]+=not has_label and bool(label.strip())
        c["late15_among_numeric"]+=has_label and int(label)>=15
        c["negative_delay_among_numeric"]+=has_label and int(label)<0
        c["cancellation_or_diversion_flags_unavailable"]+=1
    if pin and len(rows)!=299:
        raise ValueError("unexpected snapshot count")
    total=sum((c for c in days.values()),Counter())
    # Counter summation drops explicit zeros; preserve them in evidence.
    keys=tuple(next(iter(days.values())).keys()) if rows else ()
    return {"scope":"historical reported-row field/provenance smoke; no fitting or forecasting",
            "official_route":"https://www.transtats.bts.gov/ONTIME/Arrivals.aspx","provider":"USDOT BTS",
            "snapshot_bytes":len(raw),"snapshot_sha256":identifier,
            "sample":{"reporting_carrier":"WN","destination":"AUS","dates":DATES,"distinct_origins":len(origin)},
            "reported_numeric_label_rule":"ArrDelay >= 15 is a retrospective threshold cross-check only",
            "no_training_reason":"Only three days; this export does not expose exact cancellation/diversion exclusion flags or proof of included scheduled denominator.",
            "excluded_from_modeling":len(rows),"verified_cancelled_rows":None,"verified_diverted_rows":None,
            "safe_candidate_fields":["carrier","flight_date","origin","fixed_destination","scheduled_arrival_local","scheduled_elapsed_minutes"],
            "not_used":["tail_number","flight_number (only audited as part of row key)","actual operations","outcome as feature"],
            "per_day":{d:{k:c[k] for k in keys} for d,c in days.items()},
            "totals":{k:total[k] for k in keys}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path)
    a=p.parse_args()
    print(json.dumps(audit(a.csv.read_bytes()),indent=2,allow_nan=False))

