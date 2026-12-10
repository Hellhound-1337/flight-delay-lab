"""F03 bounded retrospective calibration replay of the pinned BTS aggregate only."""
import argparse
from datetime import date
from fractions import Fraction
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
AGGREGATE = ROOT/"vanguard-evidence/BTS-2024-10-01-14-aggregate.json"
PIN = "7783460212d922a901c0d460ae4b6f6be886da4b210187932a117c6a2fc0ad16"
START, END = "2024-10-11", "2024-10-14"
MINIMUM = {"days":3,"labelled_rows":100,"examples_of_each_outcome":10}
SCOPE = ("Historical reported arrivals only, WN to AUS, Oct 2024. Not as-of schedule evidence, "
         "an operational forecast, travel advice or a claim about all scheduled flights.")


def local_day(value):
    if type(value) is not str or not re.fullmatch(r"\d{4}-\d{2}-\d{2}",value,re.ASCII):
        raise ValueError("Use an inclusive historical date in YYYY-MM-DD form.")
    return date.fromisoformat(value)


def load():
    with AGGREGATE.open("rb") as f:
        raw=f.read(18001)
    if len(raw)>18000 or sha256(raw).hexdigest()!=PIN:
        raise ValueError("Pinned reviewed aggregate did not match; no offline alternative was queried.")
    obj=json.loads(raw)
    source_dates=obj["selection"]["dates"]
    if source_dates!=sorted(obj["by_day"]) or len(source_dates)!=14 or obj["selection"]["grid_total"]!=sum(x["returned"] for x in obj["by_day"].values()):
        raise ValueError("Pinned date coverage did not reconcile.")
    for x in obj["by_day"].values():
        if not 0<=x["late15"]<=x["labelable"]<=x["returned"]:
            raise ValueError("Pinned reported row counts did not reconcile.")
    split=obj["splits"]
    for part in split.values():
        if any(sum(obj["by_day"][d][k] for d in part["dates"])!=part[k] for k in ("returned","labelable","late15")):
            raise ValueError("Pinned split counts did not reconcile.")
    assigned=[d for part in split.values() for d in part["dates"]]
    if sorted(assigned)!=source_dates or len(set(assigned))!=len(assigned):
        raise ValueError("Pinned split and embargo partition did not reconcile.")
    train,cal,test=(split[k]["dates"] for k in ("train","calibration","test"))
    if not max(train)<min(cal) or not max(cal)<min(test):
        raise ValueError("Archived chronological leakage guard failed.")
    return obj


def ratio(n, d):
    return {"numerator":n,"denominator":d,"exact":str(Fraction(n,d)) if d else None,
            "value":n/d if d else None}


def metric(f):
    return {"exact":str(f),"value":float(f)}


def brier_prior(p,n,l):
    return (l*(1-p)**2 + (n-l)*p**2)/n


def totals(archive, days):
    return {k:sum(archive["by_day"][d][k] for d in days) for k in ("returned","labelable","late15")}


def reliability(snapshot, method, n, l):
    details=[]
    for b in snapshot["test"][method]["reliability"]:
        rows,late=b["rows"],b["late15"]
        if rows:
            observed=ratio(late,rows)
            mean=b["mean_score"]
            if not math.isclose(observed["value"],b["observed_rate"],abs_tol=1e-12):
                raise ValueError("Archived reliability rows disagree.")
            gap=observed["value"]-mean
        else:
            observed=ratio(0,0); mean=None; gap=None
        details.append({"score_band":b["range"],"labelled":rows,"late15":late,"mean_frozen_score":mean,
                        "observed_rate":observed,"observed_minus_score":gap,
                        "support": "unobserved" if not rows else "sparse" if rows<30 or min(late,rows-late)<3 else "descriptive"})
    if sum(x["labelled"] for x in details)!=n or sum(x["late15"] for x in details)!=l:
        raise ValueError("Archived reliability panel did not reconcile to the test counts.")
    weight=sum(x["labelled"]*abs(x["observed_minus_score"]) for x in details if x["labelled"])/n
    return {"bins":details,"weighted_absolute_bin_gap_descriptive":weight,
            "limits":"Bin-level discrepancy is descriptive, not per-row calibration error or a calibrated interval."}


def sensitivity(n,l,p,unknown,eligible,full_delta):
    if n==0:
        return []
    scenarios=[]
    for u in sorted({0,*unknown}):
        d=n+u
        row={"hypothetical_extra_outside_labellable_grid":u,
             "reported_late_rows_per_expanded_schedule_proxy":ratio(l,d),
             "extra_slots_share_of_hypothetical_total":ratio(u,d),
             "if_all_extra_are_label_eligible_late_fraction_bounds":[ratio(l,d),ratio(l+u,d)]}
        if eligible and full_delta is not None:
            err_min=min(p*p,(1-p)**2);err_max=max(p*p,(1-p)**2)
            low=(full_delta*n-u*float(err_max))/d
            high=(full_delta*n+u*(1-float(err_min)))/d
            row["if_all_extra_are_scoreable_calibrated_minus_prior_brier_bounds"]=[low,high]
            row["observed_lower_brier_robust_to_this_bound"]=high<0
        else:
            row["if_all_extra_are_scoreable_calibrated_minus_prior_brier_bounds"]=None
            row["observed_lower_brier_robust_to_this_bound"]=None
        scenarios.append(row)
    return scenarios


def report(snapshot,start,end,extra):
    lo,hi=local_day(start),local_day(end)
    available=snapshot["selection"]["dates"]
    if not local_day(available[0])<=lo<=hi<=local_day(available[-1]):
        raise ValueError("Select a forward inclusive range within 2024-10-01 through 2024-10-14.")
    chosen=[d for d in available if start<=d<=end]
    split=snapshot["splits"]
    days=[d for d in chosen if d in split["test"]["dates"]]
    phase={date_:label for label,piece in split.items() for date_ in piece["dates"]}
    selected=totals(snapshot,chosen)
    held=totals(snapshot,days)
    n,l=held["labelable"],held["late15"]
    t=split["train"]
    p=Fraction(t["late15"],t["labelable"])
    if not math.isclose(float(p),snapshot["fit"]["train_prior"],abs_tol=1e-15):
        raise ValueError("Archive training-prior arithmetic disagrees.")
    support=len(days)>=MINIMUM["days"] and n>=MINIMUM["labelled_rows"] and min(l,n-l)>=MINIMUM["examples_of_each_outcome"]
    whole=days==split["test"]["dates"]
    r={"schema":"f03-frozen-aggregate-replay-v1","scope":SCOPE,
       "selection":{"start_inclusive":start,"through_inclusive":end,"retrospective_only":True,
                    "nonscoring_training_calibration_and_embargo_days":[d for d in chosen if d not in days]},
       "provenance":{"aggregate_sha256":PIN,"reported_export_sha256":snapshot["snapshot_sha256"],
                     "archive_retrieved_utc":snapshot["snapshot_date_utc"],"source":snapshot["source"],
                     "carrier":snapshot["selection"]["carrier"],"airport":snapshot["selection"]["destination"],
                     "snapshot_grid_total":snapshot["selection"]["grid_total"],"raw_flight_records_loaded":False},
       "known_vs_unknown":{"true_scheduled_denominator":None,"verified_cancellations":None,"verified_diversions":None,
                           "original_schedule_availability_verified":False,
                           "definition":"Late is >=15 min among accepted reported arrivals with a numeric outcome. Cancellation does not have this outcome label."},
       "chronology":{"train":split["train"]["dates"],"calibration":split["calibration"]["dates"],"heldout":split["test"]["dates"],
                     "embargo_unused":split["embargo_unused"]["dates"],"fit_updates":0},
       "observed_rows":selected,
       "dated_counts":[{"date":d,"phase":phase[d],**snapshot["by_day"][d],
                        "reported_late_fraction":ratio(snapshot["by_day"][d]["late15"],snapshot["by_day"][d]["labelable"])} for d in chosen],
       "assessment":{"scoring_dates":days,"returned":held["returned"],"labelled":n,
                     "late15":l,"conditional_observed_late_fraction":ratio(l,n),
                     "support_thresholds":MINIMUM,"support":"descriptive_supported" if support else "abstain_small_or_empty_held_panel"},
       "frozen_training_prior":ratio(t["late15"],t["labelable"])}
    assess=r["assessment"]
    delta=None
    if support:
        b=brier_prior(p,n,l)
        deleted=[]
        for omit in days:
            clip=snapshot["by_day"][omit]
            k,o=n-clip["labelable"],l-clip["late15"]
            deleted.append({"omitted_date":omit,"remaining_labelled":k,"remaining_late15":o,"reported_rate":metric(Fraction(o,k)),
                            "baseline_brier":metric(brier_prior(p,k,o))})
        assess["prior_comparison"]={"brier":metric(b),"average_precision_constant_score":metric(Fraction(l,n)),
                                   "observed_minus_frozen_prior":metric(Fraction(l,n)-p),
                                   "calendar_day_deletion_sensitivity":{"rows":deleted,
                                      "reported_rate_range":[min(x["reported_rate"]["value"] for x in deleted),max(x["reported_rate"]["value"] for x in deleted)],
                                      "baseline_brier_range":[min(x["baseline_brier"]["value"] for x in deleted),max(x["baseline_brier"]["value"] for x in deleted)],
                                      "interpretation":"Leave-one-observed-day range with frozen prior; not a confidence interval."}}
        if whole:
            if not math.isclose(float(b),snapshot["test"]["training_prior"]["brier"],abs_tol=1e-12):
                raise ValueError("Analytic frozen prior disagrees with archived baseline.")
            archived=snapshot["test"]["calibrated"]
            delta=archived["brier"]-float(b)
            assess["frozen_candidate"]={"status":"archived_full_held_panel_only","brier":archived["brier"],"average_precision":archived["average_precision"],
                "brier_minus_exact_training_prior":delta,"average_precision_minus_training_prior":archived["average_precision"]-l/n,
                "archived_fixed_fit_day_resample_sensitivity":snapshot["test_day_resampling"]["candidate_minus_training_prior"]["calibrated"],
                "archived_resampling_limits":snapshot["test_day_resampling"]["interpretation"],
                "calibrated_reliability":reliability(snapshot,"calibrated",n,l),
                "constant_prior_reliability":reliability(snapshot,"training_prior",n,l),
                "selection_note":"Only archived score metrics for the exact four held dates; these are never allocated to narrower dates."}
        else:
            assess["frozen_candidate"]={"status":"withheld_on_partial_held_panel",
                "reason":"No retained per-date predictions or Brier sufficient statistics for the calibrated model; pooled bins are not a dated score."}
    else:
        assess["prior_comparison"]=None
        assess["frozen_candidate"]={"status":"withheld_for_support","reason":"Selected held data are below fixed multi-day/class support minima."}
    r["unobserved_schedule_sensitivity"]={
        "scenarios":sensitivity(n,l,p,extra,support,delta),
        "interpretation":("Each number is a user-specified scenario, not an observed count or estimate. "
          "The denominator-only proxy retains known late rows without treating a cancellation as late or on time. "
          "Label-fraction endpoints require all added hypotheticals to be label-eligible; score-difference endpoints also require score eligibility and bound unknown losses with [0,1]. "
          "No additional row, cancelled label, probability, or true-population estimate is created.")}
    return r


def render(r):
    e=lambda x:escape(str(x))
    def table(caption,heads,rows):
        return '<div class="scroll" role="region" tabindex="0" aria-label="'+e(caption)+'"><table><caption>'+e(caption)+'</caption><thead><tr>'+''.join(f'<th scope="col">{e(x)}</th>' for x in heads)+'</tr></thead><tbody>'+''.join('<tr><th scope="row">'+e(row[0])+'</th>'+''.join(f'<td>{e(x if x is not None else "Unavailable")}</td>' for x in row[1:])+'</tr>' for row in rows)+'</tbody></table></div>'
    a=r["assessment"]; c=a["frozen_candidate"]; p=a["prior_comparison"]
    date_rows=[(x["date"],x["phase"],x["returned"],x["labelable"],x["late15"],x["reported_late_fraction"]["exact"]) for x in r["dated_counts"]]
    scenarios=r["unobserved_schedule_sensitivity"]
    scenario_rows=[(x["hypothetical_extra_outside_labellable_grid"],x["reported_late_rows_per_expanded_schedule_proxy"]["exact"],
                    " to ".join(i["exact"] for i in x["if_all_extra_are_label_eligible_late_fraction_bounds"]),
                    ("yes" if x["observed_lower_brier_robust_to_this_bound"] else "no") if x["observed_lower_brier_robust_to_this_bound"] is not None else None) for x in scenarios["scenarios"]]
    prior_band=""
    if p:
        lo,hi=p["calendar_day_deletion_sensitivity"]["reported_rate_range"]
        prior_band=f"<p>Leave-one-day reported-rate range {lo:.2%}–{hi:.2%}; descriptive fixed-prior diagnostic, not a confidence interval.</p>"
    reliab=""
    if c["status"]=="archived_full_held_panel_only":
        rows=[(f'{i["score_band"][0]}–{i["score_band"][1]}',i["labelled"],i["late15"],round(i["mean_frozen_score"],4) if i["mean_frozen_score"] is not None else None,i["observed_rate"]["exact"],i["support"]) for i in c["calibrated_reliability"]["bins"]]
        band=c["archived_fixed_fit_day_resample_sensitivity"]["brier"]
        reliab=(f'<p>Archived paired Brier-difference sensitivity {band["p2_5"]:+.6f} to {band["p97_5"]:+.6f}; fixed fit, four days, not a confidence interval.</p>'
                +table("Frozen calibrated reliability",("Score band","Rows","Late","Mean score","Observed rate","Support"),rows))
    baseline_text=f'Frozen training prior {e(r["frozen_training_prior"]["exact"])}; Brier {p["brier"]["value"]:.6f}.' if p else 'Prior comparison withheld for insufficient held days or class support.'
    candidate_text=(f'Archived calibrated Brier {c["brier"]:.6f}; difference versus prior {c["brier_minus_exact_training_prior"]:+.6f}.'
                    if c["status"]=="archived_full_held_panel_only" else c["reason"])
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; form-action 'none'; base-uri 'none'">
<title>F03 historical calibration replay</title><style>body{{font:1.05rem/1.65 system-ui;margin:1rem auto;padding:0 1rem;max-width:68rem}}td,th{{padding:.5rem;text-align:left;border-bottom:1px solid #777}}table{{border-collapse:collapse}}.scroll{{overflow:auto}}:focus-visible{{outline:3px solid #1d4ed8}}code{{overflow-wrap:anywhere}}</style>
<main><h1>F03 historical calibration replay</h1><p>{e(SCOPE)}</p><p>True schedule, cancellation and diversion counts are unknown. Original schedule availability at decision time is unverified.</p>
<p>Archived {e(r["provenance"]["archive_retrieved_utc"])}; reporting range {e(r["selection"]["start_inclusive"])} to {e(r["selection"]["through_inclusive"])}. Aggregate SHA-256 <code>{e(r["provenance"]["aggregate_sha256"])}</code>.</p>
{table("Dated archive coverage",("Date","Frozen role","Returned","Labelled","Late","Observed fraction"),date_rows)}
<h2>Held-only assessment</h2><p>{a["labelled"]} labelled, {a["late15"]} late; {e(a["support"])}. {e(baseline_text)} {e(candidate_text)}</p>{prior_band}{reliab}
<h2>What missing scheduled records could change</h2><p>{e(scenarios["interpretation"])}</p>
{table("Hypothetical values, not records",("Extra slots","Known late / enlarged proxy","If all label-eligible","Lower calibrated Brier guaranteed"),scenario_rows)}
<p>See JSON for exact ratios, paired fixed-fit sensitivity and calendar-day deletion diagnostics. Neither is a confidence interval.</p></main></html>\n'''


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start",default=START)
    p.add_argument("--through",default=END)
    p.add_argument("--extra",action="append",type=int,help="Hypothetical extra rows; repeat up to six times, each 0–500.")
    p.add_argument("--format",choices=("json","html"),default="json")
    a=p.parse_args(argv)
    extra=[5,20,50] if a.extra is None else a.extra
    try:
        if len(extra)>6 or len(set(extra))!=len(extra) or any(not 0<=x<=500 for x in extra):
            raise ValueError("Use at most six distinct hypothetical extra counts between 0 and 500.")
        r=report(load(),a.start,a.through,extra)
        sys.stdout.write(render(r) if a.format=="html" else json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+"\n")
    except (OSError,ValueError,KeyError,TypeError) as exc:
        p.exit(2,f"F03 historical replay: {exc}\n")


if __name__=="__main__":
    main()
