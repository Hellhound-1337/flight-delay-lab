"""F03 frozen split trial, with pre-departure feature support only."""
from collections import Counter, defaultdict
from datetime import timedelta
from hashlib import sha256
from html import escape
from urllib.parse import urlencode
import json
import statistics

import daily_sensitivity
import outcome_coverage
import f03

VERSION='f03-frozen-window-6'
STATE_VERSION='f03-frozen-window-3'
SETS=('train','calibration','holdout')
LABELS={'training_prior':'Earlier late-arrival rate (baseline)','raw':'Schedule groups (uncalibrated)',
        'calibrated':'Schedule groups (earlier calibration)'}
CONTROL_KEYS=('tr0','tr1','ca0','ca1','ho0','ho1')
NAMES=('reporting carrier / directional route','directional route / departure block',
       'departure block / scheduled elapsed / weekend')
STYLE='''*{box-sizing:border-box}body{font:16px/1.55 system-ui;margin:auto;padding:1rem;max-width:69rem;background:#eef4f5;color:#152b39}
section,fieldset{border:1px solid #a8bdc3;border-radius:.6rem;background:#fff;padding:.9rem;margin-block:.8rem;min-width:0}
h1{font-size:clamp(1.65rem,5vw,2.9rem);line-height:1.15}h2{margin:.4rem 0}a{color:#09536c}code{overflow-wrap:anywhere}
form label{display:flex;flex-direction:column}fieldset>div{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,10rem),1fr));gap:.5rem}
input,select,button{font:inherit;width:100%;padding:.35rem;border:1px solid #4d737e;border-radius:.25rem}
button{width:auto;background:#124f62;color:white}table{width:100%;border-collapse:collapse}td,th{padding:.4rem;border-bottom:1px solid #c2d0d4;text-align:left}.scroll{overflow:auto}
a:focus-visible,button:focus-visible,input:focus-visible,select:focus-visible,div:focus-visible{outline:3px solid #0a6594;outline-offset:2px}'''


def token(value):
    return sha256(json.dumps(value,allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def coverage_calendar(workbench,rows,scoped,spans):
    """Retain no-scope, no-source, and deliberately withheld days separately."""
    original=Counter(r.schedule.when for r in rows)
    buckets=defaultdict(list)
    for r in scoped:
        buckets[r.schedule.when].append(r)
    start,stop=spans[0][0],spans[-1][1]
    if (stop-start).days>=731:
        raise ValueError('Choose a chronological trial of no more than 731 calendar days, including embargoes.')
    result=[]
    for offset in range((stop-start).days+1):
        dt=start+timedelta(days=offset)
        role=next((k for k,(a,b) in zip(SETS,spans) if a<=dt<=b),'embargo')
        counts=workbench.counts(buckets[dt])
        if not original[dt]:
            status='No imported archive rows'
        elif not counts['imported_rows']:
            status='No imported rows in selected scope'
        elif not counts['labelled']:
            status='Imported rows, none eligible for scoring'
        else:
            status='Imported eligible observations'
        if role=='embargo':
            counts['late15']=None
        result.append(dict(date=dt.isoformat(),role=role,coverage=status,source_rows=original[dt],
                           eligible_for_role=role!='embargo' and counts['labelled']>0,**counts))
    return result


def trial(workbench,rows,source,choices,defaults):
    options={**defaults,**choices}
    controls={k:options[k] for k in CONTROL_KEYS}
    scope={k:options.get(k,'') or '' for k in ('origin','destination','carrier')}
    limits=(min(x.schedule.when for x in rows),max(x.schedule.when for x in rows))
    parsed=[workbench.iso_date(options[k]) for k in CONTROL_KEYS]
    if not limits[0]<=parsed[0]<=parsed[1]<parsed[2]<=parsed[3]<parsed[4]<=parsed[5]<=limits[1]:
        raise ValueError('Use ordered, disjoint training, calibration, and holdout dates within the archive.')
    for i in (1,3):
        if (parsed[i+1]-parsed[i]).days<2:
            raise ValueError('Keep at least one unused calendar day between each pair of blocks.')
    spans=list(zip(parsed[::2],parsed[1::2]))
    if any(not minimum<=(b-a).days+1<=maximum for (a,b),(minimum,maximum) in zip(spans,((7,180),(3,90),(3,90)))):
        raise ValueError('Use 7–180 training days, 3–90 calibration days and 3–90 held-out days.')
    all_scope=workbench.select(rows,scope['origin'] or None,scope['destination'] or None,scope['carrier'] or None,*limits)
    audit=[]; selected=[]
    for k,(a,b) in zip(SETS,spans):
        scoped=[r for r in all_scope if a<=r.schedule.when<=b]
        labelled=[r for r in scoped if r.status=='labelled'];selected.append(labelled)
        dated={r.schedule.when for r in scoped}
        classified_days={r.schedule.when for r in labelled}
        n=workbench.counts(scoped)
        audit.append(dict(name=k,days=(b-a).days+1,observed_days=len(dated),labelled_days=len(classified_days),
                     start=a.isoformat(),end=b.isoformat(),outcome_denominator=outcome_coverage.envelope(n),**n))
    out=dict(version=VERSION,source=dict(kind=source['kind'],sha256=source['snapshot_sha256'],
                 acquisition=source['operator_snapshot_date'],available=[d.isoformat() for d in limits]),
             controls={**controls,**scope},blocks=audit,model_sha256=None,metrics=None,support=None,date_sensitivity=None,warnings=[])
    out['calendar']=coverage_calendar(workbench,rows,all_scope,spans)
    out['embargo']=dict(dates=sum(r['role']=='embargo' for r in out['calendar']),
                        excluded_scoped_rows=sum(r['imported_rows'] for r in out['calendar'] if r['role']=='embargo'),
                        excluded_labelled_rows=sum(r['labelled'] for r in out['calendar'] if r['role']=='embargo'))
    if receipt:=source.get('archive_sample'):
        out['source']['archive_provenance']={k:receipt[k] for k in
            ('source_index','source_sha256','projection_sha256','fetched_bytes','monthly_archive_size',
             'sample_month','source_file_index_date','prefix_scope','n_admitted')}
    empty=[b['name'] for b in audit if b['labelled']<30 or min(b['late15'],b['labelled']-b['late15'])<3]
    prior_inadequate=[name for name in empty if name!='holdout']
    holdout_inadequate='holdout' in empty
    if prior_inadequate:
        out['warnings'].append('Earlier state withheld: training and calibration each need 30 eligible rows and three of each outcome; inadequate: '+', '.join(prior_inadequate)+'.')
    if holdout_inadequate:
        out['warnings'].append('Holdout scoring withheld: the holdout independently needs 30 eligible rows and three of each outcome.')
    if any(b['observed_days']<b['days'] for b in audit):
        out['warnings'].append('Dates without imported rows are unobserved, not zero scheduled flights.')
    carrier_set={r.schedule.carrier for r in all_scope}
    if len(carrier_set)<=1:
        out['warnings'].append('At most one reporting carrier is present in this scope; no cross-carrier transportability inference.')
    if any(b['labelled_days']<3 for b in audit):
        out['warnings'].append('At least one block has fewer than three eligible observed dates; this is weak chronological evidence.')
    if prior_inadequate: return out
    train,cal,test=selected
    prior,score=workbench.fit(train)
    training_cells=[Counter() for _ in NAMES]
    training_lates=[Counter() for _ in NAMES]
    for r in train:
        for i,key in enumerate(r.schedule.cells()):
            training_cells[i][key]+=1; training_lates[i][key]+=r.late
    bins=defaultdict(list)
    for r in cal:
        p,_=score(r.schedule)
        bins[f03.index(p)].append((p,r.late))
    cal_state={b:dict(n=len(z),prior=statistics.mean(p for p,_ in z),positive=sum(v for _,v in z),
                      mapped=(sum(v for _,v in z)+20*statistics.mean(p for p,_ in z))/(len(z)+20))
               for b,z in bins.items()}
    state=dict(version=STATE_VERSION,training_prior=prior,first_four_dates=parsed[:4],
               training=[[[list(k),n,training_lates[i][k]] for k,n in sorted(c.items())] for i,c in enumerate(training_cells)],
               calibration=cal_state)
    state['first_four_dates']=[x.isoformat() for x in state['first_four_dates']]
    out['model_sha256']=token(state)
    out['calibration_bins']={str(k):v for k,v in sorted(cal_state.items())}
    if holdout_inadequate: return out
    support=[Counter() for _ in NAMES]; missing_all=0; uncal=0
    points={m:[] for m in ('training_prior','raw','calibrated')}
    daily=[]
    for r in test:
        p,unseen=score(r.schedule); b=f03.index(p)
        post=cal_state[b]['mapped'] if b in cal_state else p
        daily.append((r.schedule.when.isoformat(),r.late,prior,p,post))
        uncal+=b not in cal_state; missing_all+=unseen
        for i,key in enumerate(r.schedule.cells()):
            n=training_cells[i][key]
            support[i]['unseen' if n==0 else 'sparse' if n<16 else 'supported']+=1
        for m,score_value in zip(points,(prior,p,post)):
            points[m].append((score_value,r.late))
    out['support']=[dict(group=k,**{c:x[c] for c in ('unseen','sparse','supported')}) for k,x in zip(NAMES,support)]
    out['all_feature_cells_unseen']=missing_all
    out['unmapped_calibration_bin']=uncal
    out['metrics']={m:workbench.report_metrics(p) for m,p in points.items()}
    out['date_sensitivity']=daily_sensitivity.audit(daily)
    if missing_all or uncal:
        out['warnings'].append('Unseen groups shrink toward the training prior; unmapped bins keep their raw score. Neither is a new calibration result.')
    if out['metrics']['calibrated']['brier']>=out['metrics']['training_prior']['brier']:
        out['warnings'].append('Calibrated Brier error did not improve on the training-rate baseline in this split.')
    return out


def page(r, settings, pin=None, error=None):
    esc=lambda x:escape(str(x),quote=True)
    top=('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
         f'<title>F03 | Frozen split audit</title><style>{STYLE}</style><main><p><a href="/">F03 · Flight delay workbench</a></p>'
         '<h1>Frozen split audit</h1><p>Retrospective schedule-only analysis of eligible arrivals. No individual predictions, current schedules, or travel recommendations.</p>')
    if error:
        return top+f'<section><h2>Split not accepted</h2><p role="alert">{esc(error)}</p><a href="/?view=audit">Reset audit</a></section></main></html>'
    src=r['source']; q=r['controls']
    body=f'<section><h2>Archive basis</h2><p>{esc(src["kind"])} · acquired {esc(src["acquisition"])} · available {esc(src["available"][0])} to {esc(src["available"][1])}. Original publication/schedule-as-of not verified.</p>'
    if proof:=src.get('archive_provenance'):
        body+=f'<p><strong>Bounded official cache, not a representative flight sample.</strong> <a href="{esc(proof["source_index"])}">BTS official archive index</a> · archive month {esc(proof["sample_month"])} · indexed file date {esc(proof["source_file_index_date"])}. '
        body+=f'Examined {proof["fetched_bytes"]:,} of {proof["monthly_archive_size"]:,} compressed bytes and admitted {proof["n_admitted"]:,} records. Separate local receipt and both fingerprints verified. {esc(proof["prefix_scope"])}</p>'
        body+=f'<p>Compressed archive prefix SHA-256: <code>{esc(proof["source_sha256"])}</code></p>'
    body+=f'<p>Projected CSV SHA-256: <code>{esc(src["sha256"])}</code></p></section>'
    body+='<form action="/" method="get"><input type="hidden" name="view" value="audit"><fieldset><legend>Editable date blocks</legend><div>'
    labels=('Training from','Training through','Calibration from','Calibration through','Holdout from','Holdout through')
    for k,label in zip(CONTROL_KEYS,labels):
        body+=f'<label for="{k}">{label}<input type="date" id="{k}" name="{k}" value="{esc(q[k])}" required></label>'
    body+='</div></fieldset><fieldset><legend>One scope across all blocks</legend><div>'
    for k,label,field in (('origin','Departure airport','origin'),('destination','Arrival airport','dest'),('carrier','Reporting carrier','carrier')):
        opts=set(settings[field])|({q[k]} if q[k] else set())
        body+=f'<label for="{k}">{label}<select id="{k}" name="{k}"><option value="">All imported</option>'
        body+=''.join(f'<option value="{esc(x)}"'+(' selected' if x==q[k] else '')+f'>{esc(x)}</option>' for x in sorted(opts))
        body+='</select></label>'
    body+='</div></fieldset><button>Run frozen split</button></form>'
    href=urlencode({'view':'audit',**q,'pin':token(r)})
    body+=f'<p><a href="/?{esc(href)}">{"Verified pinned split" if pin else "Bookmark exact split and findings"}</a> · Source, control and result fingerprint must all match on reopen.</p>'
    def table(title,heads,rows):
        return ('<div class="scroll" tabindex="0"><table><caption>'+title+'</caption><thead><tr>'+
                ''.join('<th scope="col">'+esc(h)+'</th>' for h in heads)+'</tr></thead><tbody>'+
                ''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>')
    body+='<section><h2>Timeline coverage and exclusions</h2>'+table('One-day minimum embargo between blocks',
        ('Block','Start','End','Observed / selected days','Labelled','Late ≥15 min','Cancelled','Diverted','Cancelled + diverted','Other excluded'),
        ([x['name'],x['start'],x['end'],f'{x["observed_days"]}/{x["days"]}',x['labelled'],x['late15'],x['cancelled'],x['diverted'],x['cancelled_and_diverted'],
          x['imported_rows']-x['labelled']-x['cancelled']-x['diverted']-x['cancelled_and_diverted']] for x in r['blocks']))
    body+=''.join(f'<p><strong>{esc(w)}</strong></p>' for w in r['warnings'])+'</section>'
    body+='<section><h2>Held-out outcome denominator</h2>'+outcome_coverage.description(r['blocks'][2]['outcome_denominator'])+'</section>'
    body+='<section><h2>Daily coverage audit</h2><p>Source rows count all imported routes in the bounded archive; scope rows count only your selected departure, arrival and carrier. A day with no rows is not a confirmed day without flights. Late share is defined only over eligible labeled arrivals for the selected historical scope.</p>'
    embargo=r['embargo']
    body+=f'<p>Embargo: <strong>{embargo["dates"]} days; {embargo["excluded_scoped_rows"]:,} imported scope rows withheld</strong> ({embargo["excluded_labelled_rows"]:,} would otherwise have eligible labels). No embargo row enters training, calibration, or holdout.</p>'
    for role in ('train','calibration','holdout','embargo'):
        heading={'train':'Training','calibration':'Calibration','holdout':'Holdout','embargo':'Embargo'}[role]
        body+=f'<details><summary>{heading} dates and eligibility</summary>'
        body+=table(f'{heading} imported counts, not a flight census',
            ('Date','Coverage','All source rows','Scope rows','Eligible','Late / eligible','Cancelled','Diverted','Cancelled + diverted','Other excluded'),
            ([x['date'],x['coverage'],x['source_rows'],x['imported_rows'],x['labelled'],
              f'{x["late15"]}/{x["labelled"]}' if x['labelled'] and role!='embargo' else 'Not scored',
              x['cancelled'],x['diverted'],x['cancelled_and_diverted'],
              x['imported_rows']-x['labelled']-x['cancelled']-x['diverted']-x['cancelled_and_diverted']]
             for x in r['calendar'] if x['role']==role))
        body+='</details>'
    body+=f'<p><a href="/?{esc(href)}&amp;format=json">Open exact aggregate evidence JSON</a>. No individual flight rows or probabilities are included.</p></section>'
    if r['metrics']:
        body+='<section><h2>Held-out comparison</h2>'+table('Identical held-out arrivals for all methods',('Method','Rows','Brier ↓','Average precision ↑'),
            ([LABELS[m],x['rows'],f'{x["brier"]:.6f}',f'{x["average_precision"]:.6f}'] for m,x in r['metrics'].items()))
        body+='<p>Lower Brier is better probability accuracy; higher average precision is better ranking of late outcomes. Both refer only to this imported holdout.</p>'
        body+='</section><section><h2>Why confidence may not transfer</h2>'+table('Training support for the later feature groups',('Schedule group','Unseen','1–15 examples','16+ examples'),
            ([x['group'],x['unseen'],x['sparse'],x['supported']] for x in r['support']))
        body+=f'<p>All groups unseen: {r["all_feature_cells_unseen"]}. Calibration-bin fallback: {r["unmapped_calibration_bin"]}.</p></section>'
    comparison=r['date_sensitivity']
    if comparison:
        body+='<section><h2>Is the benchmark driven by one date?</h2><p>Flight-weighted scores use every eligible row. Equal-date scores weight each observed date equally. Excluding one date recalculates only the holdout metric; it never refits, recalibrates, or changes the frozen model. This is sensitivity, not a confidence interval.</p>'
        body+=f'<p>{comparison["observed_dates"]} observed dates; largest date contributes {100*comparison["max_date_share"]:.1f}% of eligible holdout rows.</p>'
        fixed=comparison['flight_weighted_brier']; equal=comparison['equal_date_brier']
        body+=table('Same outcomes, two retrospective weightings',('Method','Flight-weighted Brier','Equal-date Brier'),
            ([LABELS[k],f'{x:.6f}',f'{equal[k]:.6f}' if equal is not None else 'Withheld (one date)'] for k,x in fixed.items()))
        rng=comparison['excluded_date_improvement_range']
        if rng:
            body+=f'<p>Calibrated improvement over earlier-rate baseline (positive is better): {comparison["flight_weighted_improvement"]:+.6f} flight-weighted, {comparison["equal_date_improvement"]:+.6f} equal-date. Leave-one-date range {rng[0]:+.6f} to {rng[1]:+.6f}.</p>'
        body+=''.join(f'<p><strong>{esc(h)}</strong></p>' for h in comparison['warnings'])
        body+='<details><summary>Review observed holdout date contributions</summary>'
        body+=table('Observed dates only; structurally absent dates are not counted',
            ('Date','Eligible','Late','Calibrated Brier','Improvement on date','Improvement without date'),
            ([z['date'],z['rows'],z['late'],f'{z["day_brier"]["calibrated"]:.6f}',f'{z["calibrated_improvement"]:+.6f}',
              'Withheld' if z['improvement_excluding_date'] is None else f'{z["improvement_excluding_date"]:+.6f}']
             for z in comparison['daily']))+'</details></section>'
    body+='<section><h2>Frozen earlier state</h2>'
    if r['model_sha256']:
        body+=f'<p>Training and calibration only fingerprint: <code>{r["model_sha256"]}</code>. Holdout outcomes do not enter this fingerprint or determine whether earlier state is shown.</p>'
        if r['metrics'] is None:
            body+='<p>The earlier state is valid for this selected study. No later metric is released because the holdout did not qualify.</p>'
        body+=table('Frozen earlier calibration map',('Bin index','Rows','Late labels','Raw mean','Mapped score'),
                    ([k,z['n'],z['positive'],f'{z["prior"]:.4f}',f'{z["mapped"]:.4f}'] for k,z in r['calibration_bins'].items()))
    else:
        body+='<p>No earlier-state fingerprint is available: the selected training or calibration block is inadequately supported.</p>'
    body+='</section>'
    body+='<section><h2>Method</h2><p>Only scheduled group features are allowed: reporting carrier, directed route, departure block, planned elapsed time, and weekday/weekend. No weather, actual timing, disruption or arrival label is an input to scoring. Cancellation, diversion and missing labels stay in denominator accounting, outside calibration and scoring. Scores shrink to an earlier fitted rate and are mapped only with the disjoint calibration block. The trial is retrospective, selected by the operator, and cannot establish statistical superiority or expose an individual flight probability.</p></section>'
    return top+body+'</main></html>'
