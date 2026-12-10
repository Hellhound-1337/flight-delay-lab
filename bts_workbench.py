"""Bounded offline historical evaluation for BTS Reporting Carrier CSVs."""
from __future__ import annotations

import argparse, collections, csv, hashlib, html, io, json, math, re, statistics
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import f03
import bts_recent
import outcome_coverage

SOURCE='https://www.transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ'
SCHEMA=('FlightDate','Reporting_Airline','Flight_Number_Reporting_Airline',
        'Origin','Dest','CRSDepTime','CRSElapsedTime','Cancelled','Diverted','ArrDelay')
FEATURES=('reporting carrier','directional route','origin-local scheduled departure hour block',
          'scheduled elapsed block','scheduled local weekday/weekend')
MAX_BYTES=24*1024*1024
MAX_ROWS=100000
REASONS=('labelled','cancelled','diverted','cancelled_and_diverted','missing_arrival_label','missing_disruption_flag','invalid_schedule')
THRESHOLD=.20


@dataclass(frozen=True,slots=True)
class Schedule:
    when: date
    carrier: str
    origin: str
    dest: str
    dep: int | None
    elapsed: int | None

    def cells(self):
        return ((self.carrier,self.origin,self.dest),
                (self.origin,self.dest,self.dep//360),
                (self.dep//360,self.elapsed//90,self.when.weekday()>=5))


@dataclass(frozen=True,slots=True)
class Observed:
    schedule: Schedule
    status: str
    late: int | None


def plain_int(s):
    if not re.fullmatch(r'[+-]?\d{1,5}(?:\.0+)?',s):
        return None
    return int(s.partition('.')[0])


def clock(s):
    if not re.fullmatch(r'\d{1,4}',s):
        return None
    value=int(s)
    if value==2400:
        return 1439  # Label as end-of-day with recorded FlightDate; never recast into next day's split.
    h,m=divmod(value,100)
    return h*60+m if h<24 and m<60 else None


def iso_date(s):
    d=date.fromisoformat(s)
    if d.isoformat()!=s:
        raise ValueError('Expected ISO date YYYY-MM-DD')
    return d


def parse(b,vintage):
    if not 0<len(b)<=MAX_BYTES:
        raise ValueError('Reporting Carrier CSV is empty or exceeds 24 MiB. Project authorized fields locally first.')
    rd=csv.reader(io.StringIO(b.decode('utf-8-sig'),newline=''),strict=True)
    head=next(rd,[])
    # BTS's full export convention may include one trailing empty column.
    if head and head[-1]=='':
        strip=True
        head=head[:-1]
    else:
        strip=False
    if not 1<=len(head)<=150 or len(head)!=len(set(head)) or not set(SCHEMA)<=set(head):
        raise ValueError('Not the BTS Reporting Carrier schema. Arrivals-grid exports lack explicit disruption fields.')
    idx=[head.index(c) for c in SCHEMA]
    rows=[]; keys=set()
    for n,r in enumerate(rd,2):
        if len(rows)>=MAX_ROWS:
            raise ValueError('More than 100,000 input rows. Filter your authorized data locally first.')
        if strip:
            if not r or r[-1]!='':
                raise ValueError(f'Invalid trailing column at line {n}')
            r=r[:-1]
        if len(r)!=len(head):
            raise ValueError(f'Malformed CSV row at line {n}')
        d,c,fl,o,dest,h,el,k,v,y=[r[i].strip() for i in idx]
        day=iso_date(d)
        if day<date(1987,10,1) or day>vintage:
            raise ValueError(f'Flight date outside declared historical source period at line {n}')
        if not re.fullmatch(r'[A-Z0-9]{2,3}(?:\([0-9]{1,3}\))?',c) or not re.fullmatch(r'\d{1,5}',fl):
            raise ValueError(f'Invalid Reporting Carrier code or flight number at line {n}')
        if not re.fullmatch(r'[A-Z]{3}',o) or not re.fullmatch(r'[A-Z]{3}',dest) or o==dest:
            raise ValueError(f'Invalid origin/destination at line {n}')
        dep=clock(h); elapsed=plain_int(el)
        key=(d,c,int(fl),o,dest)
        if key in keys:
            raise ValueError(f'Duplicate scheduled identity at line {n}; correct or isolate the source before modelling')
        keys.add(key)
        sched=Schedule(day,c,o,dest,dep,elapsed)
        cancelled=plain_int(k); diverted=plain_int(v)
        if k and cancelled not in (0,1) or v and diverted not in (0,1):
            raise ValueError(f'Invalid disruption flag at line {n}')
        y=plain_int(y)
        if cancelled==1 and diverted==1:
            status='cancelled_and_diverted'
        elif cancelled==1:
            status='cancelled'
        elif diverted==1:
            status='diverted'
        elif cancelled is None or diverted is None:
            status='missing_disruption_flag'
        elif dep is None or elapsed is None or not 1<=elapsed<=1440:
            status='invalid_schedule'
        elif y is None or not -1440<=y<=10080:
            status='missing_arrival_label'
        else:
            rows.append(Observed(sched,'labelled',int(y>=15)))
            continue
        rows.append(Observed(sched,status,None))
    if not rows:
        raise ValueError('No CSV records')
    return rows


def counts(rows):
    bucket=collections.Counter(x.status for x in rows)
    return {'imported_rows':len(rows),**{k:bucket.get(k,0) for k in REASONS},
            'late15':sum(x.late==1 for x in rows)}


def select(rows,origin,dest,carrier,start,end):
    return [x for x in rows if (origin is None or x.schedule.origin==origin)
            and (dest is None or x.schedule.dest==dest)
            and (carrier is None or x.schedule.carrier==carrier)
            and start<=x.schedule.when<=end]


def fit(train):
    prior=statistics.mean(x.late for x in train)
    n=[collections.Counter() for _ in range(3)]
    k=[collections.Counter() for _ in range(3)]
    for x in train:
        for i,c in enumerate(x.schedule.cells()):
            n[i][c]+=1
            k[i][c]+=x.late
    def score(sched):
        cells=sched.cells()
        parts=[(k[i][c]+16*prior)/(n[i][c]+16) for i,c in enumerate(cells)]
        return statistics.mean(parts),all(not n[i][c] for i,c in enumerate(cells))
    return prior,score


def report_metrics(points):
    p,y=map(list,zip(*points))
    observed=sum(y)
    tp=sum(a>=THRESHOLD and b for a,b in points)
    fp=sum(a>=THRESHOLD and not b for a,b in points)
    return {'rows':len(p),'late15':observed,'observed_rate':statistics.mean(y),
            'brier':round(statistics.mean((a-b)**2 for a,b in points),7),
            'average_precision':round(f03.grouped_ap(p,y),7) if observed and observed<len(p) else None,
            'confusion_at_0_20':{'tn':len(p)-observed-fp,'fp':fp,'fn':observed-tp,'tp':tp},
            'reliability':f03.reliability(p,y)}


def evaluate(source,rows,start,end,train_days,cal_days,test_days,folds):
    if train_days not in range(7,181) or cal_days not in range(3,91) or test_days not in range(3,91) or not 1<=folds<=8:
        raise ValueError('Choose 7–180 training, 3–90 calibration, 3–90 test days and 1–8 folds.')
    delta=lambda n:timedelta(days=n)
    buckets=collections.defaultdict(list)
    for x in rows:
        buckets[x.schedule.when].append(x)
    audits=[]
    merged=collections.defaultdict(list)
    dated=[] if source['kind']=='official-month-projected' else None
    for i in reversed(range(folds)):
        stop=end-delta(i*test_days); t0=stop-delta(test_days-1)
        c1=t0-delta(2);c0=c1-delta(cal_days-1)
        d1=c0-delta(2);d0=d1-delta(train_days-1)
        if d0<start:
            continue
        ranges={'train':(d0,d1),'calibration':(c0,c1),'holdout':(t0,stop)}
        scopes={name:[x for j in range((last-first).days+1) for x in buckets.get(first+delta(j),[])]
                for name,(first,last) in ranges.items()}
        audited={'dates':{name:[a.isoformat(),b.isoformat()] for name,(a,b) in ranges.items()},
                 'blocks':{k:counts(v) for k,v in scopes.items()},
                 'embargo_dates':[str(d1+delta(1)),str(c1+delta(1))]}
        blocks=[[x for x in scopes[k] if x.status=='labelled'] for k in ranges]
        if any(len(b)<30 or sum(x.late==1 for x in b)<3 or sum(x.late==0 for x in b)<3 for b in blocks):
            audits.append({**audited,'status':'Withheld: each block requires ≥30 labelled rows and ≥3 of each class'});continue
        train,cal,test=blocks
        prior,score=fit(train)
        bands=collections.defaultdict(list)
        for x in cal:
            p,_=score(x.schedule)
            bands[f03.index(p)].append((p,x.late))
        mapped={b:(sum(y for _,y in z)+20*statistics.mean(p for p,_ in z))/(len(z)+20) for b,z in bands.items()}
        raw=[score(x.schedule) for x in test]
        outcomes=[x.late for x in test]
        probabilities={'training_prior':[prior]*len(raw),'raw':[p for p,_ in raw],
                       'calibrated':[mapped.get(f03.index(p),p) for p,_ in raw]}
        if dated is not None:
            dated.extend((str(x.schedule.when), y, probabilities['training_prior'][i],
                          probabilities['raw'][i], probabilities['calibrated'][i])
                         for i,(x,y) in enumerate(zip(test,outcomes)))
        points={m:list(zip(s,outcomes)) for m,s in probabilities.items()}
        for m,p in points.items():
            merged[m].extend(p)
        audits.append({**audited,'status':'Evaluated retrospectively','training_prior':prior,
                       'all_feature_cells_unseen':sum(unseen for _,unseen in raw),
                       'calibration_bins':{str(b):{'rows':len(z),'estimate':mapped[b]} for b,z in sorted(bands.items())},
                       'methods':{m:report_metrics(p) for m,p in points.items()}})
    sensitivity={}
    if dated is not None:
        from daily_sensitivity import audit
        sensitivity['holdout_date_sensitivity']=audit(dated)
    return {**sensitivity,'source':source,'scope':('Historical aggregate replay only, conditional on valid non-cancelled and non-diverted arrivals. '
          'No individual flight score, live travel advice, or archived schedule-as-of guarantee. '
          'All denominators describe imported rows, not all scheduled operations. Weather is intentionally excluded.'),
            'filters':{'date_start':str(start),'date_end':str(end)},
            'feature_allowlist':list(FEATURES),'counts':counts(rows),'folds':audits,
            'test_combined':{m:report_metrics(p) for m,p in merged.items()},
            'notes':'Fixed chronological windows with one empty embargo day between training, calibration and test. '
                    'Disjoint test folds. Later runs may use earlier holdout observations in training as the calendar advances. '
                    'Events repeated across training folds but never across combined held-out scores. No optimization based on holdout.'}


def assessment(raw,source_kind,vintage,origin=None,dest=None,carrier=None,start=None,end=None,
               train_days=14,cal_days=5,test_days=5,folds=3,expected=None,parsed=None,official_receipt=None):
    if source_kind not in ('operator-bts','fictional','official-range','official-month-projected'):
        raise ValueError('Declare the authorized input type')
    sha=hashlib.sha256(raw).hexdigest()
    if expected is not None and expected!=sha:
        raise ValueError('CSV fingerprint mismatch')
    vintage=iso_date(vintage)
    if vintage>date.today():
        raise ValueError('Snapshot date cannot be in the future')
    rows=parse(raw,vintage) if parsed is None else parsed
    available_min=min(x.schedule.when for x in rows);available_max=max(x.schedule.when for x in rows)
    a=iso_date(start) if start else available_min
    b=iso_date(end) if end else available_max
    if not available_min<=a<=b<=available_max:
        raise ValueError('Date filter must be within the observed imported date range')
    if (b-a).days>730:
        raise ValueError('Limit a query to 731 calendar days to avoid code reuse and scope drift')
    source=dict(kind=source_kind,provider=('USDOT BTS (operator-declared)' if source_kind=='operator-bts' else
                'USDOT BTS official partial archive' if source_kind=='official-range' else 'Fictional demonstration generated by F03'),
                citation=SOURCE if source_kind!='fictional' else None,snapshot_sha256=sha,bytes=len(raw),
                latest_observation=str(available_max),operator_snapshot_date=str(vintage),
                publication_date=None,as_of_certified=False,
                vintage_basis='Operator declaration is not archival proof of original schedule or revisions')
    if official_receipt is not None and source_kind=='official-month-projected':
        source.update(provider='USDOT BTS complete official month; fixed 12-direction projection',
                      archive_month_review=official_receipt, index_listed_zip_release=official_receipt['index_release_date'],
                      vintage_basis='Exact pinned source and index release; original schedule-as-of history remains unverified.')
    elif official_receipt is not None:
        source['archive_sample']=official_receipt
        source['vintage_basis']='Official ZIP index and verified byte-range acquisition; original published schedule-as-of history remains unverified.'
    chosen=select(rows,origin,dest,carrier,a,b)
    ans=evaluate(source,chosen,a,b,train_days,cal_days,test_days,folds)
    ans['filters'].update(origin=origin,destination=dest,carrier=carrier)
    ans['outcome_denominator']=outcome_coverage.envelope(ans['counts'])
    ans['window_settings']=dict(train_days=train_days,cal_days=cal_days,test_days=test_days,folds=folds,
                                test_folds_evaluated=sum(f['status']=='Evaluated retrospectively' for f in ans['folds']))
    available={k:collections.Counter(getattr(x.schedule,k) for x in rows if a<=x.schedule.when<=b) for k in ('origin','dest','carrier')}
    routes=collections.defaultdict(list)
    by_date=collections.defaultdict(list)
    for x in chosen:
        routes[x.schedule.origin,x.schedule.dest].append(x)
        by_date[x.schedule.when].append(x)
    span=(b-a).days+1
    ans['scope_detail']={'available_filters':{k:sorted(v.items(), key=lambda z:(-z[1],z[0])) for k,v in available.items()},
        'calendar_days':span,'dates_with_observations':len(by_date),
        'dates_without_observations':span-len(by_date),'directional_routes':len(routes),
        'source_calendar_counts':{str(a+timedelta(days=i)):counts(by_date.get(a+timedelta(days=i),[])) for i in range(span)},
        'largest_directional_routes':[{'origin':o,'dest':d,**counts(v)} for (o,d),v in sorted(routes.items(),key=lambda z:(-len(z[1]),z[0]))[:15]]}
    return ans

def demo_bytes():
    """Fresh authored fixture, explicitly fictional and not a real-world benchmark."""
    out=io.StringIO(newline='')
    writer=csv.writer(out)
    writer.writerow([*SCHEMA,'DepDelay','Tail_Number','WeatherDelay'])
    for i in range(47):
        day=date(2024,4,1)+timedelta(days=i)
        for j in range(40):
            o,d,c=(('XAA','XCC','ZX') if j<20 else ('XBB','XDD','ZY'))
            category=j%20
            cancelled=int(category==18 and i%3==0)
            diverted=int(category==19 and i%4==0)
            late=(i*3+category*7)%20<(2 if category<10 else 8)
            arr='' if cancelled or diverted else (36 if late else -4)
            writer.writerow([str(day),c,1000+j,o,d,'0720' if category<10 else '1910','95',
                             cancelled,diverted,arr,'9999','unused','9999'])
    return out.getvalue().encode()


def compare_scope(primary,other):
    if primary['source']['snapshot_sha256']!=other['source']['snapshot_sha256']:
        raise ValueError('Comparison requires the same archive bytes')
    return {**primary,'comparison':{
        'scope':'Descriptive comparison of selected cohorts; filters may overlap and do not establish causality or airport reliability.',
        'filters':other['filters'],'counts':other['counts'],'availability':other['scope_detail']['dates_with_observations'],
        'outcome_denominator':other['outcome_denominator'],
        'holdout':other['test_combined'],'windows':other['window_settings']}}


PRIMARY_FILTERS=(('origin','origin'),('dest','destination'),('carrier','carrier'),
                 ('start','date_start'),('end','date_end'))


WINDOW_LIMITS={'train_days':(7,180),'cal_days':(3,90),'test_days':(3,90),'folds':(1,8)}


def scope_query(query,settings):
    from urllib.parse import parse_qs
    fields=parse_qs(query,keep_blank_values=True,max_num_fields=16)
    known={'format',*(v for _,v in PRIMARY_FILTERS),'compare_origin','compare_destination','compare_carrier',*WINDOW_LIMITS}
    if set(fields)-known or any(len(v)!=1 for v in fields.values()):
        raise ValueError('Use each known scope field once.')
    def supplied(name,default=None):
        return fields[name][0] or None if name in fields else default
    effective={**settings,**{k:supplied(v,settings[k]) for k,v in PRIMARY_FILTERS}}
    for key,(low,high) in WINDOW_LIMITS.items():
        if key in fields:
            value=fields[key][0]
            if not re.fullmatch(r'[0-9]{1,3}',value) or not low<=int(value)<=high:
                raise ValueError('Invalid '+key.replace('_',' ')+'; choose '+str(low)+'–'+str(high)+'.')
            effective[key]=int(value)
    other={k:supplied('compare_'+v) for k,v in PRIMARY_FILTERS[:3]}
    if any(v and not re.fullmatch('[A-Z0-9()]{2,8}',v)
           for v in (*(effective[k] for k in ('origin','dest','carrier')),*other.values())):
        raise ValueError('Enter uppercase BTS airport or reporting carrier codes.')
    fmt=supplied('format','html')
    if fmt not in ('html','json'): raise ValueError('Choose HTML or aggregate evidence JSON.')
    return effective,other,fmt


def audit_from_scope(data):
    from urllib.parse import urlencode
    if not data['folds']: return None
    spans=data['folds'][-1]['dates']
    keys=('tr0','tr1','ca0','ca1','ho0','ho1')
    dates=[d for role in ('train','calibration','holdout') for d in spans[role]]
    return '/?'+urlencode({'view':'audit',**{k:data['filters'][k] or '' for k in ('origin','destination','carrier')},
                          **dict(zip(keys,dates))})


def reviewed_monthly_context():
    from published_context import load_context
    try:
        return load_context()
    except (ValueError, OSError):
        return None


def markup(result, *, live_controls=False):
    from urllib.parse import urlencode
    esc=lambda x:html.escape('' if x is None else str(x))
    css="""body{margin:0 auto;padding:1.1rem;max-width:71rem;background:#edf3fa;color:#1a3047;font:16px/1.55 system-ui}
      h1{font-size:clamp(1.8rem,6vw,2.75rem);line-height:1.1;margin:.35em 0}
      section,form{background:#fff;border:1px solid #bdcbda;border-radius:.75rem;padding:1rem;margin-top:1rem}
      form{display:flex;flex-wrap:wrap;gap:.8rem}label{display:flex;flex-direction:column;min-width:0;max-width:100%}input,select,button{font:inherit;border:1px solid #476583;border-radius:.3rem;padding:.4rem;max-width:100%}
      button{color:#fff;background:#1a4769;align-self:end}a{color:#174775}
      :focus-visible{outline:3px solid #1369b2;outline-offset:2px}
      .scroll{overflow:auto}table{width:100%;border-collapse:collapse}
      td,th{text-align:left;padding:.45rem;border-bottom:1px solid #bfceda}
      caption{font-weight:700;text-align:left}svg{max-width:30rem;width:100%;height:auto}
      .pill{background:#d3e5f5;display:inline-block;padding:.15rem .55rem;border-radius:2rem}@media(max-width:540px){form{display:grid;grid-template-columns:minmax(0,1fr)}form input,form select{box-sizing:border-box;width:100%;min-width:0}}
    """
    title='F03 | Flight Delay Research'
    top=f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{css}</style></head><body><a href="#workbench">Skip to workbench</a><main id="workbench" tabindex="-1"><p>F03 · Transportation analytics</p><h1>Flight Delay Research</h1>'
    if 'error' in result:
        return top+f'<section><h2>Request unavailable</h2><p>{esc(result["error"])}</p><a href="/">Reset filters</a></section></main></body></html>'
    def table(caption,headers,rows):
        head=''.join(f'<th scope="col">{esc(x)}</th>' for x in headers)
        body=''.join('<tr>'+''.join(f'<td>{esc(x)}</td>' for x in row)+'</tr>' for row in rows)
        return f'<div class="scroll" tabindex="0"><table><caption>{esc(caption)}</caption><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
    def metrics(methods):
        return [[m,v['rows'],v['late15'],v['brier'],v['average_precision'],
                 '/'.join(str(n) for n in v['confusion_at_0_20'].values())] for m,v in methods.items()]
    headers=('Method','Rows','Late ≥15','Brier ↓','Avg. precision ↑','TN/FP/FN/TP at 20%')
    source=result['source']; selection=result['filters']
    badge=('FICTIONAL FIXTURE · NOT FLIGHT DATA' if source['kind']=='fictional' else
           'OFFICIAL BTS COMPLETE MONTH · 12 DIRECTIONS ONLY' if source['kind']=='official-month-projected' else
           'OFFICIAL BTS PARTIAL ARCHIVE · NOT A CENSUS' if source['kind']=='official-range' else 'OPERATOR-IMPORTED BTS SCHEMA · HISTORICAL ONLY')
    comparison=result.get('comparison',{})
    form=''
    dims=result['scope_detail']['available_filters']
    if live_controls:
        def chooser(k,label,value,available,prefix=''):
            if value is not None and value not in dict(available):
                available=[*available,(value,0)]
            choices='<option value="">All present</option>'+''.join(
                f'<option'+(' selected' if c==value else '')+f' value="{esc(c)}">{esc(c)} ({n:,})</option>'
                for c,n in available)
            return f'<label>{label}<select name="{prefix}{k}">{choices}</select></label>'
        dims_fields=(('origin','Origin',dims['origin']),('destination','Destination',dims['dest']),('carrier','Carrier',dims['carrier']))
        form=('<form action="/" method="get">' + ''.join(chooser(k,label,selection[k],opts) for k,label,opts in dims_fields)
             + ''.join(f'<label>{label}<input name="{k}" value="{esc(selection[k])}" maxlength="10"></label>'
                       for k,label in (('date_start','Start date'),('date_end','End date')))
             + ''.join(chooser(k,'Compare '+label.lower(),comparison.get('filters',{}).get(k),opts,'compare_') for k,label,opts in dims_fields)
             +''.join(f'<label>{label}<input name="{k}" type="number" min="{WINDOW_LIMITS[k][0]}" max="{WINDOW_LIMITS[k][1]}" required value="{result["window_settings"][k]}"></label>'
                       for k,label in zip(WINDOW_LIMITS,('Training days','Calibration days','Holdout days','Candidate folds')))
             +'<button>Apply filters</button></form>')
        params={k:(v or '') for k,v in selection.items()}
        params.update({k:result['window_settings'][k] for k in WINDOW_LIMITS})
        params.update({'compare_'+k:v for k,v in comparison.get('filters',{}).items() if v is not None and k in ('origin','destination','carrier')})
        q=urlencode(params)
        form+=f'<p><a href="/?{esc(q)}&amp;format=json">Export aggregate JSON for this exact scope</a></p>'
        URL=audit_from_scope(result)
        if URL:
            form+=f'<p><a href="{esc(URL)}">Open frozen split audit</a> for this scope and the latest configured split.</p>'
        else:
            form+='<p>No complete configured date split fits this selected range; broaden the historical window to open a scoped frozen audit.</p>'
    def reliability_table(title, methods):
        if not methods: return ''
        return table(title,('Method','From','To','Count','Mean forecast','Observed fraction'),
                     [[name,b['low'],b['high'],b['count'],
                       round(b['mean_prediction'],4) if b['count'] else 'Not observed',
                       round(b['observed_rate'],4) if b['count'] else 'Not observed']
                      for name in ('training_prior','raw','calibrated') for b in methods[name]['reliability']])
    model=result['test_combined']
    body=''
    if model:
        body+=table('Disjoint test windows combined',headers,metrics(model))
        bins=model['calibrated']['reliability']
        body+=table('Calibrated reliability; empty score ranges explicitly shown',
                    ('From','To','Count','Mean forecast','Observed fraction'),
                    [[b['low'],b['high'],b['count'],
                      round(b['mean_prediction'],4) if b['mean_prediction'] is not None else 'Not observed',
                      round(b['observed_rate'],4) if b['observed_rate'] is not None else 'Not observed'] for b in bins])
        dots=''.join(f'<circle cx="{25+235*b["mean_prediction"]:.2f}" cy="{167-147*b["observed_rate"]:.2f}" r="4" fill="#126c95" />'
                     for b in bins if b['count'])
        plot='<svg viewBox="0 0 285 190" role="img" aria-label="Reliability: horizontal predicted probability and vertical observed fraction"><path d="M25 20 V167 H260 M25 167 L260 20" fill="none" stroke="#597080"/><text x="25" y="184" font-size="11">0 · predicted probability</text><text x="252" y="184" font-size="11">1</text>'+dots+'</svg>'
        body=plot+body
    else:
        body='<p>No test fold evaluated. Widen this filter, extend the historical archive or examine the support counts.</p>'
    details=''
    for i,fold in enumerate(result['folds'],1):
        detail=table('Block date ranges and source counts',('Block','Start','End','Imported','Labelled','Late'),
                    [[k,*fold['dates'][k],v['imported_rows'],v['labelled'],v['late15']] for k,v in fold['blocks'].items()])
        if fold.get('methods'):
            detail+=table('Fold metrics',headers,metrics(fold['methods']))
            detail+='<p>Separate chronological holdout only. Sparse or empty bins do not validate observed reliability. Counts are flights, not independent days.</p>'
            detail+=reliability_table('Holdout reliability by method and score bucket',fold['methods'])
        details+=f'<details><summary>Fold {i}: {esc(fold["status"])}</summary>{detail}</details>'
    if daily:=result.get('holdout_date_sensitivity'):
        f=lambda x: f'{x:+.6f}' if x is not None else 'Not observed'
        removed=daily['excluded_date_improvement_range']
        body+='<h3>Holdout date sensitivity</h3><p>Day-block diagnostics on the exact fixed held-out predictions, not a confidence interval or evidence about future dates.</p>'
        body+=table('Calibrated improvement over earlier-rate Brier; positive is better',
                    ('Measure','Observed value'),[
                    ('Eligible holdout dates',daily['observed_dates']),
                    ('Flight-weighted change',f(daily['flight_weighted_improvement'])),
                    ('Equal-date change',f(daily['equal_date_improvement'])),
                    ('Omit one observed date',f(removed[0])+' to '+f(removed[1]) if removed else 'Not observed')])
        body+=''.join(f'<p>{esc(w)}</p>' for w in daily['warnings'])
    scope=result['scope_detail']
    prov=source.get('archive_sample')
    pnote=(f'<p>Official {esc(prov["sample_month"])} prefix: {prov["fetched_bytes"]:,} compressed bytes; '
           f'{prov["n_admitted"]:,} admitted raw records. File index {esc(prov["source_file_index_date"])}; '
           f'{esc(prov["prefix_scope"])}</p>') if prov else ''
    if month:=source.get('archive_month_review'):
        pnote=(f'<p>Verified complete September archive; showing all {month["selected_projection_rows"]:,} admitted rows in the 12 predeclared directions between ATL, DEN, DFW and ORD across {month["calendars_days"]} days. '
               f'Official ZIP index release {esc(month["index_release_date"])}. Not all US routes or an original schedule archive. '
               f'Full source and projected bytes verified from the released archive; no network fetch on launch.</p>')
    availability=f'<p>Dates with observations: {scope["dates_with_observations"]}/{scope["calendar_days"]}. No records on the other {scope["dates_without_observations"]} dates means missing sample coverage, not no flights.</p>'
    routes=table('Largest available directional route groups, not network rankings',
                 ('Origin','Destination','Imported','Labelled','Cancelled','Diverted'),[
        [x['origin'],x['dest'],x['imported_rows'],x['labelled'],x['cancelled'],x['diverted']]
        for x in scope['largest_directional_routes']])
    calendar_table=table('Calendar imported/eligible/disrupted denominators',('Date','Imported rows','Labelled','Late','Cancelled','Diverted'),[
        [d,v['imported_rows'],v['labelled'],v['late15'],v['cancelled'],v['diverted']] for d,v in scope['source_calendar_counts'].items()])
    cmp=''
    if comparison:
        cm=comparison['counts']; mix=comparison['filters']
        fixed=table('Side-by-side observed archive subset counts',('Measure','Primary','Comparison'),[
            [k.replace('_',' '),v,cm[k]] for k,v in result['counts'].items()])
        factors=f'Origin {mix["origin"] or "all"}, destination {mix["destination"] or "all"}, carrier {mix["carrier"] or "all"}.'
        cmp=(f'<section><h2>Compare selected scope</h2><p>{esc(factors)} {esc(comparison["scope"])}</p>{fixed}'
             +outcome_coverage.description(comparison['outcome_denominator'])
             + (table('Comparison disjoint test evidence',headers,metrics(comparison['holdout'])) if comparison['holdout']
                 else '<p>Comparison has no matching supported holdout; no model metric is inferred.</p>')+'</section>')
    source_link=f'<a href="{SOURCE}">BTS field definitions</a>' if source['citation'] else ''
    period_context=''
    if context:=result.get('published_aggregate_context'):
        table2a=table('Table 2A — reported arrivals, selected airports only',
                      ('Airport','Reported arrivals','Published on-time %','Page'),
                      [[r['airport'],f"{r['reported_arrivals']:,}",r['published_ontime_pct'],r['page']]
                       for r in context['airports']])
        sys=context['system']
        table6a=table('Table 6A — system-wide scheduled operations, separate denominator',
                      ('Reporting airports','Scheduled operations','Canceled','Canceled %','Page'),
                      [[sys['airports'],f"{sys['scheduled']:,}",f"{sys['cancelled']:,}",
                        context['system_cancellation_pct_computed'],sys['page']]])
        period_context=(f'<section><h2>Published monthly context · {esc(context["period"])}</h2>'
                        f'<p>Separate reference only. Not the selected archive or input to any model score. '
                        f'<a href="{esc(context["report_url"])}">US DOT report</a> · release {esc(context["release_date"])}.</p>'
                        f'{table2a}<p>Selected arrival total: {context["airport_arrivals_sum_for_four_airports_only"]:,}. '
                        f'Not the system-wide or completed-arrival denominator. See separate report comparison in the source review.</p>{table6a}'
                        f'<p>No route/day reconciliation, holdout, or representativeness claim. {esc(context["limits"])}</p></section>')
    elif result.get('published_aggregate_context_status')=='unavailable':
        period_context='<section><h2>Published monthly context unavailable</h2><p>The pinned publication reference is missing or changed. Historical replay is unchanged.</p></section>'
    return (top+f'<p class="pill">{badge}</p><section><h2>Dataset and provenance</h2><p>{esc(result["scope"])}</p><p>'
            f'{esc(source["provider"])} · last observation {esc(source["latest_observation"])} · operator snapshot '
            f'{esc(source["operator_snapshot_date"])}; publication/vintage unverified. {source_link}</p>{pnote}</section>{form}'
            '<section><h2>Outcome coverage</h2>'+table('Imported subset, not a certified flight census',('Outcome','Rows'),
            [[k.replace('_',' '),v] for k,v in result['counts'].items()])+
            '<h3>Late outcome denominator</h3>'+outcome_coverage.description(result['outcome_denominator'])+
            f'</section>{cmp}<section><h2>Archive coverage</h2>{availability}<details><summary>Daily support and route details</summary>{calendar_table}{routes}</details></section><section><h2>Chronological validation</h2><p>{esc(result["notes"])}</p>{body}{details}</section>{period_context}</main></body></html>')


def online_view(raw,demo,vintage,port,settings,official=None,month_review=None):
    from http.server import BaseHTTPRequestHandler,HTTPServer
    from urllib.parse import parse_qs,urlsplit
    import sys
    import window_audit
    parsed=parse(raw,iso_date(vintage))
    kind='official-month-projected' if month_review is not None else 'official-range' if official is not None else 'fictional' if demo else 'operator-bts'
    def assess(filters):
        return assessment(raw,kind,vintage,parsed=parsed,official_receipt=month_review or official,**filters)
    initial=assess(settings)
    from published_context import attach_context
    monthly_context=reviewed_monthly_context()
    audit_options={k:sorted({getattr(r.schedule,k) for r in parsed}) for k in ('origin','dest','carrier')}
    def process(query):
        audit_query=parse_qs(query,keep_blank_values=True,max_num_fields=16)
        if audit_query.get('view')==['audit']:
            try:
                if set(audit_query)-{'view','origin','destination','carrier','format','pin',*window_audit.CONTROL_KEYS} or any(len(v)!=1 for v in audit_query.values()):
                    raise ValueError('Unknown or repeated audit controls.')
                params={k:v[0] for k,v in audit_query.items()}
                for k,field in (('origin','origin'),('destination','dest'),('carrier','carrier')):
                    if params.get(k) and params[k] not in audit_options[field]:
                        raise ValueError('Choose an airport or reporting carrier from the imported scope.')
                if initial['folds']:
                    default_split=initial['folds'][-1]['dates']
                    values=[d for k in window_audit.SETS for d in default_split[k]]
                elif set(window_audit.CONTROL_KEYS)<=params.keys():
                    values=[params[k] for k in window_audit.CONTROL_KEYS]
                else:
                    raise ValueError('No candidate chronological split from the selected service window; use a broader archive or startup date range.')
                defaults=dict(zip(window_audit.CONTROL_KEYS,values))
                defaults.update(origin=settings['origin'],destination=settings['dest'],carrier=settings['carrier'])
                r=window_audit.trial(sys.modules[__name__],parsed,initial['source'],params,defaults)
                pin=params.get('pin')
                if pin is not None and pin!=window_audit.token(r):
                    raise ValueError('Pinned source, controls or result changed; reopen an unpinned view to review the new state.')
                if params.get('format','html')=='json':
                    return 200,'application/json',json.dumps(r,allow_nan=False)
                if params.get('format','html')!='html':
                    raise ValueError('Choose HTML or aggregate evidence JSON.')
                return 200,'text/html',window_audit.page(r,audit_options,pin)
            except ValueError as exc:
                return 400,'text/html',window_audit.page(None,None,error=str(exc))
        effective,other,fmt=scope_query(query,settings)
        data=assess(effective) if query else initial
        if any(other.values()):
            data=compare_scope(data,assess(effective|other))
        data=attach_context(data,monthly_context)
        if fmt=='json':
            return 200,'application/json',json.dumps(data,allow_nan=False)
        return 200,'text/html',markup(data,live_controls=True)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get_all('Host',[])!=[f'127.0.0.1:{self.server.server_port}']:
                self.send_error(403); return
            u=urlsplit(self.path)
            if u.netloc or u.scheme or u.path!='/' or len(u.query)>512:
                self.send_error(404); return
            status=200
            try:
                status,mime,content=process(u.query)
            except (ValueError,TypeError,OverflowError) as exc:
                hint=str(exc) if isinstance(exc,ValueError) else 'Use the archive date range and known codes.'
                status=400;mime='text/html';content=markup({'error':hint or 'Invalid filter or dates.'})
            b=content.encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type',mime+'; charset=utf-8')
            self.send_header('Content-Length',str(len(b)))
            self.send_header('Content-Security-Policy',"default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.end_headers()
            self.wfile.write(b)
        def log_message(self,*_):
            pass
    class Server(HTTPServer):
        def get_request(self):
            conn,addr=super().get_request()
            conn.settimeout(4)
            return conn,addr
    with Server(('127.0.0.1',port),Handler) as http:
        print(f'F03 listening on http://127.0.0.1:{http.server_port}',flush=True)
        try: http.serve_forever()
        except KeyboardInterrupt: return


def main(argv):
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest='command',required=True)
    ac=modes.add_parser('acquire-bts',help='One approved bounded BTS archive prefix acquisition')
    ac.add_argument('--state-dir',type=Path,required=True)
    for command in ('historical','serve-historical'):
        s=modes.add_parser(command)
        g=s.add_mutually_exclusive_group(required=True)
        g.add_argument('--csv',type=Path);g.add_argument('--demo',action='store_true');g.add_argument('--official-cache',type=Path)
        g.add_argument('--verified-september-dir',type=Path,help='Offline reviewed official September 2026 subset')
        s.add_argument('--vintage',help='Date you acquired the file, not original release date')
        s.add_argument('--expected-sha256')
        s.add_argument('--origin');s.add_argument('--dest');s.add_argument('--carrier')
        s.add_argument('--start');s.add_argument('--end')
        s.add_argument('--train-days',type=int);s.add_argument('--cal-days',type=int)
        s.add_argument('--test-days',type=int);s.add_argument('--folds',type=int)
        if command=='historical':s.add_argument('--format',choices=('json','html'),default='json')
        else:s.add_argument('--port',type=int,default=8770)
    a=p.parse_args(argv)
    try:
        if a.command=='acquire-bts':
            print(json.dumps(bts_recent.acquire(a.state_dir,SCHEMA,parse),indent=2))
            return
        official=month_review=None
        if a.verified_september_dir:
            import bts_verified_month
            raw,month_review=bts_verified_month.load(a.verified_september_dir)
            vintage=month_review['local_acquisition_date']
        elif a.official_cache:
            raw,official=bts_recent.load(a.official_cache,SCHEMA)
            vintage=official['fetched_utc'][:10]
        elif a.demo:
            raw=demo_bytes();vintage='2024-06-01'
        else:
            if not a.vintage:
                raise ValueError('Explicit --vintage is needed for imported data')
            vintage=a.vintage
            if not a.csv.is_file() or a.csv.is_symlink():
                raise ValueError('Use an authorized regular local file, not a symlink')
            with a.csv.open('rb') as f: raw=f.read(MAX_BYTES+1)
        filters={k:getattr(a,k) for k in ('origin','dest','carrier','start','end','train_days','cal_days','test_days','folds')}
        defaults=(7,4,4,4) if month_review is not None else (7,3,3,4) if official is not None else (14,5,5,3)
        for k,v in zip(('train_days','cal_days','test_days','folds'),defaults):
            if filters[k] is None:filters[k]=v
        filters['expected']=a.expected_sha256
        if a.command=='serve-historical':
            online_view(raw,a.demo,vintage,a.port,filters,official,month_review);return
        kind='official-month-projected' if month_review is not None else 'official-range' if official is not None else 'fictional' if a.demo else 'operator-bts'
        result=assessment(raw,kind,vintage,official_receipt=month_review or official,**filters)
        from published_context import attach_context
        result=attach_context(result,reviewed_monthly_context())
        print(markup(result) if a.format=='html' else json.dumps(result,indent=2,allow_nan=False))
    except (ValueError,TypeError,OSError,csv.Error) as e:
        p.error(str(e))
