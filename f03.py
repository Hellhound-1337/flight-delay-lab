"""F03: synthetic, pre-departure-only flight-delay classification."""
import argparse
from dataclasses import dataclass
from datetime import date,timedelta
from html import escape
import json,math,random
from pathlib import Path

ROUTES=('Valley–Cove','Cove–Mesa','Mesa–Valley','Cove–Harbor')
FIRST=date(2041,1,1)
BINS=(0,.2,.4,.6,.8,1.01)

@dataclass(frozen=True)
class Before:
    route:int
    scheduled_hour:int
    forecast_precipitation:int
    scheduled_peak_bank:int

@dataclass(frozen=True)
class Record:
    day:int
    before:Before
    outcome:str
    minutes:int|None

def sigmoid(z):
    return 1/(1+math.exp(-max(-40,min(40,z))))

def fixture(seed=72514):
    rng=random.Random(seed)
    for day in range(84):
        drift=.34 if day>=63 else 0
        rain_day=rng.random()<.35
        for i in range(32):
            route=rng.randrange(4); hour=rng.randrange(6,23)
            rain=int(rng.random()<(.70 if rain_day else .16))
            peak=int(hour in (7,8,17,18,19)); before=Before(route,hour,rain,peak)
            marker=rng.random()
            p=sigmoid(-2.40+[0,.65,.25,-.45][route]+.95*rain+.85*peak+.045*(hour-12)+drift)
            if marker<.02+.035*rain: outcome,minu='cancelled',None
            elif marker<.038+.035*rain: outcome,minu='diverted',None
            else:
                outcome='arrived'
                minu=rng.randrange(15,101) if rng.random()<p else rng.randrange(-14,15)
            yield Record(day,before,outcome,minu)

def feats(a):
    if type(a) is not Before:raise TypeError('score must receive pre-departure fields only')
    if a.route not in range(len(ROUTES)) or not 0<=a.scheduled_hour<=23 or a.forecast_precipitation not in (0,1) or a.scheduled_peak_bank not in (0,1):
        raise ValueError('invalid pre-departure fields')
    return (1.,(a.scheduled_hour-12)/8,a.forecast_precipitation,a.scheduled_peak_bank,
            *(int(a.route==k) for k in range(1,len(ROUTES))))

def label(record):
    if record.outcome in ('cancelled','diverted'):
        if record.minutes is not None:raise ValueError('unmeasured outcome may not have delay minutes')
        return None
    if record.outcome!='arrived' or type(record.minutes) is not int:raise ValueError('invalid matched outcome')
    return int(record.minutes>=15)

def rows(records,lo,hi):
    return [(r.before,y) for r in records if lo<=r.day<hi if (y:=label(r)) is not None]

def fit(train):
    if not train or len({y for _,y in train})!=2:raise ValueError('need two training classes')
    data=[(feats(a),y) for a,y in train];w=[0.]*len(data[0][0])
    for _ in range(240):
        grad=[0.]*len(w)
        for x,y in data:
            p=sigmoid(sum(v*c for v,c in zip(x,w)))-y
            for j,v in enumerate(x): grad[j]+=p*v
        w=[v-.4*(g/len(data)+(.008*v if j else 0)) for j,(v,g) in enumerate(zip(w,grad))]
    return w

def predict(w,a):return sigmoid(sum(v*c for v,c in zip(feats(a),w)))
def index(p):
    if not 0<=p<=1:raise ValueError('invalid probability')
    return next(i for i in range(len(BINS)-1) if BINS[i]<=p<BINS[i+1])

def build_calibrator(w,cal):
    obs=[[] for _ in range(len(BINS)-1)]
    for a,y in cal:obs[index(predict(w,a))].append(y)
    # Beta(1,1) smoothing; absent bins use calibration prevalence, not the final test.
    prior=(sum(y for _,y in cal)+1)/(len(cal)+2)
    return [((sum(group)+1)/(len(group)+2) if group else prior) for group in obs],[len(g) for g in obs]

def grouped_ap(p,y):
    """Average precision: step-wise sum of recall increments times precision, grouping exact score ties."""
    pos=sum(y)
    if pos==0:return None
    grouped={}
    for a,b in zip(p,y):
        n,h=grouped.get(a,(0,0));grouped[a]=n+1,h+b
    seen=hit=0; ap=0
    for a in sorted(grouped,reverse=True):
        n,h=grouped[a];seen+=n;hit+=h
        ap+=(h/pos)*(hit/seen)
    return ap

def reliability(p,y):
    g=[[] for _ in range(len(BINS)-1)]
    for a,b in zip(p,y):g[index(a)].append((a,b))
    return [dict(low=BINS[i],high=min(1,BINS[i+1]),count=len(v),
                 mean_prediction=(sum(a for a,_ in v)/len(v) if v else None),
                 observed_rate=(sum(b for _,b in v)/len(v) if v else None)) for i,v in enumerate(g)]

def metrics(p,y):
    n=len(y)
    return {'avg_precision_step':grouped_ap(p,y),'brier':sum((a-b)**2 for a,b in zip(p,y))/n,
            'mean_probability':sum(p)/n,'reliability':reliability(p,y)}

def build(records):
    if any(not 0<=r.day<84 for r in records):raise ValueError('record outside experiment windows')
    tr,ca,te=(rows(records,a,b) for a,b in ((0,42),(42,63),(63,84)))
    w=fit(tr); bins,bin_n=build_calibrator(w,ca); prior=sum(y for _,y in tr)/len(tr)
    p=[predict(w,a) for a,_ in te]; q=[bins[index(v)] for v in p]; y=[j for _,j in te]
    scopes={}
    for name,lo,hi in (('train',0,42),('calibration',42,63),('final_holdout',63,84)):
        rr=[r for r in records if lo<=r.day<hi]; lab=[v for x in rr if (v:=label(x)) is not None]
        scopes[name]=dict(date_start=(FIRST+timedelta(days=lo)).isoformat(),
                          date_end=(FIRST+timedelta(days=hi-1)).isoformat(),
                          all_scheduled=len(rr),eligible=len(lab),positives=sum(lab),
                          cancelled=sum(x.outcome=='cancelled' for x in rr),diverted=sum(x.outcome=='diverted' for x in rr))
    route=[]
    for k,name in enumerate(ROUTES):
        rr=[(p0,q0,d) for (a,d),p0,q0 in zip(te,p,q) if a.route==k]
        n=len(rr)
        route.append(dict(route=name,n=n,observed_rate=sum(d for _,_,d in rr)/n,
                          mean_raw=sum(a for a,_,_ in rr)/n,mean_calibrated=sum(b for _,b,_ in rr)/n))
    return dict(scope='Seeded fictional flights only. Not actual flight predictions, travel advice, or validated operational probabilities.',
                target='Arrival 15 or more minutes late, conditional on arriving without cancellation or diversion.',
                split=scopes,feature_allowlist=['route','scheduled local hour','forecast precipitation flag issued before departure','scheduled peak flag'],
                holdout_prevalence=sum(y)/len(y),calibration_bin_counts=bin_n,calibration_values=bins,
                model_weights=w,baseline=metrics([prior]*len(y),y),raw=metrics(p,y),calibrated=metrics(q,y),routes=route)

def render(r):
    def n(x):return "N/A" if x is None else f"{x:.4f}"
    def table(cap,cols,rows):
        return '<table><caption>'+escape(cap)+'</caption><thead><tr>'+''.join('<th scope="col">'+escape(c)+'</th>' for c in cols)+'</tr></thead><tbody>'+''.join(
            '<tr><th scope="row">'+escape(str(row[0]))+'</th>'+''.join('<td>'+escape(str(x))+'</td>' for x in row[1:])+'</tr>' for row in rows)+'</tbody></table>'
    split=table('Chronological split and outcomes',('Split','Dates','Scheduled','Eligible','Delayed','Cancelled','Diverted'),[
        (k,v['date_start']+' to '+v['date_end'],v['all_scheduled'],v['eligible'],v['positives'],v['cancelled'],v['diverted']) for k,v in r['split'].items()])
    results=table('Final holdout model comparison',('Method','Average precision','Brier','Mean predicted'),[
        (k,n(r[k]['avg_precision_step']),n(r[k]['brier']),n(r[k]['mean_probability'])) for k in ('baseline','raw','calibrated')])
    routes=table('Fictional holdout routes',('Route','Eligible','Observed','Mean raw','Mean calibrated'),[
        (v['route'],v['n'],n(v['observed_rate']),n(v['mean_raw']),n(v['mean_calibrated'])) for v in r['routes']])
    rel=table('Final holdout reliability of calibrated probabilities',('Probability band','Count','Mean prediction','Observed rate'),[
        (f"{v['low']:.1f} to {v['high']:.1f}",v['count'],n(v['mean_prediction']),n(v['observed_rate'])) for v in r['calibrated']['reliability']])
    return """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F03 Synthetic Flight Delay</title><style>body{font:16px/1.6 system-ui;max-width:72rem;margin:auto;padding:1rem;color:#172033}
table{border-collapse:collapse}caption{font-weight:700;text-align:left}th,td{border-bottom:1px solid #64748b;text-align:left;padding:.5rem}
section{overflow:auto}section:focus-visible{outline:3px solid #1d4ed8}</style><main><h1>F03 · Synthetic flight-delay evaluation</h1>"""+'<p>'+escape(r['scope'])+'</p><p>'+escape(r['target'])+'</p>'+''.join(
          '<section aria-label="'+label+'" tabindex="0">'+val+'</section>' for label,val in [('Outcomes',split),('Comparison',results),('Routes',routes),('Calibration',rel)])+'</main></html>\n'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    r=build(list(fixture()));a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'report.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (a.output/'report.html').write_text(render(r),encoding='utf-8')

if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1] in {'historical','serve-historical','acquire-bts'}:
        from bts_workbench import main as historical_main
        historical_main(sys.argv[1:])
    else:
        main()
