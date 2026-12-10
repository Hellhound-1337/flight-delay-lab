"""Date-block robustness of fixed retrospective predictions, not inference."""
from collections import defaultdict
from math import fsum
from statistics import mean

METHODS=('training_prior','raw','calibrated')


def audit(rows):
    grouped=defaultdict(list)
    for day,y,prior,raw,post in rows:
        grouped[day].append((y,(prior,raw,post)))
    if not grouped:
        return None
    days=[]
    for d,items in sorted(grouped.items()):
        errors={k:fsum((p[i]-y)**2 for y,p in items) for i,k in enumerate(METHODS)}
        days.append(dict(date=d,rows=len(items),late=sum(y for y,_ in items),errors=errors))
    n=sum(z['rows'] for z in days)
    totals={k:fsum(z['errors'][k] for z in days) for k in METHODS}
    micro={k:totals[k]/n for k in METHODS}
    typical={k:mean(z['errors'][k]/z['rows'] for z in days) for k in METHODS} if len(days)>1 else None
    diff=lambda b:b['training_prior']-b['calibrated']
    daily=[]
    for z in days:
        part={k:z['errors'][k]/z['rows'] for k in METHODS}
        remaining=n-z['rows']
        without=(totals['training_prior']-z['errors']['training_prior']-totals['calibrated']+
                 z['errors']['calibrated'])/remaining if remaining else None
        daily.append(dict(date=z['date'],rows=z['rows'],late=z['late'],day_brier=part,
                          calibrated_improvement=diff(part),improvement_excluding_date=without))
    removed=[z['improvement_excluding_date'] for z in daily if z['improvement_excluding_date'] is not None]
    flags=[]
    if len(days)<5:
        flags.append('Fewer than five observed holdout dates; no repeated-date generalization or uncertainty interval.')
    if any(z['late']==0 or z['late']==z['rows'] for z in days):
        flags.append('At least one date contains only one observed class; daily rank or rare-event performance is not established.')
    concentration=max(z['rows'] for z in days)/n
    if concentration>=.5:
        flags.append('One date contributes at least half of eligible rows and can dominate the flight-weighted comparison.')
    weighting_flip=(typical is not None and (diff(typical)>1e-12 and diff(micro)<-1e-12 or
                                            diff(typical)<-1e-12 and diff(micro)>1e-12))
    if weighting_flip:
        flags.append('Flight-weighted and equal-date weighting disagree on the direction of the calibrated comparison.')
    removal_flip=bool(removed and min(removed)<-1e-12 and max(removed)>1e-12)
    if removal_flip:
        flags.append('The direction of the calibrated comparison changes when an observed date is excluded.')
    return dict(observed_dates=len(days),rows=n,max_date_share=concentration,flight_weighted_brier=micro,
                equal_date_brier=typical,flight_weighted_improvement=diff(micro),
                equal_date_improvement=diff(typical) if typical is not None else None,
                excluded_date_improvement_range=[min(removed),max(removed)] if removed else None,
                weighting_direction_disagrees=weighting_flip,single_date_omission_can_flip=removal_flip,
                daily=daily,warnings=flags)
