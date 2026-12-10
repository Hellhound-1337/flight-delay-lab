"""Conservative partial identification for imported late-arrival outcomes."""
from html import escape


def envelope(counts):
    known=counts['labelled']
    late=counts['late15']
    known_disrupted=sum(counts[k] for k in ('cancelled','diverted','cancelled_and_diverted'))
    unusable=counts['missing_arrival_label']+counts['invalid_schedule']
    unknown_eligibility=counts['missing_disruption_flag']
    unknown=unusable+unknown_eligibility
    possible=known+unknown
    if known_disrupted+possible!=counts['imported_rows'] or not 0<=late<=known:
        raise ValueError('Outcome-state rows do not reconcile with the selected imported denominator.')
    return dict(imported_rows=counts['imported_rows'],known_model_eligible=known,known_late=late,
                known_disrupted_excluded=known_disrupted,known_nondisrupted_no_usable_label=unusable,
                disruption_eligibility_unresolved=unknown_eligibility,possible_nondisrupted=possible,
                observed_fraction=[late,known] if known else None,
                possible_late_fraction_bounds=[[late,possible],[late+unknown,possible]] if possible else None,
                caution='Deterministic worst-case bounds within imported rows only; neither a confidence interval nor a share of all scheduled flights.')


def description(result):
    def frac(pair):
        if pair is None:return 'withheld; no eligible labeled denominator'
        n,d=pair
        return f'{n:,}/{d:,} ({100*n/d:.2f}%)'
    body=(f'<p>Late among model-eligible labeled arrivals: <strong>{frac(result["observed_fraction"])}</strong>. '
          f'Known cancellations and/or diversions excluded: {result["known_disrupted_excluded"]:,}; '
          f'known non-disrupted but no usable label or schedule: {result["known_nondisrupted_no_usable_label"]:,}; '
          f'unresolved disruption eligibility: {result["disruption_eligibility_unresolved"]:,}.</p>')
    bounds=result['possible_late_fraction_bounds']
    if bounds is None:
        body+='<p>Bounds withheld: this subset contains no potentially eligible imported arrival.</p>'
    else:
        body+=f'<p>Possible late fraction within the potentially eligible imported rows: <strong>{frac(bounds[0])} to {frac(bounds[1])}</strong>. '
        if result['observed_fraction'] is None:
            body+='No observed point estimate is released. '
        body+='This range assigns worst-case labels for sensitivity only; no unknown outcome is imputed or used to fit or score the model.</p>'
    return body+f'<p>{escape(result["caution"])}</p>'
