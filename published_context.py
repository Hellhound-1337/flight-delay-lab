"""Append explicitly non-reconcilable official aggregate context to a frame result."""
from decimal import Decimal
import json

EXPECTED = '3920fdae5330a560cc9ec788e9da706a6e51c498ff527ab49583591e971e5770'


def context(raw, frame=None):
    from hashlib import sha256
    if sha256(raw).hexdigest()!=EXPECTED: raise ValueError('Unreviewed or changed ATCR transcription.')
    report=json.loads(raw)
    airports=report['airports']
    if len(airports)!=4 or len({r['airport'] for r in airports})!=4: raise ValueError('Invalid airport inventory.')
    count=sum(r['reported_arrivals'] for r in airports)
    sys=report['system']
    pct=Decimal(100)*sys['cancelled']/sys['scheduled']
    return {**report,'evidence_class':'official published aggregate, transcribed for private review',
            'context_sha256':EXPECTED,'airport_arrivals_sum_for_four_airports_only':count,
            'system_cancellation_pct_computed':str(pct.quantize(Decimal('0.001'))),
            'frame_binding':('No dated daily/carrier/route counts were supplied by Table 2A; source cannot reconcile the frame.'
                             if frame is None else 'Context shown separately only; neither scope nor counts supplied to the daily/carrier/route verifier.'),
            'can_be_used_as_frame':False,'can_support_flight_holdout':False,'representativeness_verified':False,
            'limits':'Do not reverse-engineer counts from rounded on-time rates, treat arrivals as scheduled operations, combine airports into routes, or infer coverage of an older/partial input.'}


def load_context():
    from pathlib import Path
    p = Path(__file__).with_name('reference') / 'atcr-2026-09.json'
    if not p.is_file() or p.is_symlink():
        raise ValueError('Approved ATCR transcription unavailable.')
    with p.open('rb') as f:
        raw = f.read(8193)
    if len(raw) > 8192:
        raise ValueError('Approved ATCR transcription exceeds its bound.')
    return context(raw)


def attach_context(result, reviewed):
    # Never pass the reference rows through scope selection, fitting or evaluation.
    if reviewed is None:
        return {**result, 'published_aggregate_context_status': 'unavailable'}
    return {**result, 'published_aggregate_context': reviewed}
