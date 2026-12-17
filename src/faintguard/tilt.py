"""Causal replay of bundled ECG-derived pulse bins and fixed HR-related probes."""

from collections import defaultdict
import copy
import json

import numpy as np

from .data import DATA, read_csv
from .features import arrays_from_rows, current_window, compact_features, history_features
from .reference import DelayedProfile, stream_features


def prepare_tilt(priors, bin_rows=None, probe_rows=None):
    grouped, probes = defaultdict(list), defaultdict(list)
    for row in read_csv(DATA / 'tilt/bins.csv.gz') if bin_rows is None else [dict(r) for r in bin_rows]:
        row.update(end_seconds=float(row['end_seconds']), rate_bpm=float(row['rate_bpm']), valid=row['valid'] == 'True')
        grouped[row['source_file']].append(row)
    for row in read_csv(DATA / 'tilt/hr_probes.csv.gz') if probe_rows is None else [dict(r) for r in probe_rows]:
        probes[row['source_file']].append(row)
    streams, exact = [], []
    for source, bins in grouped.items():
        snapshots = {}; profile = DelayedProfile(priors)
        endpoints = sorted({float(p['end_seconds']) for p in probes[source]}); position = 0
        for row in bins:
            end = row['end_seconds']
            while position < len(endpoints) and endpoints[position] < end-1e-7:
                cutoff = endpoints[position]
                snapshots[cutoff] = copy.deepcopy(profile).reference('low', cutoff)
                position += 1
            ref = profile.reference('low', end)
            if position < len(endpoints) and abs(endpoints[position]-end) < 1e-7:
                snapshots[endpoints[position]] = ref; position += 1
            if row['valid']:
                profile.observe('low', row['rate_bpm'], end)
        while position < len(endpoints):
            cutoff = endpoints[position]
            snapshots[cutoff] = copy.deepcopy(profile).reference('low', cutoff); position += 1
        for row, vector, context, ref in stream_features(bins, priors, 30):
            streams.append(dict(source_file=source, end_seconds=row['end_seconds'], context=context,
                scorable=vector is not None, vector=vector, baseline_bpm=ref[0], scale_bpm=ref[1]))
        for row in probes[source]:
            rates = np.array(json.loads(row['rates']))[-6:]
            valid = all(json.loads(row['valid_bins'])[-6:])
            ref = snapshots[float(row['end_seconds'])]
            vector = compact_features(rates, ref[0], ref[1]) if valid else None
            exact.append(dict(source_file=source, sample_file=row['sample_file'], end_seconds=float(row['end_seconds']),
                lead_seconds=int(row['lead_seconds']), candidate_seconds=float(row['candidate_seconds']),
                candidate_signals=row['candidate_signals'], context='low', scorable=valid, vector=vector,
                baseline_bpm=ref[0], scale_bpm=ref[1], current_rates=rates))
    histories = {source: arrays_from_rows(rows) for source, rows in grouped.items()}
    result = []
    for is_exact, rows in [(False, streams), (True, exact)]:
        metadata, base, personal = [], [], []
        for original in rows:
            row = {k: v for k, v in original.items() if k not in {'vector', 'current_rates'}}
            row.update(vector_index=-1, advanced_index=-1, history_ready=False, history_bins=0,
                       history_reason='current_signal_unknown', recent_anchor_bpm=np.nan, recent_scale_bpm=np.nan)
            if row['scorable']:
                row['vector_index'] = len(base); base.append(original['vector'])
                arrays = histories[row['source_file']]
                rates = original['current_rates'] if is_exact else current_window(arrays, row['end_seconds'])
                if rates is None:
                    raise ValueError('Current tilt window disagreement')
                vector, ref = history_features(*arrays, row['end_seconds'], rates, 'low')
                row.update(history_bins=ref['history_bins'], history_reason=ref['reason'],
                           recent_anchor_bpm=ref['anchor_bpm'], recent_scale_bpm=ref['scale_bpm'])
                if vector is not None:
                    row.update(history_ready=True, advanced_index=len(personal)); personal.append(vector)
            metadata.append(row)
        result.append(dict(rows=metadata, base=np.array(base).reshape(-1, 11), personal=np.array(personal).reshape(-1, 8)))
    return result


def tilt_metrics(model, cached, sources):
    from .model import score
    stream, exact = [score(model, dict(data, rows=[r for r in data['rows'] if r['source_file'] in sources]))
                     for data in cached]
    lookup = {(r['source_file'], r['end_seconds']): r for r in stream}
    negatives = []
    for row in read_csv(DATA / 'tilt/controls.csv.gz'):
        if row['source_file'] not in sources:
            continue
        key = row['source_file'], float(row['end_seconds'])
        if key not in lookup:
            raise ValueError('A bundled control has lost its replay input')
        negatives.append(dict(lookup[key], sample_file=row['sample_file']))
    result = dict(exact={}, class0=dict(total=len(negatives), scorable=sum(r['scorable'] for r in negatives),
        flagged=sum(r['flagged'] for r in negatives), personal_history=sum(r['route'] == 'personal_history' for r in negatives)),
        positive_scope='HR-related candidate markers only; pressure-only positives excluded')
    for lead in [10, 5]:
        selected = [r for r in exact if r['lead_seconds'] == lead]
        result['exact'][str(lead)] = dict(total=len(selected), scorable=sum(r['scorable'] for r in selected),
            flagged=sum(r['flagged'] for r in selected), personal_history=sum(r['route'] == 'personal_history' for r in selected))
    by_source = defaultdict(list)
    for row in stream:
        by_source[row['source_file']].append(row)
    for rows in by_source.values():
        streak = 0
        for row in rows:
            streak = streak+1 if row['flagged'] else 0
            row['persistent_flag'] = streak >= 3
    result['events_with_any_flag_last30'] = 0
    result['events_with_3flags_last30'] = 0
    for event in exact:
        if event['lead_seconds'] != 5:
            continue
        recent = [r for r in by_source[event['source_file']]
                  if event['candidate_seconds']-30 <= r['end_seconds'] < event['candidate_seconds']]
        result['events_with_any_flag_last30'] += int(any(r['flagged'] for r in recent))
        result['events_with_3flags_last30'] += int(any(r['persistent_flag'] for r in recent))
    return result, (stream, exact, negatives)
