"""Explain five frozen-model misses; hypothetical thresholds never change the model."""

from collections import defaultdict
import hashlib
import json

import joblib
import numpy as np

from personal_features_v4 import arrays_from_rows, history_features
from prepare_personalized import read_csv
from train_personal_v4 import OUT, TILT


def diagnose():
    path = OUT/'models/isolation_forest.joblib'
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    model = joblib.load(path)
    report = json.loads((OUT/'report.json').read_text())
    sources = set(report['protocol']['final_sources'])
    histories = defaultdict(list)
    for r in read_csv(TILT/'tilt_bins.csv'): histories[r['source_file']].append(r)
    histories = {source: arrays_from_rows(rows) for source, rows in histories.items()}
    probes = {(r['sample_file'], int(r['lead_seconds'])): r for r in read_csv(TILT/'tilt_probes.csv')}
    stream = read_csv(OUT/'tilt_stream.csv')
    cases = []
    for row in read_csv(OUT/'reserved_hr_cases.csv'):
        if row['v4_flag'] == 'True': continue
        probe = probes[row['sample_file'], 5]
        rates = np.array(json.loads(probe['rates']))[-6:]
        vectors, reference = history_features(*histories[row['source_file']], float(probe['end_seconds']), rates, 'low')
        vector = vectors[model['family']]
        score = float(-model['models']['low'].score_samples(vector[None])[0])
        np.testing.assert_allclose(score, float(row['v4_score']), atol=1e-12)
        marker = float(row['candidate_seconds'])
        warnings = [marker-float(p['end_seconds']) for p in stream if p['source_file'] == row['source_file']
                    and marker-30 <= float(p['end_seconds']) < marker and p['flagged'] == 'True']
        cases.append(dict(sample_file=row['sample_file'], score=score,
            threshold=float(row['v4_threshold']), rate_bins_bpm=rates.tolist(),
            first10_bpm=float(np.median(rates[:2])), last10_bpm=float(np.median(rates[-2:])),
            anchor_bpm=reference['anchor_bpm'], scale_bpm=reference['scale_bpm'],
            features=dict(zip(model['features'], map(float, vector))),
            other_flag_leads_seconds=warnings))
    positive = [p for p in read_csv(OUT/'tilt_hr_exact.csv') if p['source_file'] in sources and p['lead_seconds'] == '5']
    negative = [p for p in read_csv(OUT/'tilt_class0.csv') if p['source_file'] in sources and p['scorable'] == 'True']
    tradeoff = []
    for threshold in [model['thresholds']['low'], .60, .59, .55, .53]:
        def flagged(p):
            return float(p['score']) > (threshold if p['route'] == 'personal_history' else float(p['threshold']))
        tradeoff.append(dict(hypothetical_threshold=threshold, class1_flags=sum(map(flagged, positive)),
                             class1_total=len(positive), class0_flags=sum(map(flagged, negative)), class0_scorable=len(negative)))
    result = dict(model_unchanged=True, model_sha256=before, missed_cases=cases,
                  threshold_diagnostics_only=tradeoff, no_training_or_threshold_changes=True)
    assert before == hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT/'missed_hr_diagnosis.json').write_text(json.dumps(result, indent=2))
    explanations = {
        'class1/4-class1.csv': 'Gradual fall; recent 30s net change only -1.2 BPM. Personal deviation is -2.4, but the combined forest score stays below cutoff. A later grid window flags at marker -0.875s.',
        'class1/24-class1.csv': 'Earlier variation produces a broad 7.8 BPM scale and a reference already near 68 BPM. Last bin rebounds to 71.4 BPM; last10 is 65.1, and the net30s feature becomes positive. Longer fractional declines alone do not push the combined score above cutoff.',
        'class1/58-class1.csv': 'Current rates are stable/slightly rising, last10 68.8 versus anchor 70.8; 120s decline exists but is normalized by a broad 5.6 BPM spread.',
        'class1/62-class1.csv': 'Almost no personal deviation or 120s change before cutoff. The feature vector resembles normal rates; its score is the lowest of the five.',
        'class1/93-class1.csv': 'Last10 97.9 is close to anchor 101.1 relative to spread 6.5. The 60s comparison is an increase, the 120s comparison a decline; the recent trajectory does not form a sustained large anomaly.'}
    lines = ['# Five V4 reserved HR misses at marker -5s', '',
        'All five are quality-scorable and use the personal-history forest. None is a missing-data or fallback miss. '
        'This diagnostic reads the frozen model and changes no parameters.', '',
        '| Case | Last10 BPM | Recent anchor ± scale | Score (cutoff 0.6966) |',
        '| --- | --- | --- | --- |']
    for p in cases:
        lines.append(f"| {p['sample_file']} | {p['last10_bpm']:.1f} | {p['anchor_bpm']:.1f} ± {p['scale_bpm']:.1f} | {p['score']:.3f} |")
    lines += ['', *[f"- **{key}:** {value}" for key, value in explanations.items()], '',
        'Feature values describe the score inputs; they are not a causal attribution of individual tree decisions. '
        'The 5s and last10 medians can hide brief changes and rebounds. Historical variability can weaken normalized declines. '
        'A rolling reference can incorporate an ongoing change; these observations alone do not prove improper baseline updating.', '',
        '## Label timing matters', '',
        'Tilt class1 marks a future rule-derived episode. Its HR threshold uses the opening 300s baseline; V4 uses recent history. '
        'The labeling script merges episodes separated by up to 30s and unions their signal names. '
        'A mixed pressure+HR episode may start with pressure before its HR component. Therefore HR inclusion does not establish '
        'an HR precursor at marker -5s or verified syncope. A causal anomaly detector cannot guarantee predicting a change '
        'whose input still resembles the normal training distribution.', '',
        '## Lowering the threshold: diagnostic only', '',
        '| Threshold | HR class1 flags /12 | Class0 flags /1257 attempted (1256 scorable) |',
        '| --- | --- | --- |']
    lines += [f"| {p['hypothetical_threshold']:.4f} | {p['class1_flags']} | {p['class0_flags']} |" for p in tradeoff]
    lines += ['', 'These reserved-data calculations illustrate tradeoffs, not new threshold selection. '
        'The saved 0.6966 threshold and model remain unchanged. Candidate next experiments should be selected on development '
        'data: longer robust trajectory summaries, short-lived evidence retention, and labels aligned to the HR component. '
        'Alarm persistence alone would reduce sensitivity; the current three-consecutive-flags summary detects only 4/12 reserved HR events.', '']
    (OUT/'MISSED_HR.md').write_text('\n'.join(lines), encoding='utf-8')
    return result


if __name__ == '__main__': print(json.dumps(diagnose(), indent=2))
