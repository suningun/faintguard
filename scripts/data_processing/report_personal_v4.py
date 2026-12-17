"""Comparison artifacts for the locked V4 experiment; no fitting or tuning."""

from collections import Counter, defaultdict
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from create_ppg_samples import ROOT, write_csv
from prepare_personalized import read_csv
from prepare_personal_v4 import OUT, V3
from train_personal_v4 import load_split


def generate():
    r = json.loads((OUT/'report.json').read_text())
    final = set(r['protocol']['final_sources'])
    original = {(p['sample_file'], int(p['lead_seconds'])): p for p in read_csv(V3/'tilt_exact.csv')}
    current = [p for p in read_csv(OUT/'tilt_hr_exact.csv') if p['source_file'] in final and int(p['lead_seconds']) == 5]
    cases = []
    for p in current:
        old = original[p['sample_file'], 5]
        oldflag, newflag = old['flagged'] == 'True', p['flagged'] == 'True'
        cases.append(dict(sample_file=p['sample_file'], source_file=p['source_file'],
            candidate_seconds=p['candidate_seconds'], candidate_signals=p['candidate_signals'],
            v3_flag=oldflag, v4_flag=newflag,
            change='gained' if newflag and not oldflag else 'lost' if oldflag and not newflag else 'unchanged',
            v3_score=old['score'], v4_score=p['score'], v4_threshold=p['threshold'],
            recent_anchor_bpm=p['recent_anchor_bpm'], recent_scale_bpm=p['recent_scale_bpm'],
            route=p['route']))
    write_csv(OUT/'reserved_hr_cases.csv', list(cases[0]), cases)
    manifest = read_csv(ROOT.parent/'faint_alert/data/tilt_data_classes/manifest.csv')
    scope = {}
    for name, sources in [('development', set(r['protocol']['development_sources'])), ('reserved', final)]:
        positives = [p for p in manifest if p['class'] == '1' and p['source_recording'] in sources]
        scope[name] = dict(included_hr=sum('heart rate' in p['candidate_signals'] for p in positives),
                           excluded_pressure_only=sum('heart rate' not in p['candidate_signals'] for p in positives))
    support = {}
    for split in ['train', 'val', 'test']:
        _, rows = load_split(split)
        available = [p for p in rows if p['history_ready'] and p['context'] == 'low']
        support[split] = dict(windows=len(available), participants=len({p['participant_key'] for p in available}),
                              by_participant=dict(Counter(p['participant_key'] for p in available)))
    oldstream = read_csv(V3/'tilt_stream.csv')
    earlier = {}
    for model, stream in [('V3', oldstream), ('V4', read_csv(OUT/'tilt_stream.csv'))]:
        earlier[model] = sum(any(p['source_file'] == event['source_file'] and
            float(event['candidate_seconds'])-30 <= float(p['end_seconds']) < float(event['candidate_seconds']) and
            p['flagged'] == 'True' for p in stream) for event in current)
    comparison = dict(positive_scope=scope, advanced_low_support=support,
        gained=[p['sample_file'] for p in cases if p['change'] == 'gained'],
        lost=[p['sample_file'] for p in cases if p['change'] == 'lost'], events_any_flag_last30=earlier)
    (OUT/'comparison.json').write_text(json.dumps(comparison, indent=2))

    old, new = r['baseline_reserved'], r['reserved']
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for i, (name, results) in enumerate([('V3', old), ('V4', new)]):
        vals = [results['exact'][str(lead)]['flagged']/12*100 for lead in [10, 5]]
        bars = axes[0].bar(np.arange(2)+(i-.5)*.35, vals, width=.35, label=name)
        axes[0].bar_label(bars, [f"{results['exact'][str(lead)]['flagged']}/12" for lead in [10, 5]], padding=3)
        count = results['class0']['flagged']
        bars = axes[1].bar(i, count/1256*100)
        axes[1].bar_label(bars, [f'{count}/1256'], padding=3)
    axes[0].set(xticks=[0, 1], xticklabels=['10s before', '5s before'], ylim=(0, 80),
                ylabel='HR-related class1 flags (%)', title='Reserved HR markers only')
    axes[0].legend()
    axes[1].set(xticks=[0, 1], xticklabels=['V3', 'V4'], ylim=(0, 4),
                ylabel='Class0 flags / scorable (%)', title='Same 1,257 controls; one unknown')
    coverage = [r['normal_test']['scorable']/r['normal_test']['attempted']*100,
                new['class0']['scorable']/new['class0']['total']*100]
    bars = axes[2].bar([0, 1], coverage, color=['#457ca5', '#7e9b55'])
    axes[2].bar_label(bars, [f'{v:.2f}%' for v in coverage], padding=3)
    axes[2].set(xticks=[0, 1], xticklabels=['Normal PPG', 'Tilt ECG class0'], ylim=(0, 112),
                ylabel='Scorable / attempted (%)', title='Coverage unchanged from V3')
    for ax in axes: ax.grid(axis='y', alpha=.15)
    fig.tight_layout(); fig.savefig(OUT/'comparison.png', dpi=160); plt.close(fig)

    bins = defaultdict(list)
    for p in read_csv(ROOT/'data/processed/iforest_v2_experiment/tilt_bins.csv'): bins[p['source_file']].append(p)
    fig, axes = plt.subplots(4, 3, figsize=(14, 12))
    for ax, case in zip(axes.flat, cases):
        cutoff = float(case['candidate_seconds'])-5
        history = [p for p in bins[case['source_file']] if cutoff-300 <= float(p['end_seconds']) <= cutoff and p['valid'] == 'True']
        ax.plot([float(p['end_seconds'])-cutoff for p in history], [float(p['rate_bpm']) for p in history], '.-', ms=2, lw=.8)
        ax.axhline(float(case['recent_anchor_bpm']), ls=':', color='green', label='Recent reference')
        ax.axvspan(-30, 0, alpha=.1, color='grey')
        ax.set_title(f"{case['sample_file']} | {case['change']}\nV3 {int(case['v3_flag'])} → V4 {int(case['v4_flag'])}", fontsize=9)
        ax.set(xlabel='Seconds before input cutoff (marker - 5s)', ylabel='ECG-derived BPM')
        ax.grid(alpha=.15)
    fig.tight_layout(); fig.savefig(OUT/'reserved_hr_histories.png', dpi=140); plt.close(fig)

    table = []
    for name, baseline, updated in [('Development', r['baseline_development'], r['development']), ('Reserved', old, new)]:
        for lead in [10, 5]:
            b, n = baseline['exact'][str(lead)], updated['exact'][str(lead)]
            table.append(f"| {name}, -{lead}s | {b['flagged']}/{b['total']} | {n['flagged']}/{n['total']} | {n['scorable']}/{n['total']} |")
    selected = r['selection']['selected']
    lines = [
        '# Personal-reference Isolation Forest V4', '',
        f"Selected `{selected['family']}`, 8 features, 128 trees, max_samples={selected['max_samples']}. "
        'The forest fits normal PPG only. Six preset candidates were compared using normal validation and HR-related development markers; '
        'selection.json was saved before reserved scoring. Thresholds use normal validation 99th percentiles. No thresholds were adjusted using reserved outcomes.', '',
        '## Same-cohort comparison', '',
        '| HR-related class1 | V3 flags | V4 flags | Scorable (both) |',
        '| --- | --- | --- | --- |', *table, '',
        f"Reserved class0: **{old['class0']['flagged']}/1257 → {new['class0']['flagged']}/1257** flags "
        f"({old['class0']['flagged']/1256:.2%} → {new['class0']['flagged']/1256:.2%} of 1,256 scorable controls). "
        'One remains unknown in both models. Development class0: 61/1985 → 34/1985.', '',
        f"Normal test: **12/1683 (0.71%)** flags for both; **1683/31662 (5.32%)** scorable for both. "
        'V4 normal validation flags 4/658 (0.61%). Normal test contains presumed-normal activities only.', '',
        f"Any grid flag in the final 30s before a reserved HR marker: {earlier['V3']}/12 → {earlier['V4']}/12. "
        f"Requiring three consecutive V4 flags gives {new['events_with_3flags_last30']}/12 events. "
        'These are separate retrospective warning summaries; the exact-cutoff comparison above uses single-window flags.', '',
        '![Comparison](comparison.png)', '',
        '## Features and personal history', '',
        'Keep a 30s input comprising six 5s pulse-rate medians; check every 5s. The eight features are '
        'current deviation from recent personal center, normalized 30s net change, normalized sustained drop, fractional 30s drop, '
        'signed 60s/120s changes normalized by personal spread, and fractional 60s/120s drops.', '',
        'Reference: median of valid same-movement-context bins in [T−300,T−30], minimum 12 bins. '
        'Spread: max(2 BPM, 1.4826 × MAD). Previous rate references use medians over (T−70,T−60] and (T−130,T−120], '
        'requiring two valid same-context bins each. Current comparison is the last 10s median. '
        'Current-window and future observations never enter the reference. Exact marker probes use a prior 5s history grid; '
        'lag alignment may differ by less than 5s. History confidence stays metadata, not a forest input.', '',
        'Only low movement has enough train/validation history for its advanced forest: '
        '281 windows/12 training people, 104/3 validation people, and 70/4 test people. '
        'Other contexts or missing lag history use frozen V3. Invalid current signals remain unknown. '
        '**Only 70/1683 normal-test scorable windows use the new forest**, versus 1254/1256 reserved class0 windows and all 12 reserved -5s HR positives. '
        'This uneven support limits how broadly the observed improvement can be interpreted.', '',
        'A personal reference is historical data, not a medically confirmed healthy baseline. '
        'The median resists isolated extremes, but a sustained change can enter the rolling history after 30s; '
        'the new reference is not an anomaly-frozen long-term baseline. V3 fallback retains its existing delayed updater.', '',
        '## Evaluation scope and case review', '',
        'Class1 inclusion requires `candidate_signals` to contain `heart rate`, including mixed HR+pressure labels. '
        '**19 reserved pressure-only positives and 51 development pressure-only positives are excluded.** '
        'All original class0 controls are retained, including sources with pressure-only markers. '
        'This prevents reducing control flags by removing difficult source recordings.', '',
        'Newly detected at -5s: '+', '.join(comparison['gained'])+'. Lost: '+(', '.join(comparison['lost']) or 'none')+'.', '',
        'See reserved_hr_cases.csv for all 12 outcomes and reserved_hr_histories.png for past-only timelines. '
        'Five HR-related reserved markers still have no exact -5s flag. No new tuning followed their inspection.', '',
        '![Past-only histories](reserved_hr_histories.png)', '',
        '## Reproduce', '',
        'Use model/train_v4.ipynb, then model/test_v4.ipynb with FaintGuard (.venv). '
        'The training notebook refits the locked normal-only configuration; the test notebook scores fixed models without fitting. '
        'Prepared arrays are splits/{train,val,test}/features.npz: base is frozen V3 11D, personal_full 15D, '
        'personal_dynamics 13D, personal_compact 8D. The latter rows require metadata advanced_index; base rows use vector_index. '
        'Do not assume these matrices have equal row counts. Metadata preserves every attempted window, missing-history reasons and references. '
        'The selected bundle, including V3 fallback, is also in model/artifacts/v4/isolation_forest.joblib.', '',
        'The reserved tilt partition was previously inspected: results are retrospective, not fresh clinical validation. '
        'HR-related labels are waveform-derived candidate markers, not verified faint onsets; class0 is marker-negative, not confirmed healthy. '
        'Training uses wrist PPG, tilt testing uses ECG and assumes low motion. '
        'No model is promoted to the watch or frontend. V3 and original splits remain unchanged.', ''
    ]
    (OUT/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    return comparison


if __name__ == '__main__': print(json.dumps(generate(), indent=2))
