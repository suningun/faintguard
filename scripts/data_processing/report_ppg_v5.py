"""Saved V4/V5 comparisons and rejected-window waveform review."""

from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from audit_ppg_v5 import OUT, V3, V4
from create_ppg_samples import ROOT, write_csv
from prepare_personalized import read_csv
from pulse_cleaning_v3 import clean_segments


def waveform_examples():
    rows=[]
    for p in OUT.glob('window_audit_*.csv'): rows+=read_csv(p)
    rows=[r for r in rows if r['split']=='val' and r['category']=='partial5' and r['reference_valid']=='True']
    examples=[min(rows,key=lambda r:abs(float(r['last10_error_bpm'])-.5)),max(rows,key=lambda r:float(r['net30_error_bpm']))]
    fig,axes=plt.subplots(2,2,figsize=(13,6))
    labels=['Typical added window','Difficult added window (selected for review)']
    for column,row in enumerate(examples):
        source=row['source_file'];end=float(row['end_seconds'])
        with np.load(ROOT/'data/processed/activity_ppg'/source) as d:t,raw,seg=d['time_seconds'],d['ppg'],d['segment_id']
        filtered=clean_segments(raw,seg,128)
        mask=(t>=end-30)&(t<end)
        axes[0,column].plot(t[mask]-end,filtered[mask],lw=.6)
        axes[0,column].set(title=labels[column],ylabel='Filtered PPG (native units)')
        bins=[r for r in read_csv(V3/'recordings_clean/wildppg'/(Path(source).stem+'.csv')) if end-30<float(r['end_seconds'])<=end]
        ecg={float(r['end_seconds']):r for r in read_csv(ROOT/'data/processed/sensor_comparison/recordings'/(Path(source).stem+'.csv'))}
        centers=np.array([float(r['end_seconds'])-end-2.5 for r in bins])
        quality=np.array([r['valid']=='True' for r in bins])
        pulse=np.array([float(r['rate_bpm']) for r in bins])
        axes[1,column].plot(centers,[float(ecg[float(r['end_seconds'])]['ecg_rate_bpm']) for r in bins],'o-',label='ECG reference')
        axes[1,column].plot(centers[quality],pulse[quality],'o',label='PPG used',color='green')
        axes[1,column].scatter(centers[~quality],pulse[~quality],marker='x',color='red',label='PPG rejected; not used')
        for r in bins:
            if r['valid']!='True':
                for ax in axes[:,column]:ax.axvspan(float(r['end_seconds'])-end-5,float(r['end_seconds'])-end,color='red',alpha=.1)
        axes[1,column].set(xlabel='Seconds before cutoff',ylabel='BPM',title=f"Last10 error {float(row['last10_error_bpm']):.2f} BPM; net30 error {float(row['net30_error_bpm']):.2f} BPM")
        axes[1,column].legend(fontsize=8)
        for ax in axes[:,column]:ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(OUT/'rejected_window_examples.png',dpi=140);plt.close(fig)


def generate():
    r=json.loads((OUT/'report.json').read_text());old=r['baseline_v4'];new=r
    audit=json.loads((OUT/'heldout_window_audit.json').read_text())
    r['heldout_window_audit']=audit
    quality_rows=[]
    for p in OUT.glob('heldout_window_audit_*.csv'):quality_rows+=read_csv(p)
    distributions={}
    for category in ['full6','partial5']:
        selected=[p for p in quality_rows if p['category']==category and p['reference_valid']=='True']
        errors=np.array([float(p['net30_error_bpm']) for p in selected])
        distributions[category]=dict(net30_within5=float(np.mean(errors<=5)),net30_p95_bpm=float(np.quantile(errors,.95)),net30_max_bpm=float(max(errors)))
    r['heldout_net30_distribution']=distributions
    baseline={(p['sample_file'],p['lead_seconds']):p for p in read_csv(V4/'tilt_hr_exact.csv')}
    sources=set(json.loads((V4/'protocol.json').read_text())['final_sources'])
    cases=[]
    for p in read_csv(OUT/'tilt_hr_exact.csv'):
        if p['source_file'] not in sources or p['lead_seconds']!='5':continue
        oldcase=baseline[p['sample_file'],p['lead_seconds']]
        cases.append(dict(sample_file=p['sample_file'],source_file=p['source_file'],
            v4_flag=oldcase['flagged'],v5_flag=p['flagged'],v4_score=oldcase['score'],v5_score=p['score'],
            observed_current_bins=p['observed_current_bins'],candidate_signals=p['candidate_signals']))
    write_csv(OUT/'reserved_hr_cases.csv',list(cases[0]),cases)
    r['reserved_case_changes']=dict(gained=[p['sample_file'] for p in cases if p['v4_flag']=='False' and p['v5_flag']=='True'],
                                    lost=[p['sample_file'] for p in cases if p['v4_flag']=='True' and p['v5_flag']=='False'])
    (OUT/'report.json').write_text(json.dumps(r,indent=2))
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    coverage=[old['normal_test']['scorable']/old['normal_test']['attempted']*100,new['normal_test']['coverage']*100]
    flags=[old['normal_test']['flag_fraction_scorable']*100,new['normal_test']['flag_fraction_scorable']*100]
    for ax,values,title,ylabel in [(axes[0],coverage,'Normal PPG coverage','Scorable / attempted (%)'),(axes[1],flags,'Normal PPG flags','Flags / scorable (%)')]:
        bars=ax.bar(['V4','V5'],values,color=['#477da8','#df8c38']);ax.bar_label(bars,[f'{v:.2f}%' for v in values],padding=3)
        ax.set(title=title,ylabel=ylabel,ylim=(0,max(values)*1.25));ax.grid(axis='y',alpha=.15)
    for i,(name,data) in enumerate([('V4',old['reserved']),('V5',new['reserved'])]):
        values=[data['exact'][str(lead)]['flagged']/12*100 for lead in [10,5]]
        bars=axes[2].bar(np.arange(2)+(i-.5)*.35,values,width=.35,label=name)
        axes[2].bar_label(bars,[f"{data['exact'][str(lead)]['flagged']}/12" for lead in [10,5]],padding=3)
    axes[2].set(xticks=[0,1],xticklabels=['-10s','-5s'],ylim=(0,90),ylabel='Flags / HR-related class1 (%)',title='Reserved tilt HR markers')
    axes[2].legend();axes[2].grid(axis='y',alpha=.15)
    fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=150);plt.close(fig)
    cleaner=r['cleaner_selection'];full=audit['summary']['test']['full6'];partial=audit['summary']['test']['partial5']
    lines=['# PPG coverage experiment V5', '',
        'V5 retains V3/V4 pulse extraction and per-bin quality thresholds. Four proposed rescue paths were investigated '
        'and rejected by the larger normal-validation audit. The adopted improvement is window-level quality handling: '
        'use five real quality-valid bins out of six, requiring both latest bins, instead of rejecting every window with one earlier missing bin. '
        'No rejected pulse is reclassified, interpolated or filled with a normal value.', '',
        '## Results versus frozen V4', '',
        '| Metric | V4 | V5 |','| --- | --- | --- |',
        f"| Normal-test scorable | {old['normal_test']['scorable']}/31662 ({old['normal_test']['coverage']:.2%}) | {new['normal_test']['scorable']}/31662 ({new['normal_test']['coverage']:.2%}) |",
        f"| Normal-test flags | {old['normal_test']['flagged']}/{old['normal_test']['scorable']} ({old['normal_test']['flag_fraction_scorable']:.2%}) | {new['normal_test']['flagged']}/{new['normal_test']['scorable']} ({new['normal_test']['flag_fraction_scorable']:.2%}) |",
        f"| Reserved HR class1, -10s | {old['reserved']['exact']['10']['flagged']}/12 | {new['reserved']['exact']['10']['flagged']}/12 |",
        f"| Reserved HR class1, -5s | {old['reserved']['exact']['5']['flagged']}/12 | {new['reserved']['exact']['5']['flagged']}/12 |",
        f"| Reserved class0 flags | {old['reserved']['class0']['flagged']}/1257 | {new['reserved']['class0']['flagged']}/1257 |", '',
        f"Tilt scorable at -10s: {old['reserved']['exact']['10']['scorable']}/12 → {new['reserved']['exact']['10']['scorable']}/12; "
        f"at -5s: {old['reserved']['exact']['5']['scorable']}/12 → {new['reserved']['exact']['5']['scorable']}/12. "
        f"Class0 scorable: {old['reserved']['class0']['scorable']}/1257 → {new['reserved']['class0']['scorable']}/1257.", '',
        f"On exactly the {r['normal_common']['scorable']} original V4 scorable normal-test windows, flags change "
        f"{r['normal_common']['v4_flags']} → {r['normal_common']['v5_flags']}. The {r['normal_added']['scorable']} newly scorable windows "
        f"have {r['normal_added']['v5_flags']} flags. These cohorts must be reported separately when interpreting a changed denominator.", '',
        f"Normal validation flags: {r['normal_validation']['flagged']}/{r['normal_validation']['scorable']} "
        f"({r['normal_validation']['flag_fraction_scorable']:.2%}). Development tilt -5s HR: "
        f"{old['development']['exact']['5']['flagged']}/12 → {r['development']['exact']['5']['flagged']}/12; "
        f"class0 {old['development']['class0']['flagged']}/1985 → {r['development']['class0']['flagged']}/1985. "
        f"Preset normal-validation <=1% / development class0 no-worse-than-V4 constraints met: **{r['constraints_met']}**. "
        'Failure of a constraint is reported, not followed by reserved-data tuning.', '',
        'Coverage and conditional normal-window flags improve, but HR-marker sensitivity decreases. '
        'The preset constraints cover normal validation and development class0 flags; they do not assert no loss of HR sensitivity. '
        'This candidate is not an overall replacement for V4. Reserved -5s losses: '+(', '.join(r['reserved_case_changes']['lost']) or 'none')+
        '; gains: '+(', '.join(r['reserved_case_changes']['gained']) or 'none')+'.', '',
        '![Comparison](comparison.png)', '',
        '## Why pulse rescue was not adopted', '',
        'The expanded audit samples 300 uniform bins and up to 100 rejected-bin challenges per normal train/validation WildPPG person. '
        'Only qualified uniform samples choose a cleaner. ECG is never a runtime input or a per-bin production gate. '
        'Its offline reference requires original ECG shape quality>=0.9 plus an independent NeuroKit rate within max(5 BPM,5%).', '',
        '| Cleaner | Validation retained /851 reference bins | Within 5 BPM | Recovered bins / accuracy |',
        '| --- | --- | --- | --- |']
    for name,results in cleaner['results'].items():
        v=results['val'];recovered='n/a' if v['recovered_within5'] is None else f"{v['recovered_within5']:.1%}"
        lines.append(f"| {name} | {v['retained']} | {v['within5']:.1%} | {v['recovered']} / {recovered} |")
    lines += ['',
        'No candidate met the preset >=90% validation accuracy target. V3 single-bin accuracy on this larger sample is '
        '81.8%, below the earlier 92.5% estimate from only 40 retained validation bins. This is an accuracy-estimate limitation '
        'of the earlier audit; it does not justify claiming all accepted bins are accurate. Consecutive valid-window cohorts '
        'are substantially cleaner, as audited separately below. The long-consensus path recovers only two qualified validation '
        'bins; the inverse-polarity path recovers more but many rates are wrong.', '',
        '## Observed-only partial-window validation', '',
        'The window policy was specified in window_protocol.json before new test scoring. A separate train/validation '
        'audit samples up to 50 full and 50 eligible partial windows per WildPPG person. Validation partial windows '
        'achieved 98.54% last10-rate accuracy within 5 BPM versus 99.33% for full windows; median net30 error was 2.05 BPM. '
        'It passed the preset <=5 percentage-point accuracy loss and <=5 BPM median net30-error limits with 137 qualified partial windows.', '',
        f"Held-out WildPPG audit, frozen policy: **{partial['last10_within5']:.2%}** of {partial['qualified']} qualified partial windows "
        f"have last10 error <=5 BPM; median last10 error **{partial['median_last10_error_bpm']:.2f} BPM**, "
        f"median net30 error **{partial['median_net30_error_bpm']:.2f} BPM**. Full-window comparison: "
        f"{full['last10_within5']:.2%} of {full['qualified']}, median last10 {full['median_last10_error_bpm']:.2f} BPM, "
        f"median net30 {full['median_net30_error_bpm']:.2f} BPM. These are different quality-selected subsets, not a paired causal accuracy gain. "
        'ECG references are estimates, not annotated ground truth; this audit covers WildPPG only, and overlapping windows are not independent.', '',
        f"Net30 change error is within 5 BPM in {distributions['partial5']['net30_within5']:.2%} of partial windows, "
        f"versus {distributions['full6']['net30_within5']:.2%} of full windows. Partial-window 95th-percentile net30 error is "
        f"{distributions['partial5']['net30_p95_bpm']:.2f} BPM; maximum {distributions['partial5']['net30_max_bpm']:.2f} BPM. "
        'A missing early bin can hide a sharp early change even when the latest pulse estimate is accurate. '
        'The difficult waveform example below illustrates this limitation; current-HR accuracy does not establish accurate trend features in every case.', '',
        '![Rejected-window examples](rejected_window_examples.png)', '',
        '## What changed in processing and training', '',
        'Keep 30s inputs and 5s checks. At least five of six bins must pass the unchanged pulse quality gate. Both latest '
        'bins must pass; two missing bins, a missing latest bin, an acquisition gap, or insufficient startup history remain unknown. '
        'First10s is the median of its observed bin(s); last10s always has both. Trend summaries use observed rates only. '
        'Base slope uses actual timestamps, and jump variability accounts for a missing interval. Full-six-bin features match V4 numerically.', '',
        'Retrain the existing 8-feature personal forest (128 trees,max_samples256) and 11-feature base fallback '
        '(128 trees,max_samples128) on normal PPG only. Keep participant assignments, seed42, movement contexts, '
        'V4 recent-reference/MAD and 60/120s definitions, and frozen training-only V3 priors. '
        'Calibrate each forest using normal validation q99; no tilt class0 is added to training. '
        'Only low movement has enough advanced train/validation support. Legacy route strings `v3_fallback` refer to the '
        'retrained V5 base forest in these outputs, not the frozen V3 model.', '',
        'Use model/train_v5.ipynb and model/test_v5.ipynb with FaintGuard (.venv). '
        'The selected bundle is model/artifacts/v5/isolation_forest.joblib. Data are '
        'splits/{train,val,test}/features.npz with base(11D) and personal_compact(8D); use vector_index and '
        'advanced_index from metadata rather than joining matrices by row position. '
        'observed_current_bins records full/partial evidence. All V4 models/data and root train/val/test remain preserved.', '',
        '## Limits', '',
        'Coverage improves but remains low; unknown is never reported as normal. The recent history model still handles '
        f"only {r['normal_test']['personal_history']} normal-test windows; most use the base fallback. "
        'All class0 controls are retained; class1 requires heart rate, including mixed HR+pressure, and excludes the '
        'same 19 reserved pressure-only positives. Tilt is ECG replay assuming low movement. '
        'The repeatedly inspected tilt partition is retrospective; its rule-derived candidate markers are not confirmed faint onsets. '
        'No model is deployed or frontend behavior changed.', '']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    if not (OUT/'rejected_window_examples.png').exists():waveform_examples()
    return r


if __name__=='__main__':generate()
