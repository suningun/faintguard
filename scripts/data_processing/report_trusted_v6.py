"""Fixed-model comparison, calibration diagnosis and trusted-state audit plots."""

from collections import Counter,defaultdict
import json

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from create_ppg_samples import ROOT,write_csv
from prepare_personalized import read_csv
from prepare_trusted_v6 import OUT,V4
from train_trusted_v6 import load_split
from trusted_reference_v6 import CONFIG,FEATURES,TrustedReference


def synthetic():
    state=TrustedReference();rows=[]
    # No medical labels: controlled rates and externally supplied guard scores.
    for end in range(5,1805,5):
        suspicious=600<end<=1000
        rate=45. if suspicious else 70. if end<=1000 else 78.
        guard=.7 if suspicious else .3
        ref=state.step(end,'low',rate,True,guard,.6,True)
        rows.append(dict(end_seconds=end,observed_rate_bpm=rate,guard_score=guard,**ref))
    write_csv(OUT/'synthetic_update_trace.csv',list(rows[0]),rows)
    fig,ax=plt.subplots(figsize=(11,3.5))
    t=[p['end_seconds'] for p in rows]
    ax.plot(t,[p['observed_rate_bpm'] for p in rows],label='Observed rate (synthetic)',alpha=.6)
    ax.plot(t,[p['center_bpm'] for p in rows],label='Trusted center',lw=2)
    ax.axvspan(600,1000,color='red',alpha=.1,label='Supplied guard above freeze cutoff')
    ax.set(xlabel='Seconds',ylabel='BPM',title='Delayed initialization, frozen suspicious period, slow update after resumption')
    ax.legend(fontsize=8);ax.grid(alpha=.15);fig.tight_layout();fig.savefig(OUT/'update_rules.png',dpi=150);plt.close(fig)


def generate():
    r=json.loads((OUT/'report.json').read_text());old=r['baseline_v4'];model=joblib.load(OUT/'models/isolation_forest.joblib')
    diagnostics={}
    for split in ['train','val','test']:
        data=load_split(split);diagnostics[split]={}
        for context,forest in model['models'].items():
            meta=[p for p in data['rows'] if p['history_ready'] and p['context']==context]
            X=data['X'][[p['feature_index'] for p in meta]]
            scores=-forest.score_samples(X)
            diagnostics[split][context]=dict(windows=len(meta),people=sorted({p['participant_key'] for p in meta}),
                feature_min=X.min(axis=0).tolist(),feature_max=X.max(axis=0).tolist(),
                score_quantiles=dict(zip(['min','median','q95','q99','max'],np.quantile(scores,[0,.5,.95,.99,1]).tolist())),
                equal_alert_cutoff=int(sum(scores==model['thresholds'][context])))
    protocol=r['protocol'];reserved=set(protocol['final_sources'])
    exact=read_csv(OUT/'tilt_hr_exact.csv');baseline={(p['sample_file'],p['lead_seconds']):p for p in read_csv(V4/'tilt_hr_exact.csv')}
    cases=[]
    for p in exact:
        if p['source_file'] not in reserved or p['lead_seconds']!='5':continue
        oldcase=baseline[p['sample_file'],p['lead_seconds']]
        cases.append(dict(sample_file=p['sample_file'],source_file=p['source_file'],candidate_signals=p['candidate_signals'],
            v4_flag=oldcase['flagged'],v6_flag=p['flagged'],route=p['route'],v4_score=oldcase['score'],v6_score=p['score'],
            threshold=p['threshold'],trusted_center_bpm=p['trusted_center_bpm'],trusted_scale_bpm=p['trusted_scale_bpm'],
            recent_v4_center_bpm=p['recent_anchor_bpm'],recent_v4_scale_bpm=p['recent_scale_bpm']))
    write_csv(OUT/'reserved_hr_cases.csv',list(cases[0]),cases)
    head=[p for p in exact if p['scorable']=='True' and p['route']=='trusted_reference']
    diagnostics['tilt_head']=dict(scorable_exact_probes=len(head),flagged=sum(p['flagged']=='True' for p in head),
        equal_alert_cutoff=sum(float(p['score'])==float(p['threshold']) for p in head),
        maximum_observed_score=max(float(p['score']) for p in head))
    r['calibration_diagnosis']=diagnostics
    r['promotion_recommended']=False
    r['conclusion']='Do not replace V4: trusted-reference head loses HR-related detection; equal coverage and normal flags are largely V4 fallback.'
    r['reserved_case_changes']=dict(lost=[p['sample_file'] for p in cases if p['v4_flag']=='True' and p['v6_flag']=='False'],
                                    gained=[p['sample_file'] for p in cases if p['v4_flag']=='False' and p['v6_flag']=='True'])
    (OUT/'report.json').write_text(json.dumps(r,indent=2))
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for i,(name,data) in enumerate([('V4',old['reserved']),('V6',r['reserved'])]):
        values=[data['exact'][str(lead)]['flagged']/12*100 for lead in [10,5]]
        bars=axes[0].bar(np.arange(2)+(i-.5)*.35,values,width=.35,label=name)
        axes[0].bar_label(bars,[f"{data['exact'][str(lead)]['flagged']}/12" for lead in [10,5]],padding=3)
        bars=axes[1].bar(i,data['class0']['flagged']/1256*100)
        axes[1].bar_label(bars,[f"{data['class0']['flagged']}/1256"],padding=3)
    axes[0].set(xticks=[0,1],xticklabels=['-10s','-5s'],ylim=(0,80),ylabel='HR-related class1 flags (%)',title='Reserved tilt: sensitivity falls');axes[0].legend()
    axes[1].set(xticks=[0,1],xticklabels=['V4','V6'],ylim=(0,3),ylabel='Class0 flags / scorable (%)',title='Same 1,257 controls; one unknown')
    values=[old['normal_test']['coverage']*100,r['normal_test']['coverage']*100]
    bars=axes[2].bar(['V4','V6'],values);axes[2].bar_label(bars,[f'{v:.2f}%' for v in values],padding=3)
    axes[2].set(ylim=(0,7),ylabel='Normal PPG scorable (%)',title='Coverage unchanged')
    for ax in axes:ax.grid(axis='y',alpha=.15)
    fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=150);plt.close(fig)
    synthetic()
    lines=['# Trusted-reference baseline experiment V6','',
        '**Do not replace V4.** The three baseline protections are implemented and the same eight-feature forest '
        'was retrained, but this configuration loses most HR-related tilt detection. No threshold was lowered after '
        'reserved scoring. Normal flags and coverage remain unchanged, largely because most normal windows retain V4 predictions.','',
        '| Metric | Frozen V4 | V6 |','| --- | --- | --- |',
        f"| Normal-test flags | 12/1683 (0.71%) | {r['normal_test']['flagged']}/1683 ({r['normal_test']['flag_fraction_scorable']:.2%}) |",
        '| Normal-test coverage | 1683/31662 (5.32%) | 1683/31662 (5.32%) |',
        f"| Reserved HR class1 at -10s | 6/12 | {r['reserved']['exact']['10']['flagged']}/12 |",
        f"| Reserved HR class1 at -5s | 7/12 | {r['reserved']['exact']['5']['flagged']}/12 |",
        f"| Reserved class0 flags | 28/1257 | {r['reserved']['class0']['flagged']}/1257 |",'',
        'Both models can score 11/12 exact -10s probes, all 12 exact -5s probes, and 1256/1257 class0 controls. '
        'Normal checks occur every 5s and overlap, so flagged windows are not independent vibration episodes. '
        'Presumed-normal daily activities and tilt class0 controls are separate cohorts; class0 is marker-negative, not confirmed healthy.','',
        f"Development HR flags: -10s 4/12 → {r['development']['exact']['10']['flagged']}/12; "
        f"-5s 6/12 → {r['development']['exact']['5']['flagged']}/12. Development class0 34/1985 → {r['development']['class0']['flagged']}/1985. "
        f"Normal validation flags 4/658 → {r['normal_validation']['flagged']}/658. These outcomes were recorded without configuration selection.",'',
        '![Comparison](comparison.png)','',
        '## Implemented reference rules','',
        '1. **Delay:** hold eligible source observations for at least 120s before promotion. Admission uses real '
        'bins in a currently qualified safe 30s window, deduplicated by native context/timestamp. The source timestamp '
        'defines age. Suspicious current scores are checked before any matured observations are promoted.','',
        '2. **Freeze:** the fixed V4 guardian is calibrated at the normal-validation route/context 95th percentile, '
        'strictly below its existing vibration threshold. Suspicion clears the quarantine. Invalid current signal, '
        'unknown guard or movement transitions pause updates. Require 30s of continuous safe same-context checks '
        'before resumption. Gaps clear quarantine; stale queued observations expire after 300s.','',
        '3. **Slow adaptation:** initialize each context from 12 matured eligible observations using median and '
        'MAD (scale floor 2 BPM). Subsequent center/variance updates use a 1800s time constant and innovation clipping '
        'at 3 historical scales. Total changes per check are capped at 0.05 BPM for center and 0.02 BPM for scale, '
        'including when multiple delayed observations mature together.','',
        'Raw quality-valid rate history is never frozen: actual current and 60/120s measurements still drive the '
        'trend features. Only reference updates are protected. The same eight columns/order are kept. Five normalized '
        'columns use trusted center/scale; the three fractional-change columns remain bit-identical to native V4 values. '
        'No freeze flag, timestamp, participant ID or confidence is added as a forest feature.','',
        '![Controlled update-rule trace](update_rules.png)','',
        'The synthetic plot supplies the guard score externally to demonstrate updater mechanics; it does not show '
        'that the model detects a synthetic or clinical faint. A guardian that misses a change can still admit it later.','',
        '## Fixed guardian and causality','',
        'Feature preparation cannot rely on the newly fitted forest before it exists. V6 therefore packages a frozen '
        'V4 guardian under its original reference policy, plus the new trusted-reference head. The guardian alone '
        'controls baseline freezes. V6-only alerts do not create an additional feedback path. This design keeps '
        'offline preparation and runtime policy reproducible, but it adds a dependency on the old guard and does '
        'not guarantee freezing every newly fitted-head alert. This is an explicit limitation, not an implemented '
        'self-updating forest.','',
        'The trained head keeps V4 settings: 128 trees, max_samples256, seed42, dataset/person balancing, normal-only '
        'training and normal-validation q99 calibration. Missing trusted/lag support or unsupported contexts use the '
        'entire frozen V4 prediction; invalid current stays unknown. V4 cleaning, full-six-bin windows, motion contexts '
        'and participant assignments remain unchanged. No V5 partial-window change is mixed into this experiment.','',
        'Exact marker probes read the latest trusted snapshot at or before their cutoff. They never update the '
        'regular state or read a future snapshot. Metadata preserves trusted_snapshot_seconds, center/scale, accepted '
        'bins, queued bins, update reasons, guardian score and freeze threshold for auditing.','',
        '## Why the comparison failed','',
        f"Only {r['model_support']['low']['train']} low-context windows from {r['model_support']['low']['train_people']} training people "
        f"and {r['model_support']['low']['validation']} validation windows from {r['model_support']['low']['validation_people']} person "
        'support the trusted head. The stricter admission policy removed most of the original normal cohort. '
        'Moderate movement lacks validation support and gets no new head.','',
        f"The low-context alert cutoff is **{model['thresholds']['low']:.12f}**, the maximum of the 72 validation "
        'scores under the fixed q99/higher calibration rule. The validation feature range is broader than the '
        'training range for several normalized trends. Some severe tilt inputs tie that score instead of exceeding '
        'it. The strict `score > threshold` rule therefore does not flag them; treating ties differently or lowering '
        'the threshold after seeing reserved data would be a new experiment, not a correction to this result.','',
        f"Across HR exact probes using the trusted head, it flags {diagnostics['tilt_head']['flagged']}/{diagnostics['tilt_head']['scorable_exact_probes']}; "
        f"{diagnostics['tilt_head']['equal_alert_cutoff']} tie the cutoff. The single reserved -5s detection uses V4 fallback, "
        'not the new trusted head. Lower class0 flags therefore do not establish a useful improvement.','',
        f"Only {r['normal_test']['trusted_reference']} of 1683 normal-test scorable windows use the new head. "
        'All 35 were unflagged by both models. The other 1648 retain V4 outputs, explaining the unchanged normal '
        'flag count and coverage. Baseline protection does not recover rejected PPG.','',
        'The reference can also become stale after long pauses or ordinary changes within the same broad movement '
        'context. Low wrist movement does not establish a constant physiological state. Delay/freeze/slew limits '
        'protect a reference mechanically but cannot guarantee that its initial or later accepted observations are healthy.','',
        '## Artifacts and reproducibility','',
        'Use model/train_v6.ipynb, then model/test_v6.ipynb with FaintGuard (.venv). '
        'The new bundle is model/artifacts/v6/isolation_forest.joblib. Prepared '
        'splits/{train,val,test}/features.npz contain X with exactly eight columns and feature_names. '
        'metadata.csv keeps every attempted check; feature_index links trusted-ready rows to X. '
        'v4_score/v4_flag/v4_route retain the fallback and guardian provenance. Update metadata '
        'is not a model input. reserved_hr_cases.csv compares all 12 HR-related reserved -5s cases.','',
        'protocol.json records the pre-fit policy and its admission clarification, made after initial normal '
        'train/validation support was too sparse but before model fitting or tilt outcome scoring. No support '
        'threshold was relaxed; no parameters were selected using reserved results. Python state/replay code is '
        'implemented, but C/C++ firmware export and hardware integration are not.','',
        'All original 19 reserved pressure-only positives remain excluded; mixed HR+pressure cases stay included '
        'and all original class0 sources remain. Tilt is ECG with low movement assumed, not production wrist '
        'PPG. This repeatedly examined partition is retrospective and its candidate markers are not verified '
        'syncope. Frozen V4 and earlier datasets/models remain unchanged.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    return r


if __name__=='__main__':generate()
