"""Predeclared normal train/validation audit; held-out pulse audit only after selection."""

from collections import defaultdict
import json
from pathlib import Path
import warnings

import numpy as np

from create_ppg_samples import ROOT, write_csv
from prepare_personalized import read_csv
from pulse_cleaning_v3 import clean_segments
from pulse_cleaning_v5 import VARIANTS, evidence, choose

OUT = ROOT/'data/processed/ppg_coverage_v5'
V3 = ROOT/'data/processed/pulse_extraction_v3'
V4 = ROOT/'data/processed/personal_iforest_v4'


def summarize(rows, variant, split, selection='uniform'):
    selected = [r for r in rows if r['split'] == split and r['selection'] == selection and r['reference_valid']]
    usable = [r for r in selected if r[variant+'_valid']]
    error = np.array([abs(r[variant+'_bpm']-r['ecg_bpm']) for r in usable])
    rescued = [r for r in usable if not r['v3_valid']]
    rescued_error = np.array([abs(r[variant+'_bpm']-r['ecg_bpm']) for r in rescued])
    people = defaultdict(list)
    for r in selected: people[r['participant_key']].append(r)
    utility = []
    for group in people.values():
        good = sum(r[variant+'_valid'] and abs(r[variant+'_bpm']-r['ecg_bpm']) <= 5 for r in group)
        bad = sum(r[variant+'_valid'] and abs(r[variant+'_bpm']-r['ecg_bpm']) > 5 for r in group)
        utility.append((good-3*bad)/len(group))
    return dict(reference_bins=len(selected), retained=len(usable), coverage=len(usable)/max(1,len(selected)),
        within5=float(np.mean(error <= 5)) if len(error) else 0.,
        mean_error_bpm=float(error.mean()) if len(error) else None,
        median_error_bpm=float(np.median(error)) if len(error) else None,
        recovered=len(rescued), recovered_within5=float(np.mean(rescued_error <= 5)) if len(rescued_error) else None,
        macro_utility=float(np.mean(utility)) if utility else -1.)


def initialize():
    import hashlib
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists(): return
    protocol = dict(variants=VARIANTS, sample_plan='300 uniformly spaced bins + up to 100 uniformly spaced V3 rejected bins per train/validation WildPPG recording; duplicates across strata allowed, analyzed separately',
        ECG='Offline audit only: existing ECG shape quality >=.9 and independent NeuroKit ECG rate agrees within max(5 BPM, 5%)',
        selection='Normal validation uniform: >=90% within5BPM and recovery precision>=85% if >=10 recovered; then highest macro (good-3*bad)/all reference bins. No eligible improvement: retain V3.',
        heldout_plan='Use the same 200 uniform bins per held-out WildPPG recording as V3; audit after cleaner selection only',
        windows='Unchanged six valid 5s bins, 30s window, 5s stride, no interpolation or invented beats',
        model='V4 personal_compact 8 features,128 trees,max_samples256; retrain base11 fallback with V3 fixed settings on normal PPG only. Context calibration normal val q99. New history context supported only with >=128 train and >=30 val.',
        model_selection='No tilt-based cleaner selection. If normal-validation class0/HR development tradeoff fails V4 budget, report failure; do not tune on reserved.',
        baseline_sha256=hashlib.sha256((V4/'models/isolation_forest.joblib').read_bytes()).hexdigest(),
        retrospective='Normal/tilt aggregate test metrics previously examined; reserved remains retrospective, no fresh holdout.')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))


def audit(test=False):
    from scipy.io import loadmat
    from investigate_pulses_v3 import second_ecg_rate
    initialize()
    if test and not (OUT/'cleaner_selection.json').exists(): raise ValueError('Select cleaner before test audit')
    allrows=[]
    reference_cache={(r['source_file'],float(r['end_seconds'])):r for r in read_csv(V3/'heldout_audit_windows.csv')} if test else {}
    for path in sorted((V3/'recordings_clean/wildppg').glob('*.csv')):
        original=read_csv(path); split=original[0]['split']
        if (split=='test') != test: continue
        dest=OUT/f'audit_{path.stem}.csv'
        if dest.exists():
            print('Cached audit',path.stem,flush=True)
            continue
        source=original[0]['source_file']
        ecgrows={float(r['end_seconds']):r for r in read_csv(ROOT/'data/processed/sensor_comparison/recordings'/path.name)}
        uniform=[original[i] for i in np.linspace(0,len(original)-1,200 if test else 300,dtype=int)]
        rejected=[r for r in original if r['valid']!='True']
        challenge=[rejected[i] for i in np.linspace(0,len(rejected)-1,min(100,len(rejected)),dtype=int)]
        with np.load(ROOT/'data/processed/activity_ppg'/source) as d:
            times, raw, seg=d['time_seconds'],d['ppg'],d['segment_id']
        filtered=clean_segments(raw,seg,128)
        edges=np.r_[0,np.flatnonzero(np.diff(seg)!=0)+1]
        starts={int(seg[i]):float(times[i]) for i in edges if seg[i]>=0}
        ecg=None if test else loadmat(ROOT/'data/original_data/WildPPG/data'/(path.stem+'.mat'),simplify_cells=True,variable_names=['sternum'])['sternum']['ecg']['v']
        output=[];computed={}
        for selection,chosen in [('uniform',uniform),('rejected_challenge',challenge if not test else [])]:
            for old in chosen:
                end=float(old['end_seconds'])
                if end not in computed:
                    lo,hi=np.searchsorted(times,[max(starts[int(seg[np.searchsorted(times,end-5)])],end-10),end])
                    r=dict(source_file=source,participant_key=old['participant_key'],split=split,end_seconds=end,context=old['context'],
                           reference_valid=False,ecg_bpm=float(ecgrows[end]['ecg_rate_bpm']),independent_ecg_bpm=np.nan)
                    if test:
                        ref=reference_cache[source,end]
                        r.update(reference_valid=ref['reference_valid']=='True',independent_ecg_bpm=float(ref['independent_ecg_bpm']))
                    else:
                        try:
                            with warnings.catch_warnings():
                                warnings.simplefilter('ignore');secondary=second_ecg_rate(ecg,times,end-5,end,128)
                            r.update(independent_ecg_bpm=secondary,reference_valid=bool(float(ecgrows[end]['ecg_quality'])>=.9 and np.isfinite(secondary) and abs(secondary-r['ecg_bpm'])<=max(5,.05*secondary)))
                        except (ValueError,IndexError,ZeroDivisionError):pass
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        ev=evidence(times[lo:hi],filtered[lo:hi],end-5,end,128,old,float(old['motion_overlap']),float(old['motion_rms_g']))
                    for variant in VARIANTS:
                        rate,valid,reason=choose(ev,variant)
                        r.update({variant+'_bpm':rate,variant+'_valid':valid,variant+'_reason':reason})
                    computed[end]=r
                output.append(dict(computed[end],selection=selection))
        write_csv(dest,list(output[0]),output)
        print('Audited',split,path.stem,len(output),flush=True)
    for path in sorted(OUT.glob('audit_*.csv')):
        for r in read_csv(path):
            if (r['split']=='test')!=test:continue
            for name in ['reference_valid']+[v+'_valid' for v in VARIANTS]:r[name]=r[name]=='True'
            for name in ['ecg_bpm']+[v+'_bpm' for v in VARIANTS]:r[name]=float(r[name])
            allrows.append(r)
    summaries={variant:{split:summarize(allrows,variant,split) for split in (['test'] if test else ['train','val'])} for variant in VARIANTS}
    if test:
        selected=json.loads((OUT/'cleaner_selection.json').read_text())['selected']
        (OUT/'heldout_pulse_audit.json').write_text(json.dumps(dict(selected=selected,results={v:summaries[v] for v in ['v3',selected]}),indent=2))
    else:
        eligible=[v for v in VARIANTS if summaries[v]['val']['within5']>=.9 and (summaries[v]['val']['recovered']<10 or summaries[v]['val']['recovered_within5']>=.85)]
        selected=max(eligible,key=lambda v:summaries[v]['val']['macro_utility']) if eligible else 'v3'
        (OUT/'cleaner_selection.json').write_text(json.dumps(dict(selected=selected,eligible=eligible,results=summaries,
            rejected_challenge={v:{s:summarize(allrows,v,s,'rejected_challenge') for s in ['train','val']} for v in VARIANTS}),indent=2))
    print(json.dumps(summaries,indent=2),flush=True)


if __name__=='__main__':
    import sys
    audit('--test' in sys.argv)
