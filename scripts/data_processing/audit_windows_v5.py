"""Audit observed-only partial windows on normal train/val before test evaluation."""

from collections import defaultdict, deque
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.io import loadmat

from audit_ppg_v5 import OUT, V3
from create_ppg_samples import ROOT, write_csv
from investigate_pulses_v3 import second_ecg_rate
from prepare_personalized import read_csv
from window_features_v5 import acceptable


def run(test=False):
    report_path=OUT/('heldout_window_audit.json' if test else 'window_audit.json')
    if report_path.exists():return
    if test and not (OUT/'window_audit.json').exists():raise ValueError('Freeze policy before held-out audit')
    output=[]
    for path in sorted((V3/'recordings_clean/wildppg').glob('*.csv')):
        rows=read_csv(path)
        if (rows[0]['split']=='test')!=test:continue
        dest=OUT/f'{"heldout_window" if test else "window"}_audit_{path.stem}.csv'
        if dest.exists():continue
        ecg_cache={float(r['end_seconds']):r for r in read_csv(ROOT/'data/processed/sensor_comparison/recordings'/path.name)}
        categories=defaultdict(list);history=deque(maxlen=6);previous=None
        for r in rows:
            end=float(r['end_seconds'])
            if previous is not None and abs(end-previous-5)>1e-5:history.clear()
            previous=end;history.append(r)
            rates=np.array([float(p['rate_bpm']) for p in history]);valid=np.array([p['valid']=='True' for p in history])
            if len(history)==6 and acceptable(rates,valid):categories['full6' if all(valid) else 'partial5'].append(list(history))
        ecg=loadmat(ROOT/'data/original_data/WildPPG/data'/(path.stem+'.mat'),simplify_cells=True,variable_names=['sternum'])['sternum']['ecg']['v']
        times=np.arange(len(ecg))/128
        ref_rates={};result=[]
        for category,windows in categories.items():
            # Sampling considers PPG eligibility only, never reference quality or errors.
            for index in np.linspace(0,len(windows)-1,min(100 if test else 50,len(windows)),dtype=int):
                window=windows[index];end=float(window[-1]['end_seconds'])
                references=[];qualified=True
                for b in window:
                    t=float(b['end_seconds']);original=ecg_cache[t]
                    if t not in ref_rates:
                        secondary=np.nan
                        if float(original['ecg_quality'])>=.9:
                            try:
                                with warnings.catch_warnings():
                                    warnings.simplefilter('ignore');secondary=second_ecg_rate(ecg,times,t-5,t,128)
                            except (ValueError,IndexError,ZeroDivisionError):pass
                        value=float(original['ecg_rate_bpm'])
                        ref_rates[t]=(value,bool(np.isfinite(secondary) and abs(secondary-value)<=max(5,.05*secondary)))
                    value,ok=ref_rates[t];references.append(value);qualified &= ok
                pulse=np.array([float(p['rate_bpm']) for p in window]);valid=np.array([p['valid']=='True' for p in window])
                first=np.median(pulse[:2][valid[:2]]);last=np.median(pulse[-2:])
                efirst=np.median(references[:2]);elast=np.median(references[-2:])
                result.append(dict(source_file=rows[0]['source_file'],participant_key=rows[0]['participant_key'],
                    split=rows[0]['split'],category=category,end_seconds=end,reference_valid=qualified,
                    ppg_first10_bpm=float(first),ppg_last10_bpm=float(last),ecg_first10_bpm=float(efirst),ecg_last10_bpm=float(elast),
                    last10_error_bpm=float(abs(last-elast)),net30_error_bpm=float(abs((last-first)-(elast-efirst))),
                    worst_observed_bin_error_bpm=float(np.max(abs(pulse[valid]-np.array(references)[valid])))))
        write_csv(dest,list(result[0]),result)
        print('Audited windows',path.stem,len(result),flush=True)
    for p in OUT.glob('heldout_window_audit_*.csv' if test else 'window_audit_*.csv'):output+=read_csv(p)
    summary={}
    for split in (['test'] if test else ['train','val']):
        summary[split]={}
        for category in ['full6','partial5']:
            selected=[r for r in output if r['split']==split and r['category']==category]
            good=[r for r in selected if r['reference_valid']=='True']
            last=np.array([float(r['last10_error_bpm']) for r in good]);net=np.array([float(r['net30_error_bpm']) for r in good])
            summary[split][category]=dict(sampled=len(selected),qualified=len(good),last10_within5=float(np.mean(last<=5)),
                median_last10_error_bpm=float(np.median(last)),median_net30_error_bpm=float(np.median(net)),
                mean_last10_error_bpm=float(np.mean(last)),mean_net30_error_bpm=float(np.mean(net)))
    if test:
        accepted=json.loads((OUT/'window_audit.json').read_text())['criteria_met']
    else:
        val=summary['val'];partial=val['partial5'];full=val['full6']
        accepted=partial['qualified']>=30 and partial['last10_within5']>=full['last10_within5']-.05 and partial['median_net30_error_bpm']<=5
    report=dict(complete=True,selected_policy='observed5_latest2' if accepted else 'full6',
        criteria_met=bool(accepted),summary=summary,
        reference='Two ECG methods agree for all six reference bins, original ECG quality>=.9; estimated, not annotated ground truth',
        sampling=f'Up to {100 if test else 50} full and partial PPG-eligible windows uniformly per person; may overlap temporally',
        used_for_selection=not test)
    report_path.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    import sys
    run('--test' in sys.argv)
