"""Replay selected PPG rescue and rebuild isolated V5 normal splits."""

from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import warnings

import numpy as np
from threadpoolctl import threadpool_limits

from audit_ppg_v5 import OUT, V3
from create_ppg_samples import ROOT, write_csv
from prepare_personalized import read_csv
from pulse_cleaning_v3 import clean_segments
from pulse_cleaning_v5 import evidence, choose
from personal_features_v4 import arrays_from_rows
from window_features_v5 import stream_observed, personal_observed


def process_recording(job):
    path, fs, variant = job
    dest=OUT/'recordings_clean'/path.parent.name/path.name
    if dest.exists(): return str(path), 'cached'
    rows=read_csv(path);source=rows[0]['source_file']
    if variant=='v3':
        result=[dict(r,v3_rate_bpm=r['rate_bpm'],v3_valid=r['valid'],v3_reason=r['reason']) for r in rows]
        dest.parent.mkdir(parents=True,exist_ok=True)
        write_csv(dest,list(result[0]),result)
        return source,'V3 pulse estimates retained; window policy changes separately'
    with threadpool_limits(limits=1):
        with np.load(ROOT/'data/processed/activity_ppg'/source) as d:
            times,raw,segments=d['time_seconds'],d['ppg'],d['segment_id']
        filtered=clean_segments(raw,segments,fs)
        edges=np.r_[0,np.flatnonzero(np.diff(segments)!=0)+1]
        starts={int(segments[i]):float(times[i]) for i in edges if segments[i]>=0}
        result=[]
        for row in rows:
            end=float(row['end_seconds'])
            lo,hi=np.searchsorted(times,[max(starts[int(segments[np.searchsorted(times,end-5)])],end-10),end])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                ev=evidence(times[lo:hi],filtered[lo:hi],end-5,end,fs,row,float(row['motion_overlap']),float(row['motion_rms_g']))
            rate,valid,reason=choose(ev,variant)
            result.append(dict(row,v3_rate_bpm=row['rate_bpm'],v3_valid=row['valid'],v3_reason=row['reason'],
                               rate_bpm=rate,valid=valid,reason=reason))
    dest.parent.mkdir(parents=True,exist_ok=True)
    temporary=dest.with_suffix('.partial.csv');write_csv(temporary,list(result[0]),result);temporary.replace(dest)
    return source,dict(total=len(result),v3_valid=sum(r['v3_valid']=='True' for r in result),valid=sum(r['valid'] for r in result),
                       reasons=dict(Counter(r['reason'] for r in result)))


def prepare(workers=3):
    if (OUT/'preparation.json').exists():return json.loads((OUT/'preparation.json').read_text())
    variant=json.loads((OUT/'cleaner_selection.json').read_text())['selected']
    records={r['file']:r for r in map(json.loads,(ROOT/'data/processed/activity_ppg/manifest.jsonl').read_text().splitlines())}
    jobs=[]
    for path in sorted((V3/'recordings_clean').glob('*/*.csv')):
        row=read_csv(path)[0]
        jobs.append((path,records[row['source_file']]['sample_rate_hz'],variant))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending=[pool.submit(process_recording,job) for job in jobs]
        for i,future in enumerate(as_completed(pending),1):print('Cleaned V5',i,len(jobs),future.result(),flush=True)
    groups=[]
    for path in sorted((OUT/'recordings_clean').glob('*/*.csv')):
        rows=read_csv(path)
        for r in rows:r.update(valid=r['valid']=='True',rate_bpm=float(r['rate_bpm']),end_seconds=float(r['end_seconds']))
        groups.append(rows)
    # Freeze training-only V3 priors so tilt base vectors and slow-updater policy stay identical.
    priors=json.loads((V3/'population_priors.json').read_text())
    (OUT/'population_priors.json').write_text(json.dumps(priors,indent=2))
    matrices=defaultdict(list);advanced=defaultdict(list);metadata=defaultdict(list)
    report=dict(complete=False,selected_cleaner=variant,splits={},bin_quality={})
    for rows in groups:
        arrays=arrays_from_rows(rows)
        for original,vector,context,reference,rates,valid in stream_observed(rows,priors):
            split=original['split'];end=original['end_seconds']
            r=dict(source_file=original['source_file'],participant_key=original['participant_key'],dataset=original['dataset'],
                end_seconds=end,context=context,scorable=vector is not None,vector_index=-1,history_ready=False,advanced_index=-1,
                baseline_bpm=reference[0],scale_bpm=reference[1],eligible_history_seconds=reference[2],
                recent_anchor_bpm=np.nan,recent_scale_bpm=np.nan,history_bins=0,history_reason='current_signal_unknown')
            r['observed_current_bins']=int(sum(valid)) if valid is not None else 0
            if vector is not None:
                r['vector_index']=len(matrices[split]);matrices[split].append(vector)
                features,ref=personal_observed(arrays,end,rates,valid,original['context'])
                r.update(recent_anchor_bpm=ref['anchor_bpm'],recent_scale_bpm=ref['scale_bpm'],history_bins=ref['history_bins'],history_reason=ref['reason'])
                if features is not None:
                    r.update(history_ready=True,advanced_index=len(advanced[split]));advanced[split].append(features)
            metadata[split].append(r)
    for split in ['train','val','test']:
        folder=OUT/'splits'/split;folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'features.npz',base=np.array(matrices[split]).reshape(-1,11),personal_compact=np.array(advanced[split]).reshape(-1,8))
        write_csv(folder/'metadata.csv',list(metadata[split][0]),metadata[split])
        report['splits'][split]=dict(attempted=len(metadata[split]),scorable=len(matrices[split]),advanced_ready=len(advanced[split]),
            ready_contexts=dict(Counter(r['context'] for r in metadata[split] if r['history_ready'])))
        bins=[r for rows in groups for r in rows if r['split']==split]
        report['bin_quality'][split]=dict(total=len(bins),valid=sum(r['valid'] for r in bins),v3_valid=sum(r['v3_valid']=='True' for r in bins),reasons=dict(Counter(r['reason'] for r in bins)))
    report['complete']=True
    (OUT/'preparation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    return report


if __name__=='__main__':prepare()
