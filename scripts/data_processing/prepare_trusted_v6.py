"""Freeze guard calibration, replay trusted states and prepare same-eight inputs."""

from bisect import bisect_right
from collections import defaultdict,Counter
import hashlib
import json

import joblib
import numpy as np

from create_ppg_samples import ROOT,write_csv
from prepare_personalized import read_csv
from prepare_personal_v4 import OUT as V4,V3
from train_personal_v4 import load_split as load_v4,route_score,tilt_data as tilt_v4
from trusted_reference_v6 import CONFIG,FEATURES,TrustedReference,renormalize_v4

OUT=ROOT/'data/processed/trusted_reference_v6'


def initialize():
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():return json.loads((OUT/'protocol.json').read_text())
    original=json.loads((V4/'protocol.json').read_text())
    protocol=dict(config=CONFIG,features=list(FEATURES),window_seconds=30,stride_seconds=5,
        cleaner='Frozen V3 per-bin PPG quality; six consecutive valid bins, unchanged from V4',
        cohort='Same participant splits; normal PPG only for fitting/calibration; all original tilt class0 retained; class1 requires heart rate including mixed HR+pressure',
        guard='Frozen full V4 routing/scoring on its original features. Guard does not depend on V6 forest; no circular training or deployment feedback.',
        calibration='Guard freeze thresholds: normal validation route/context q95, pooled same-route fallback if fewer than30; capped strictly below V4 alert. V6 alerts: normal validation q99, same native context.',
        update_order='Evaluate current guard before promoting matured observations; quarantine120s, quiet same-context30s, bootstrap12 eligible observations, bounded slow updates thereafter. Invalid current or transitions pause promotion; suspicious clears quarantine; gaps clear quarantine. Trust persists per context, per recording.',
        probes='Exact -5/-10 probes read the most recent regular-grid trusted state at or before cutoff; never observe/update reference with a probe or future grid point.',
        training=dict(n_estimators=128,max_samples=256,random_state=42,minimum_context_train=128,minimum_context_validation=30),
        fallback='Frozen V4 prediction when trusted reference/raw lag support or trained context unavailable; unknown current remains unknown',
        selection='One predeclared configuration; no tilt or normal-test parameter/threshold selection',
        warning='Guardian misses and slow changes can still contaminate a baseline; rolling features and frozen guard are not medical proof of normality',
        development_sources=original['development_sources'],final_sources=original['final_sources'],
        baseline_v4_sha256=hashlib.sha256((V4/'models/isolation_forest.joblib').read_bytes()).hexdigest(),
        retrospective='Tilt and prior normal aggregate test results already inspected; comparison is retrospective, not fresh clinical validation')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    return protocol


def score_guard(data,rows):
    guard=joblib.load(V4/'models/isolation_forest.joblib')
    return route_score(guard,data['base'],data['personal_compact'],rows)


def freeze_thresholds():
    initialize()
    dest=OUT/'guard_thresholds.json'
    if dest.exists():return json.loads(dest.read_text())
    data,rows=load_v4('val');scores,_,routes,alerts=score_guard(data,rows)
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        if np.isfinite(scores[i]):groups[routes[i],r['context']].append(i)
    thresholds={};support={}
    for (route,context),ids in groups.items():
        calibration=ids if len(ids)>=30 else [i for i in range(len(rows)) if routes[i]==route]
        value=float(np.quantile(scores[calibration],CONFIG['freeze_quantile'],method='higher'))
        threshold=min(value,float(np.min(alerts[ids]))-1e-9)
        key=route+'|'+context
        thresholds[key]=threshold;support[key]=dict(native=len(ids),calibration=len(calibration),pooled=len(ids)<30)
    result=dict(thresholds=thresholds,support=support,source='Normal validation only; no normal-test or tilt scores')
    dest.write_text(json.dumps(result,indent=2));return result


def threshold_for(thresholds,route,context):
    if route=='unknown':return np.nan
    key=route+'|'+context
    if key in thresholds:return thresholds[key]
    # An unseen context remains ineligible for trust updates; never invent a freeze cutoff.
    return np.nan


def enrich_normal(split,thresholds):
    data,meta=load_v4(split);scores,flags,routes,alerts=score_guard(data,meta)
    groups=defaultdict(list)
    for i,r in enumerate(meta):groups[r['source_file']].append((i,r))
    output=[];matrix=[];stats={}
    for source,rows in groups.items():
        original=read_csv(V3/'recordings_clean'/source.split('/')[-2]/source.split('/')[-1].replace('.npz','.csv'))
        bins={float(r['end_seconds']):r for r in original};state=TrustedReference()
        for index,r in rows:
            end=float(r['end_seconds']);observed=bins[end];context=observed['context']
            freeze=threshold_for(thresholds,routes[index],r['context'])
            ref=state.step(end,context,float(observed['rate_bpm']),observed['valid']=='True',scores[index],freeze,
                           r['scorable'] and r['context']==context and context!='transition')
            new={k:v for k,v in r.items() if k not in ['advanced_index','history_ready']}
            new.update(v4_score=float(scores[index]),v4_flag=bool(flags[index]),v4_route=routes[index],v4_threshold=float(alerts[index]),
                freeze_threshold=float(freeze),trusted_ready=ref['ready'],trusted_center_bpm=ref['center_bpm'],trusted_scale_bpm=ref['scale_bpm'],
                accepted_bins=ref['accepted_bins'],update_status=ref['update_status'],pending_bins=ref['pending_bins'],
                history_ready=False,feature_index=-1)
            if r['scorable'] and r['history_ready'] and ref['ready'] and r['context']==context:
                vector=renormalize_v4(data['personal_compact'][r['advanced_index']],float(r['anchor_bpm']),float(r['recent_scale_bpm']),ref['center_bpm'],ref['scale_bpm'])
                new.update(history_ready=True,feature_index=len(matrix));matrix.append(vector)
            output.append(new)
        stats[source]=dict(state.stats)
    folder=OUT/'splits'/split;folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'features.npz',X=np.array(matrix).reshape(-1,8),feature_names=np.array(FEATURES))
    write_csv(folder/'metadata.csv',list(output[0]),output)
    result=dict(attempted=len(output),scorable=sum(r['scorable'] for r in output),trusted_feature_rows=len(matrix),
        by_context=dict(Counter(r['context'] for r in output if r['history_ready'])),
        update_status=dict(Counter(r['update_status'] for r in output)),recording_state_stats=stats)
    print('Prepared V6',split,{k:v for k,v in result.items() if k!='recording_state_stats'},flush=True)
    return result


def prepare_normal():
    initialize();thresholds=freeze_thresholds()['thresholds']
    if (OUT/'preparation.json').exists():
        cached=json.loads((OUT/'preparation.json').read_text())
        if cached.get('config')==CONFIG:return cached
    report=dict(complete=False,config=CONFIG,splits={})
    for split in ['train','val','test']:report['splits'][split]=enrich_normal(split,thresholds)
    report['complete']=True;(OUT/'preparation.json').write_text(json.dumps(report,indent=2));return report


def prepare_tilt():
    """Replay regular observations once; exact diagnostic probes use immutable snapshots."""
    initialize();thresholds=freeze_thresholds()['thresholds']
    guard=joblib.load(V4/'models/isolation_forest.joblib')
    native=tilt_v4(guard['fallback']['population_priors'])
    bins=defaultdict(dict)
    for r in read_csv(ROOT/'data/processed/iforest_v2_experiment/tilt_bins.csv'):bins[r['source_file']][float(r['end_seconds'])]=r
    result=[];snapshots=defaultdict(list);state_stats={}
    for exact_mode,data in [(False,native[0]),(True,native[1])]:
        scores,flags,routes,alerts=route_score(guard,data['base'],data['advanced']['personal_compact'],data['rows'])
        states={};rows=[];matrix=[]
        for index,original in enumerate(data['rows']):
            r=dict(original);end=float(r['end_seconds']);source=r['source_file']
            freeze=threshold_for(thresholds,routes[index],r['context'])
            if not exact_mode:
                state=states.setdefault(source,TrustedReference());observed=bins[source][end]
                ref=state.step(end,'low',float(observed['rate_bpm']),observed['valid']=='True',scores[index],freeze,r['scorable'])
                snapshots[source].append((end,dict(ref)));state_stats[source]=dict(state.stats)
                snapshot_end=end
            else:
                times=[p[0] for p in snapshots[source]]
                position=bisect_right(times,end)-1
                ref=snapshots[source][position][1] if position>=0 else dict(ready=False,center_bpm=np.nan,scale_bpm=np.nan,accepted_bins=0,pending_bins=0,update_status='no_previous_grid_state')
                snapshot_end=snapshots[source][position][0] if position>=0 else np.nan
            r.update(v4_score=float(scores[index]),v4_flag=bool(flags[index]),v4_route=routes[index],v4_threshold=float(alerts[index]),freeze_threshold=float(freeze),
                trusted_ready=ref['ready'],trusted_center_bpm=ref['center_bpm'],trusted_scale_bpm=ref['scale_bpm'],accepted_bins=ref['accepted_bins'],
                update_status=ref['update_status'],pending_bins=ref['pending_bins'],feature_index=-1)
            r['trusted_snapshot_seconds']=snapshot_end
            native_ready=r['history_ready'];r['history_ready']=False
            if r['scorable'] and native_ready and ref['ready']:
                vector=renormalize_v4(data['advanced']['personal_compact'][r['advanced_index']],float(r['recent_anchor_bpm']),float(r['recent_scale_bpm']),ref['center_bpm'],ref['scale_bpm'])
                r.update(history_ready=True,feature_index=len(matrix));matrix.append(vector)
            rows.append(r)
        result.append(dict(rows=rows,X=np.array(matrix).reshape(-1,8)))
    for name,data in zip(['stream','hr_exact'],result):
        np.savez_compressed(OUT/f'tilt_{name}_features.npz',X=data['X'],feature_names=np.array(FEATURES))
        write_csv(OUT/f'tilt_{name}_metadata.csv',list(data['rows'][0]),data['rows'])
    (OUT/'tilt_preparation.json').write_text(json.dumps(dict(complete=True,recording_state_stats=state_stats),indent=2))
    return result


if __name__=='__main__':prepare_normal()
