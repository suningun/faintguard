"""Fit fixed eight-feature forests and compare trusted-reference replay with V4."""

import hashlib
import json

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from create_ppg_samples import ROOT,write_csv
from prepare_personalized import read_csv
from prepare_trusted_v6 import OUT,V4,initialize,prepare_normal,prepare_tilt,freeze_thresholds
from trusted_reference_v6 import CONFIG,FEATURES
from experiment_iforest_v2 import balanced_weights


def load_split(split):
    with np.load(OUT/'splits'/split/'features.npz') as d:X=d['X']
    rows=read_csv(OUT/'splits'/split/'metadata.csv')
    return dict(X=X,rows=typed(rows))


def typed(rows):
    for r in rows:
        for key in ['scorable','history_ready','trusted_ready','v4_flag']:
            r[key]=r[key] is True or r[key]=='True'
        for key in ['feature_index','accepted_bins','pending_bins']:
            r[key]=int(r[key])
        for key in ['end_seconds','v4_score','v4_threshold','freeze_threshold','trusted_center_bpm','trusted_scale_bpm']:
            r[key]=float(r[key])
        for key in ['lead_seconds']:
            if key in r:r[key]=int(r[key])
        if 'candidate_seconds' in r:r['candidate_seconds']=float(r['candidate_seconds'])
    return rows


def train():
    protocol=initialize();prepare_normal();train=load_split('train');val=load_split('val')
    models={};thresholds={};support={}
    for context in sorted({r['context'] for r in train['rows'] if r['history_ready']}):
        meta=[r for r in train['rows'] if r['context']==context and r['history_ready']]
        cv=[r for r in val['rows'] if r['context']==context and r['history_ready']]
        support[context]=dict(train=len(meta),validation=len(cv),train_people=len({r['participant_key'] for r in meta}),validation_people=len({r['participant_key'] for r in cv}))
        if len(meta)<protocol['training']['minimum_context_train'] or len(cv)<protocol['training']['minimum_context_validation']:continue
        forest=IsolationForest(n_estimators=128,max_samples=min(256,len(meta)),random_state=42,n_jobs=-1)
        forest.fit(train['X'][[r['feature_index'] for r in meta]],sample_weight=balanced_weights(meta))
        models[context]=forest
        threshold=float(np.quantile(-forest.score_samples(val['X'][[r['feature_index'] for r in cv]]),CONFIG['alert_quantile'],method='higher'))
        thresholds[context]=threshold
    if not models:raise ValueError('Insufficient trusted train/validation support; do not silently replace V4')
    model=dict(schema_version=6,features=list(FEATURES),models=models,thresholds=thresholds,support=support,
        guardian=joblib.load(V4/'models/isolation_forest.joblib'),guard_thresholds=freeze_thresholds(),
        trusted_reference_config=CONFIG,window_seconds=30,stride_seconds=5,
        status='experimental_retrospective_not_deployed',protocol=protocol,
        baseline_v4_sha256=protocol['baseline_v4_sha256'],
        protocol_sha256=hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest(),
        data_fingerprints={f'{s}/{f}':hashlib.sha256((OUT/'splits'/s/f).read_bytes()).hexdigest()
                           for s in ['train','val','test'] for f in ['features.npz','metadata.csv']})
    (OUT/'models').mkdir(exist_ok=True);joblib.dump(model,OUT/'models/isolation_forest.joblib')
    dest=ROOT/'model/artifacts/v6';dest.mkdir(parents=True,exist_ok=True);joblib.dump(model,dest/'isolation_forest.joblib')
    return model


def score(model,data):
    rows=data['rows'];scores=np.array([r['v4_score'] for r in rows],float)
    flags=np.array([r['v4_flag'] for r in rows],bool)
    thresholds=np.array([r['v4_threshold'] for r in rows],float)
    routes=np.array(['v4_fallback' if r['scorable'] else 'unknown' for r in rows],object)
    for context in model['models']:
        ids=[i for i,r in enumerate(rows) if r['scorable'] and r['history_ready'] and r['context']==context]
        if not ids:continue
        X=data['X'][[rows[i]['feature_index'] for i in ids]]
        scores[ids]=-model['models'][context].score_samples(X)
        thresholds[ids]=model['thresholds'][context]
        flags[ids]=scores[ids]>thresholds[ids];routes[ids]='trusted_reference'
    return [dict(r,score=float(scores[i]),flagged=bool(flags[i]),threshold=float(thresholds[i]),route=routes[i]) for i,r in enumerate(rows)]


def normal_metrics(model,split,save=False):
    rows=score(model,load_split(split));good=[r for r in rows if r['scorable']]
    result=dict(attempted=len(rows),scorable=len(good),coverage=len(good)/len(rows),flagged=sum(r['flagged'] for r in good),
        flag_fraction_scorable=sum(r['flagged'] for r in good)/len(good),trusted_reference=sum(r['route']=='trusted_reference' for r in rows),
        v4_fallback=sum(r['route']=='v4_fallback' for r in rows),by_context={})
    for context in sorted({r['context'] for r in rows}):
        selected=[r for r in rows if r['context']==context];usable=[r for r in selected if r['scorable']]
        result['by_context'][context]=dict(attempted=len(selected),scorable=len(usable),flagged=sum(r['flagged'] for r in usable),trusted_reference=sum(r['route']=='trusted_reference' for r in usable))
    trusted=[r for r in rows if r['route']=='trusted_reference']
    result['changed_route_comparison']=dict(windows=len(trusted),v4_flags=sum(r['v4_flag'] for r in trusted),v6_flags=sum(r['flagged'] for r in trusted))
    previous=None;streak=0;episodes=0
    for r in rows:
        key=(r['source_file'],r['end_seconds'])
        if previous is None or key[0]!=previous[0] or abs(key[1]-previous[1]-5)>1e-5:streak=0
        streak=streak+1 if r['flagged'] else 0;episodes+=int(streak==3);previous=key
    result['three_consecutive_flag_episodes']=episodes
    if save:write_csv(OUT/f'normal_{split}_scores.csv',list(rows[0]),rows)
    return result


def load_tilt():
    if not (OUT/'tilt_preparation.json').exists():return prepare_tilt()
    if 'trusted_snapshot_seconds' not in read_csv(OUT/'tilt_hr_exact_metadata.csv')[0]:return prepare_tilt()
    data=[]
    for name in ['stream','hr_exact']:
        with np.load(OUT/f'tilt_{name}_features.npz') as d:X=d['X']
        rows=typed(read_csv(OUT/f'tilt_{name}_metadata.csv'));data.append(dict(X=X,rows=rows))
    return data


def tilt_metrics(model,cached,sources):
    scored=[]
    for data in cached:
        subset=dict(X=data['X'],rows=[r for r in data['rows'] if r['source_file'] in sources])
        scored.append(score(model,subset))
    stream,exact=scored;lookup={(r['source_file'],r['end_seconds']):r for r in stream}
    negatives=[]
    for r in read_csv(ROOT.parent/'faint_alert/data/tilt_data_classes/manifest.csv'):
        if r['class']!='0' or r['source_recording'] not in sources:continue
        point=lookup.get((r['source_recording'],float(r['end_seconds_exclusive'])))
        if point:negatives.append(dict(point,sample_file=r['sample_file']))
    result=dict(exact={},class0=dict(total=len(negatives),scorable=sum(r['scorable'] for r in negatives),
        flagged=sum(r['flagged'] for r in negatives),trusted_reference=sum(r['route']=='trusted_reference' for r in negatives)))
    for lead in [10,5]:
        selected=[r for r in exact if r['lead_seconds']==lead]
        result['exact'][str(lead)]=dict(total=len(selected),scorable=sum(r['scorable'] for r in selected),
            flagged=sum(r['flagged'] for r in selected),trusted_reference=sum(r['route']=='trusted_reference' for r in selected))
    by_source={}
    for r in stream:by_source.setdefault(r['source_file'],[]).append(r)
    result['events_with_any_flag_last30']=0;result['events_with_3flags_last30']=0
    for rows in by_source.values():
        streak=0
        for r in rows:streak=streak+1 if r['flagged'] else 0;r['persistent_flag']=streak>=3
    for r in exact:
        if r['lead_seconds']!=5:continue
        recent=[p for p in by_source[r['source_file']] if r['candidate_seconds']-30<=p['end_seconds']<r['candidate_seconds']]
        result['events_with_any_flag_last30']+=int(any(p['flagged'] for p in recent))
        result['events_with_3flags_last30']+=int(any(p['persistent_flag'] for p in recent))
    return result,(stream,exact,negatives)


def development(model=None,cached=None):
    model=model or joblib.load(OUT/'models/isolation_forest.joblib');cached=cached or load_tilt()
    protocol=initialize();normal=normal_metrics(model,'val')
    tilt,_=tilt_metrics(model,cached,set(protocol['development_sources']))
    old=json.loads((V4/'report.json').read_text())
    result=dict(normal_validation=normal,development=tilt,
        normal_flag_budget_met=normal['flag_fraction_scorable']<=.01,
        development_class0_no_worse=tilt['class0']['flagged']<=old['development']['class0']['flagged'],
        no_parameter_selection='Single declared configuration; no changes made after development scoring')
    (OUT/'development.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
    return result,cached


def test(model=None,cached=None):
    if not (OUT/'development.json').exists():raise ValueError('Run and record development evaluation before reserved scoring')
    model=model or joblib.load(OUT/'models/isolation_forest.joblib');cached=cached or load_tilt()
    protocol=initialize();old=json.loads((V4/'report.json').read_text())
    assert hashlib.sha256((V4/'models/isolation_forest.joblib').read_bytes()).hexdigest()==protocol['baseline_v4_sha256']
    dev=json.loads((OUT/'development.json').read_text())
    result=dict(complete=True,protocol=protocol,guard_thresholds=freeze_thresholds(),
        normal_validation=dev['normal_validation'],development=dev['development'],
        normal_test=normal_metrics(model,'test',True),model_support=model['support'],
        baseline_v4={key:old[key] for key in ['normal_test','normal_validation','development','reserved']},
        preparation=json.loads((OUT/'preparation.json').read_text()),
        model_sha256=hashlib.sha256((OUT/'models/isolation_forest.joblib').read_bytes()).hexdigest())
    for name,sources in [('reserved',protocol['final_sources']),('all_retrospective',protocol['development_sources']+protocol['final_sources'])]:
        metrics,rows=tilt_metrics(model,cached,set(sources));result[name]=metrics
        if name=='all_retrospective':
            for file,values in zip(['tilt_stream.csv','tilt_hr_exact.csv','tilt_class0.csv'],rows):write_csv(OUT/file,list(values[0]),values)
    result['limitations']=['Frozen V4 guardian controls updates; the newly fitted V6 head does not feed back into the updater. This prevents circular preparation but a V6-only alert is not itself an extra freeze trigger.',
        'Guard misses and gradual physiological drift can still contaminate the reference; no health guarantee',
        'Trusted-head training/calibration support is limited; frozen V4 fallback dominates many normal windows',
        'Same V4 strict PPG quality; baseline protection does not improve acquisition coverage',
        'Retrospective ECG tilt candidate labels, low motion assumed, pressure-only positives excluded, not clinical validation',
        'Python reference/replay implemented; embedded C/C++ export and firmware integration not performed']
    (OUT/'report.json').write_text(json.dumps(result,indent=2));return result


if __name__=='__main__':
    bundle=train();_,cached=development(bundle);report=test(bundle,cached)
    print(json.dumps({k:report[k] for k in ['normal_test','reserved','model_support']},indent=2))
