"""Normal-only fixed V4 architecture with audited V5 window-quality handling."""

from collections import defaultdict
import hashlib
import json

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from audit_ppg_v5 import OUT, V4, V3
from create_ppg_samples import ROOT, write_csv
from prepare_personalized import read_csv
from experiment_iforest_v2 import balanced_weights, tilt_features
from train_personal_v4 import route_score, tilt_metrics, load_split as load_v4
from personal_features_v4 import NAMES, CONFIG, arrays_from_rows
from window_features_v5 import POLICY, acceptable, compact_observed, personal_observed

TILT=ROOT/'data/processed/iforest_v2_experiment'


def load_split(split):
    with np.load(OUT/'splits'/split/'features.npz') as d:data={k:d[k] for k in d.files}
    rows=read_csv(OUT/'splits'/split/'metadata.csv')
    for r in rows:
        for key in ['scorable','history_ready']:r[key]=r[key]=='True'
        for key in ['vector_index','advanced_index','observed_current_bins']:r[key]=int(r[key])
    return data,rows


def train():
    audit=json.loads((OUT/'window_audit.json').read_text())
    if audit['selected_policy']!='observed5_latest2':raise ValueError('Partial windows did not pass the locked validation criteria')
    train,tm=load_split('train');val,vm=load_split('val')
    def fit_model(matrix,meta,ids,samples):
        forest=IsolationForest(n_estimators=128,max_samples=min(samples,len(ids)),random_state=42,n_jobs=-1)
        forest.fit(matrix[ids],sample_weight=balanced_weights(meta))
        return forest
    models={};thresholds={};support={}
    for context in sorted({r['context'] for r in tm if r['history_ready']}):
        meta=[r for r in tm if r['context']==context and r['history_ready']]
        calibration=[r for r in vm if r['context']==context and r['history_ready']]
        support[context]=dict(train=len(meta),validation=len(calibration))
        if len(meta)<128 or len(calibration)<30:continue
        forest=fit_model(train['personal_compact'],meta,[r['advanced_index'] for r in meta],256)
        models[context]=forest
        thresholds[context]=float(np.quantile(-forest.score_samples(val['personal_compact'][[r['advanced_index'] for r in calibration]]),.99,method='higher'))
    # Refit fallback on normal observations, keeping its original 11-feature architecture.
    fallback=dict(models={},thresholds={},population_priors=json.loads((V3/'population_priors.json').read_text()))
    train_good=[r for r in tm if r['scorable']];val_good=[r for r in vm if r['scorable']]
    for context in ['pooled']+sorted({r['context'] for r in train_good}):
        meta=[r for r in train_good if context=='pooled' or r['context']==context]
        cv=[r for r in val_good if context=='pooled' or r['context']==context]
        if context!='pooled' and (len(meta)<128 or len(cv)<30):continue
        forest=fit_model(train['base'],meta,[r['vector_index'] for r in meta],128)
        fallback['models'][context]=forest
        fallback['thresholds'][context]=float(np.quantile(-forest.score_samples(val['base'][[r['vector_index'] for r in cv]]),.99,method='higher'))
    for context in sorted({r['context'] for r in val_good}):
        cv=[r for r in val_good if r['context']==context]
        if context not in fallback['thresholds'] and len(cv)>=30:
            fallback['thresholds'][context]=float(np.quantile(-fallback['models']['pooled'].score_samples(val['base'][[r['vector_index'] for r in cv]]),.99,method='higher'))
    model=dict(schema_version=5,family='personal_compact',features=list(NAMES['personal_compact']),
        models=models,thresholds=thresholds,fallback=fallback,support=support,history_config=CONFIG,
        window_policy=POLICY,cleaner=json.loads((OUT/'cleaner_selection.json').read_text())['selected'],
        status='experimental_retrospective_not_deployed',window_seconds=30,stride_seconds=5,
        baseline_v4_sha256=hashlib.sha256((V4/'models/isolation_forest.joblib').read_bytes()).hexdigest(),
        data_fingerprints={f'{s}/{f}':hashlib.sha256((OUT/'splits'/s/f).read_bytes()).hexdigest()
                           for s in ['train','val','test'] for f in ['features.npz','metadata.csv']},
        protocol_sha256={f:hashlib.sha256((OUT/f).read_bytes()).hexdigest() for f in ['protocol.json','window_protocol.json','window_audit.json','cleaner_selection.json']})
    (OUT/'models').mkdir(exist_ok=True);joblib.dump(model,OUT/'models/isolation_forest.joblib')
    dest=ROOT/'model/artifacts/v5';dest.mkdir(parents=True,exist_ok=True);joblib.dump(model,dest/'isolation_forest.joblib')
    return model


def normal_metrics(model,split,save=False):
    data,rows=load_split(split)
    scores,flags,routes,thresholds=route_score(model,data['base'],data['personal_compact'],rows)
    usable=np.isfinite(scores);scorable=int(sum(usable))
    result=dict(attempted=len(rows),scorable=scorable,coverage=scorable/len(rows),flagged=int(sum(flags)),
        flag_fraction_scorable=float(sum(flags)/scorable),personal_history=int(sum(routes=='personal_history')),
        fallback=int(sum(routes=='v3_fallback')),by_context={},by_dataset={},by_observed_bins={})
    for key,target in [('context','by_context'),('dataset','by_dataset'),('observed_current_bins','by_observed_bins')]:
        for value in sorted({r[key] for r in rows}):
            ids=np.array([r[key]==value for r in rows])
            result[target][str(value)]=dict(attempted=int(sum(ids)),scorable=int(sum(usable&ids)),flagged=int(sum(flags&ids)))
    if save:
        scored=[dict(r,score=float(scores[i]),flagged=bool(flags[i]),route=routes[i],threshold=float(thresholds[i])) for i,r in enumerate(rows)]
        write_csv(OUT/f'normal_{split}_scores.csv',list(scored[0]),scored)
    return result


def tilt_data(priors):
    streams,exact=tilt_features(30,priors)
    exact=[r for r in exact if 'heart rate' in r['candidate_signals']]
    groups=defaultdict(list)
    for r in read_csv(TILT/'tilt_bins.csv'):groups[r['source_file']].append(r)
    histories={s:arrays_from_rows(rows) for s,rows in groups.items()}
    probes={(r['sample_file'],int(r['lead_seconds'])):r for r in read_csv(TILT/'tilt_probes.csv')}
    output=[]
    for exact_mode,rows in [(False,streams),(True,exact)]:
        meta=[];base=[];advanced=[]
        for original in rows:
            r={k:v for k,v in original.items() if k!='vector'}
            end=r['end_seconds'];arrays=histories[r['source_file']]
            if exact_mode:
                probe=probes[r['sample_file'],r['lead_seconds']]
                rates=np.array(json.loads(probe['rates']))[-6:];valid=np.array(json.loads(probe['valid_bins']))[-6:]
            else:
                mask=(arrays[0]>end-30)&(arrays[0]<=end)
                rates=arrays[1][mask];valid=arrays[2][mask]
            r.update(scorable=acceptable(rates,valid),vector_index=-1,history_ready=False,advanced_index=-1,
                recent_anchor_bpm=np.nan,recent_scale_bpm=np.nan,history_bins=0,history_reason='current_signal_unknown',
                observed_current_bins=int(sum(valid)))
            if r['scorable']:
                r['vector_index']=len(base);base.append(compact_observed(rates,valid,r['baseline_bpm'],r['scale_bpm']))
                vector,ref=personal_observed(arrays,end,rates,valid,'low')
                r.update(recent_anchor_bpm=ref['anchor_bpm'],recent_scale_bpm=ref['scale_bpm'],history_bins=ref['history_bins'],history_reason=ref['reason'])
                if vector is not None:
                    r.update(history_ready=True,advanced_index=len(advanced));advanced.append(vector)
            meta.append(r)
        output.append(dict(rows=meta,base=np.array(base).reshape(-1,11),advanced={'personal_compact':np.array(advanced).reshape(-1,8)}))
    return output


def development(model=None):
    model=model or joblib.load(OUT/'models/isolation_forest.joblib')
    v4=json.loads((V4/'report.json').read_text());cached=tilt_data(model['fallback']['population_priors'])
    metrics,_=tilt_metrics(model,cached,set(v4['protocol']['development_sources']))
    normal=normal_metrics(model,'val')
    result=dict(normal_validation=normal,development=metrics,
        constraints_met=bool(normal['flag_fraction_scorable']<=.01 and metrics['class0']['flagged']<=v4['development']['class0']['flagged']),
        status='Fixed normal-only configuration evaluated; no tuning using development or reserved results')
    (OUT/'development.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
    return result,cached


def test(model=None,cached=None):
    if not (OUT/'development.json').exists():raise ValueError('Lock development results before test scoring')
    model=model or joblib.load(OUT/'models/isolation_forest.joblib')
    cached=cached or tilt_data(model['fallback']['population_priors'])
    old=json.loads((V4/'report.json').read_text());dev=json.loads((OUT/'development.json').read_text())
    expected=json.loads((OUT/'protocol.json').read_text())['baseline_sha256']
    assert hashlib.sha256((V4/'models/isolation_forest.joblib').read_bytes()).hexdigest()==expected
    report=dict(complete=True,normal_validation=dev['normal_validation'],normal_test=normal_metrics(model,'test',True),
        development=dev['development'],constraints_met=dev['constraints_met'],baseline_v4={k:old[k] for k in ['normal_validation','normal_test','development','reserved']},
        preparation=json.loads((OUT/'preparation.json').read_text()),window_audit=json.loads((OUT/'window_audit.json').read_text()),
        cleaner_selection=json.loads((OUT/'cleaner_selection.json').read_text()),model_sha256=hashlib.sha256((OUT/'models/isolation_forest.joblib').read_bytes()).hexdigest())
    for partition,sources in [('reserved',old['protocol']['final_sources']),('all_retrospective',old['protocol']['development_sources']+old['protocol']['final_sources'])]:
        metrics,rows=tilt_metrics(model,cached,set(sources));report[partition]=metrics
        if partition=='all_retrospective':
            for name,values in zip(['tilt_stream.csv','tilt_hr_exact.csv','tilt_class0.csv'],rows):write_csv(OUT/name,list(values[0]),values)
    # Compare normal flags on exactly the original V4 scorable window IDs.
    v4data,v4rows=load_v4('test');v4model=joblib.load(V4/'models/isolation_forest.joblib')
    _,oldflags,_,_=route_score(v4model,v4data['base'],v4data['personal_compact'],v4rows)
    baseline={(r['source_file'],float(r['end_seconds'])):bool(oldflags[i]) for i,r in enumerate(v4rows) if r['scorable']}
    scores=read_csv(OUT/'normal_test_scores.csv')
    common=[r for r in scores if r['scorable']=='True' and (r['source_file'],float(r['end_seconds'])) in baseline]
    added=[r for r in scores if r['scorable']=='True' and (r['source_file'],float(r['end_seconds'])) not in baseline]
    report['normal_common']=dict(scorable=len(common),v4_flags=sum(baseline[r['source_file'],float(r['end_seconds'])] for r in common),v5_flags=sum(r['flagged']=='True' for r in common))
    report['normal_added']=dict(scorable=len(added),v5_flags=sum(r['flagged']=='True' for r in added))
    report['limitations']=['Retrospective previously examined tilt recordings; candidate labels, not confirmed faint onsets',
        'Pulse accuracy checked on estimated two-detector ECG references, not manual annotations; only WildPPG has this audit',
        'PPG quality gate retained after alternative extractors failed validation; partial windows use five real bins, no imputation',
        'Coverage remains limited; an unknown window is never normal; the baseline history can absorb sustained changes',
        'ECG tilt replay assumes low movement; no deployment or frontend change']
    (OUT/'report.json').write_text(json.dumps(report,indent=2));return report


if __name__=='__main__':
    model=train();_,cached=development(model);r=test(model,cached)
    print(json.dumps(dict(normal_test=r['normal_test'],reserved=r['reserved'],normal_common=r['normal_common'],normal_added=r['normal_added']),indent=2))
