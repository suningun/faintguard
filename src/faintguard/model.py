"""Normal-only fitting, validation calibration and fixed-model anomaly scoring."""

from collections import Counter, defaultdict
import hashlib
import json

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from .data import ROOT, DATA, OUTPUTS, configuration, load_split, verify_inputs, write_csv
from .features import FEATURES

REFERENCE_MODEL = ROOT / 'model/artifacts/isolation_forest.joblib'
TRAINED_MODEL = ROOT / 'model/artifacts/trained.joblib'


def load_model(path=None):
    """Load only trusted repository artifacts; joblib is a Python pickle format."""
    if path is None:
        path = TRAINED_MODEL if TRAINED_MODEL.exists() else REFERENCE_MODEL
    return joblib.load(path)


def balanced_weights(rows):
    counts = Counter(r['participant_key'] for r in rows)
    people = defaultdict(set)
    for row in rows:
        people[row['dataset']].add(row['participant_key'])
    weights = np.array([1/(counts[r['participant_key']]*len(people[r['dataset']])) for r in rows])
    return weights/weights.mean()


def train(save=True):
    verify_inputs()
    settings = configuration()['training']
    training, validation = load_split('train'), load_split('val')
    model = load_model(REFERENCE_MODEL)
    models, thresholds, support = {}, {}, {}
    for context in sorted({r['context'] for r in training['rows'] if r['history_ready']}):
        tr = [r for r in training['rows'] if r['context'] == context and r['history_ready']]
        va = [r for r in validation['rows'] if r['context'] == context and r['history_ready']]
        support[context] = dict(train=len(tr), validation=len(va))
        if len(tr) < settings['minimum_context_train'] or len(va) < settings['minimum_context_validation']:
            continue
        forest = IsolationForest(n_estimators=settings['n_estimators'],
            max_samples=min(settings['max_samples'], len(tr)), random_state=settings['random_state'], n_jobs=-1)
        forest.fit(training['personal'][[r['advanced_index'] for r in tr]], sample_weight=balanced_weights(tr))
        models[context] = forest
        scores = -forest.score_samples(validation['personal'][[r['advanced_index'] for r in va]])
        thresholds[context] = float(np.quantile(scores, settings['validation_quantile'], method='higher'))
    if not models:
        raise ValueError('No context has sufficient training/validation history')
    model.update(models=models, thresholds=thresholds, support=support, features=list(FEATURES),
                 training_settings=settings, data_manifest_sha256=hashlib.sha256((DATA / 'provenance.json').read_bytes()).hexdigest())
    if save:
        joblib.dump(model, TRAINED_MODEL, compress=3)
    return model


def score(model, data):
    rows = data['rows']
    scores = np.full(len(rows), np.nan); thresholds = np.full(len(rows), np.nan)
    flags = np.zeros(len(rows), bool); routes = np.full(len(rows), 'unknown', object)
    for context in sorted({r['context'] for r in rows if r['scorable']}):
        personal = [i for i, r in enumerate(rows) if r['scorable'] and r['context'] == context
                    and r['history_ready'] and context in model['models']]
        if personal:
            X = data['personal'][[rows[i]['advanced_index'] for i in personal]]
            scores[personal] = -model['models'][context].score_samples(X)
            thresholds[personal] = model['thresholds'][context]
            flags[personal] = scores[personal] > thresholds[personal]
            routes[personal] = 'personal_history'
        fallback = [i for i, r in enumerate(rows) if r['scorable'] and r['context'] == context and routes[i] == 'unknown']
        if fallback:
            bundle = model['fallback']
            key = context if context in bundle['models'] else 'pooled'
            X = data['base'][[rows[i]['vector_index'] for i in fallback]]
            scores[fallback] = -bundle['models'][key].score_samples(X)
            thresholds[fallback] = bundle['thresholds'].get(context, bundle['thresholds']['pooled'])
            flags[fallback] = scores[fallback] > thresholds[fallback]
            routes[fallback] = 'fallback'
    return [dict(r, score=float(scores[i]), threshold=float(thresholds[i]),
                 flagged=bool(flags[i]), route=routes[i]) for i, r in enumerate(rows)]


def normal_metrics(rows):
    good = [r for r in rows if np.isfinite(r['score'])]
    result = dict(attempted=len(rows), scorable=len(good), coverage=len(good)/len(rows),
        flagged=sum(r['flagged'] for r in good), flag_fraction_scorable=sum(r['flagged'] for r in good)/len(good),
        personal_history=sum(r['route'] == 'personal_history' for r in good),
        fallback=sum(r['route'] == 'fallback' for r in good))
    previous = None; streak = episodes = 0
    for row in rows:
        key = row['source_file'], row['end_seconds']
        if previous is None or key[0] != previous[0] or abs(key[1]-previous[1]-5) > 1e-5:
            streak = 0
        streak = streak+1 if row['flagged'] else 0
        episodes += int(streak == 3); previous = key
    result['three_consecutive_flag_episodes'] = episodes
    return result


def evaluate(model=None, save=True):
    from .tilt import prepare_tilt, tilt_metrics
    verify_inputs()
    model = model or load_model()
    config = configuration()
    normal = score(model, load_split('test'))
    cached = prepare_tilt(model['fallback']['population_priors'])
    dev, dev_rows = tilt_metrics(model, cached, set(config['development_sources']))
    reserved, final_rows = tilt_metrics(model, cached, set(config['final_sources']))
    result = dict(normal_validation=normal_metrics(score(model, load_split('val'))),
                  normal_test=normal_metrics(normal), development=dev, reserved=reserved,
                  support=model['support'], alert_policy='score > frozen validation threshold; no additional 30% gate')
    if save:
        OUTPUTS.mkdir(exist_ok=True)
        (OUTPUTS / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        write_csv(OUTPUTS / 'normal_test_scores.csv', normal)
        for name, groups in [('development', dev_rows), ('reserved', final_rows)]:
            for kind, values in zip(['stream', 'hr_probes', 'controls'], groups):
                write_csv(OUTPUTS / f'{name}_{kind}.csv', values)
    return result, dict(normal=normal, tilt=cached, reserved=final_rows, development=dev_rows)
