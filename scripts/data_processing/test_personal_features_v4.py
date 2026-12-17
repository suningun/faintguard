import hashlib
import json
import unittest

import numpy as np

from personal_features_v4 import NAMES, current_window, history_features
from prepare_personal_v4 import OUT, V3
from train_personal_v4 import load_split, route_score


class ConstantForest:
    def __init__(self, score): self.score = score
    def score_samples(self, X): return np.full(len(X), -self.score)


class PersonalFeaturesTests(unittest.TestCase):
    def setUp(self):
        self.times = np.arange(5., 405., 5.)
        self.rates = np.full(len(self.times), 80.)
        self.valid = np.ones(len(self.times), bool)
        self.context = np.full(len(self.times), 'low', dtype=object)
        self.current = np.array([70., 68., 66., 64., 62., 60.])

    def features(self, end=330.):
        return history_features(self.times, self.rates, self.valid, self.context, end, self.current, 'low')

    def test_anchor_excludes_current_future_and_old_history(self):
        expected, reference = self.features()
        self.rates[(self.times > 300) | (self.times < 30)] = 999.
        result, after = self.features()
        self.assertEqual(reference, after)
        for name in NAMES: np.testing.assert_array_equal(expected[name], result[name])

    def test_exact_lags_and_normalization(self):
        self.rates[(self.times > 260) & (self.times <= 270)] = 90.
        self.rates[(self.times > 200) & (self.times <= 210)] = 100.
        vectors, ref = self.features()
        self.assertEqual(ref['anchor_bpm'], 80.)
        self.assertEqual(ref['scale_bpm'], 2.)
        np.testing.assert_allclose(vectors['personal_compact'][-4:], [-14.5, -19.5, 29/90, .39])
        self.assertEqual(vectors['personal_compact'][0], -9.5)
        self.assertEqual(ref['lag60_bins'], 2)

    def test_context_and_quality_constrain_anchor(self):
        self.context[:] = 'high'
        self.context[(self.times >= 30) & (self.times < 85)] = 'low'
        self.assertEqual(self.features()[1]['reason'], 'insufficient_personal_history')
        self.context[:] = 'low'
        self.valid[(self.times > 260) & (self.times <= 270)] = False
        self.assertIsNone(self.features()[0])
        self.assertEqual(self.features()[1]['reason'], 'insufficient_60s_context')

    def test_lag120_support_required_and_non_grid_probe_is_causal(self):
        self.valid[(self.times > 200) & (self.times <= 210)] = False
        self.assertEqual(self.features()[1]['reason'], 'insufficient_120s_context')
        self.valid[:] = True
        vectors, ref = self.features(332.4)
        self.assertEqual(ref['lag120_bins'], 2)
        self.rates[self.times > 302.4] = 999.
        changed, _ = self.features(332.4)
        np.testing.assert_array_equal(vectors['personal_compact'], changed['personal_compact'])

    def test_invalid_current_and_missing_bins_stay_unknown(self):
        arrays = (self.times, self.rates, self.valid, self.context)
        self.assertEqual(len(current_window(arrays, 330.)), 6)
        self.valid[self.times == 315] = False
        self.assertIsNone(current_window(arrays, 330.))
        with self.assertRaises(ValueError):
            history_features(*arrays, 330., [70, 70, 70, 70, 70, np.nan], 'low')

    def test_routing_preserves_unknown_and_falls_back_without_supported_history(self):
        fallback = dict(models={'pooled': ConstantForest(.4)}, thresholds={'pooled': .5})
        model = dict(models={'low': ConstantForest(.8)}, thresholds={'low': .7}, fallback=fallback)
        rows = [dict(context=c, scorable=s, history_ready=h, vector_index=i, advanced_index=0)
                for i, (c, s, h) in enumerate([('low', True, True), ('low', True, False),
                                              ('moderate', True, True), ('low', False, False)])]
        scores, flags, routes, _ = route_score(model, np.zeros((4, 11)), np.zeros((1, 8)), rows)
        self.assertEqual(list(routes), ['personal_history', 'v3_fallback', 'v3_fallback', 'unknown'])
        self.assertEqual(list(flags), [True, False, False, False])
        self.assertTrue(np.isnan(scores[-1]))


@unittest.skipUnless((OUT/'report.json').exists(), 'Prepared experiment required')
class PersonalPreparedDataTests(unittest.TestCase):
    def test_saved_model_matches_report_copy_and_prepared_data(self):
        import joblib
        from create_ppg_samples import ROOT
        report = json.loads((OUT/'report.json').read_text())
        saved = OUT/'models/isolation_forest.joblib'
        digest = hashlib.sha256(saved.read_bytes()).hexdigest()
        self.assertEqual(digest, report['model_sha256'])
        self.assertEqual(digest, hashlib.sha256((ROOT/'model/artifacts/v4/isolation_forest.joblib').read_bytes()).hexdigest())
        bundle = joblib.load(saved)
        self.assertEqual(bundle['features'], list(NAMES['personal_compact']))
        self.assertEqual(set(bundle['models']), {'low'})
        for path, expected in bundle['data_fingerprints'].items():
            self.assertEqual(hashlib.sha256((OUT/'splits'/path).read_bytes()).hexdigest(), expected)

    def test_splits_remain_disjoint_and_base_vectors_identical(self):
        people = []
        for split in ['train', 'val', 'test']:
            data, rows = load_split(split)
            with np.load(V3/'splits/ppg_cleaned'/split/'features.npz') as original:
                np.testing.assert_array_equal(data['base'], original['X'])
            for name in NAMES:
                self.assertEqual(data[name].shape[1], len(NAMES[name]))
                self.assertTrue(np.isfinite(data[name]).all())
            people.append({r['participant_key'] for r in rows})
        self.assertFalse(people[0] & people[1] or people[0] & people[2] or people[1] & people[2])

    def test_baseline_and_evaluation_scope_preserved(self):
        from prepare_personalized import read_csv
        report = json.loads((OUT/'report.json').read_text())
        self.assertEqual(hashlib.sha256((V3/'models/ppg_cleaned.joblib').read_bytes()).hexdigest(),
                         report['protocol']['baseline_model_sha256'])
        exact = read_csv(OUT/'tilt_hr_exact.csv')
        self.assertEqual(len(exact), 48)
        self.assertTrue(all('heart rate' in r['candidate_signals'] for r in exact))
        self.assertTrue(any('pressure' in r['candidate_signals'] for r in exact))
        for partition in ['development', 'reserved']:
            for group in ['class0']:
                self.assertEqual(report[partition][group]['total'], report['baseline_'+partition][group]['total'])
                self.assertEqual(report[partition][group]['scorable'], report['baseline_'+partition][group]['scorable'])
        self.assertEqual(report['normal_test']['scorable'], report['baseline_normal_test']['scorable'])


if __name__ == '__main__': unittest.main()
