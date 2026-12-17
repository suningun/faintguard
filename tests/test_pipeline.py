"""Reproducibility, causality and routing checks for the published model."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from faintguard.data import DATA, configuration, load_split, read_csv, verify_inputs
from faintguard.features import FEATURES, arrays_from_rows, current_window, history_features
from faintguard.model import REFERENCE_MODEL, evaluate, load_model, score, train
from faintguard.tilt import prepare_tilt


class PreparedInputs(unittest.TestCase):
    def test_artifact_hashes(self):
        verify_inputs()

    def test_disjoint_people_and_indices(self):
        people = []
        for split in ['train', 'val', 'test']:
            data = load_split(split); rows = data['rows']
            people.append({r['participant_key'] for r in rows})
            self.assertEqual(list(data['feature_names']), list(FEATURES))
            self.assertEqual(data['personal'].shape[1], 8)
            self.assertEqual(data['base'].shape[1], 11)
            self.assertTrue(np.isfinite(data['personal']).all())
            self.assertTrue(np.isfinite(data['base']).all())
            self.assertEqual([r['vector_index'] for r in rows if r['scorable']], list(range(len(data['base']))))
            self.assertEqual([r['advanced_index'] for r in rows if r['history_ready']], list(range(len(data['personal']))))
            self.assertTrue(all(r['vector_index'] == -1 for r in rows if not r['scorable']))
        self.assertTrue(all(not people[i] & people[j] for i, j in [(0, 1), (0, 2), (1, 2)]))

    def test_tilt_membership(self):
        controls = read_csv(DATA / 'tilt/controls.csv.gz')
        self.assertEqual(len(controls), 3242)
        self.assertEqual(len({r['sample_file'] for r in controls}), 3242)
        probes = read_csv(DATA / 'tilt/hr_probes.csv.gz')
        self.assertEqual(len(probes), 48)
        self.assertTrue(all('heart rate' in r['candidate_signals'] for r in probes))
        self.assertFalse(configuration()['extra_drop_gate_enabled'])


class PersonalFeatures(unittest.TestCase):
    def setUp(self):
        self.example = json.loads((DATA / 'examples/feature_example.json').read_text())
        self.arrays = arrays_from_rows(read_csv(DATA / 'examples/pulse_history.csv.gz'))
        self.end = self.example['window_end']
        self.rates = current_window(self.arrays, self.end)

    def test_real_example_matches_saved_feature_values(self):
        vector, reference = history_features(*self.arrays, self.end, self.rates, 'low')
        np.testing.assert_allclose(vector, [self.example['features'][name] for name in FEATURES], atol=1e-12)
        self.assertAlmostEqual(reference['anchor_bpm'], self.example['reference']['anchor_bpm'])

    def test_current_and_future_never_enter_reference(self):
        vector, ref = history_features(*self.arrays, self.end, self.rates, 'low')
        times, values, valid, contexts = self.arrays
        changed = values.copy(); changed[times > self.end-30] = 200
        _, other = history_features(times, changed, valid, contexts, self.end, self.rates, 'low')
        self.assertEqual(ref, other)
        extended = (np.r_[times, self.end+5], np.r_[values, 200], np.r_[valid, True], np.concatenate([contexts, ['low']]))
        future, _ = history_features(*extended, self.end, self.rates, 'low')
        np.testing.assert_array_equal(vector, future)

    def test_missing_current_or_context_history(self):
        times, values, valid, contexts = self.arrays
        broken = valid.copy(); broken[np.flatnonzero(times <= self.end)[-1]] = False
        self.assertIsNone(current_window((times, values, broken, contexts), self.end))
        vector, _ = history_features(times, values, valid, np.full(len(times), 'high'), self.end, self.rates, 'low')
        self.assertIsNone(vector)

    def test_probe_reads_no_future_observation(self):
        priors = load_model(REFERENCE_MODEL)['fallback']['population_priors']
        bins = [dict(source_file='example', end_seconds=str(t), context='low', rate_bpm='70', valid='True')
                for t in range(5, 605, 5)]
        probe = dict(source_file='example', sample_file='example', end_seconds='497.5', lead_seconds='5',
            candidate_seconds='502.5', candidate_signals='heart rate',
            rates=json.dumps([70, 70, 70, 65, 60, 55]), valid_bins=json.dumps([True]*6))
        original = prepare_tilt(priors, bins, [probe])[1]
        modified = [dict(r, rate_bpm='180') if float(r['end_seconds']) > 497.5 else r for r in bins]
        changed = prepare_tilt(priors, modified, [probe])[1]
        np.testing.assert_array_equal(original['base'], changed['base'])
        np.testing.assert_array_equal(original['personal'], changed['personal'])


class ModelReproduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = load_model(REFERENCE_MODEL)
        cls.refit = train(save=False)
        cls.result, cls.scored = evaluate(cls.refit, save=False)

    def test_refit_keeps_forest_and_thresholds(self):
        self.assertEqual(self.refit['thresholds'], self.reference['thresholds'])
        self.assertEqual(self.refit['support'], self.reference['support'])
        for context, forest in self.refit['models'].items():
            for fitted, saved in zip(forest.estimators_, self.reference['models'][context].estimators_):
                for field in ['children_left', 'children_right', 'feature', 'threshold', 'n_node_samples']:
                    np.testing.assert_array_equal(getattr(fitted.tree_, field), getattr(saved.tree_, field))

    def test_training_does_not_load_test_features(self):
        seen = []
        def tracked(split):
            seen.append(split)
            return load_split(split)
        with patch('faintguard.model.load_split', side_effect=tracked):
            train(save=False)
        self.assertEqual(seen, ['train', 'val'])

    def test_reference_metrics_preserved(self):
        expected = json.loads((DATA / 'reference_metrics.json').read_text())
        for group in ['normal_validation', 'normal_test']:
            for field in ['attempted', 'scorable', 'flagged', 'coverage', 'personal_history', 'three_consecutive_flag_episodes']:
                self.assertEqual(self.result[group][field], expected[group][field], (group, field))
        for group in ['development', 'reserved']:
            for lead in ['5', '10']:
                self.assertEqual(self.result[group]['exact'][lead], expected[group]['exact'][lead])
            self.assertEqual(self.result[group]['class0'], expected[group]['class0'])

    def test_unknown_and_fallback_routes(self):
        data = load_split('test')
        rows = score(self.refit, data)
        unknown = [r for r in rows if not r['scorable']]
        self.assertTrue(unknown)
        self.assertTrue(all(r['route'] == 'unknown' and not r['flagged'] and np.isnan(r['score']) for r in unknown))
        fallback = next(r for r in rows if r['route'] == 'fallback')
        bundle = self.refit['fallback']
        context = fallback['context']
        key = context if context in bundle['models'] else 'pooled'
        direct = -bundle['models'][key].score_samples(data['base'][[fallback['vector_index']]])[0]
        self.assertEqual(fallback['score'], direct)


if __name__ == '__main__':
    unittest.main()
