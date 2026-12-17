from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from compare_sensors import ecg_rate, selected_bins, shared_priors


class SensorComparisonTests(unittest.TestCase):
    def test_paired_sensors_use_identical_quality_masks(self):
        rows = [dict(ppg_valid=p, ecg_valid=e, ppg_rate_bpm=80., ecg_rate_bpm=75.)
                for p, e in [(True, True), (True, False), (False, True), (False, False)]]
        ppg, ecg = selected_bins(rows, 'ppg_paired'), selected_bins(rows, 'ecg_paired')
        self.assertEqual([r['valid'] for r in ppg], [True, False, False, False])
        self.assertEqual([r['valid'] for r in ppg], [r['valid'] for r in ecg])
        self.assertEqual(ppg[0]['rate_bpm'], 80)
        self.assertEqual(ecg[0]['rate_bpm'], 75)

    def test_ecg_available_is_explicitly_a_different_sample_set(self):
        rows = [dict(ppg_valid=False, ecg_valid=True, ppg_rate_bpm=120., ecg_rate_bpm=70.)]
        self.assertFalse(selected_bins(rows, 'ecg_paired')[0]['valid'])
        self.assertTrue(selected_bins(rows, 'ecg_available')[0]['valid'])

    def test_priors_ignore_validation_test_and_unpaired_bins(self):
        groups = {}
        for person in range(3):
            groups[str(person)] = [dict(split='train', ppg_valid=True, ecg_valid=True,
                 context='low', participant_key=str(person), ppg_rate_bpm=70.) for _ in range(6)]
        extras = [dict(split=split, ppg_valid=True, ecg_valid=True, context='low',
                       participant_key='excluded', ppg_rate_bpm=200.) for split in ['val', 'test']]
        extras += [dict(split='train', ppg_valid=True, ecg_valid=False, context='low',
                        participant_key='unpaired', ppg_rate_bpm=200.) for _ in range(12)]
        groups['extra'] = extras
        self.assertEqual(shared_priors(groups)['low']['mean_bpm'], 70.)
        self.assertEqual(shared_priors(groups)['low']['participants'], 3)

    def test_ecg_extraction_does_not_read_after_cutoff(self):
        fs = 100
        time = np.arange(1500)/fs
        signal = np.ones(1500)
        signal[1000:] = 1e9
        detected = SimpleNamespace(quality=1., peak_samples=np.arange(50, 951, 100))
        with patch('compare_sensors.detect_heartbeats', return_value=detected) as detector:
            rate, valid, _ = ecg_rate(signal, time, 5., 10., fs, 0.)
        seen = detector.call_args.args[0]
        self.assertEqual(len(seen), 1000)
        self.assertEqual(seen.max(), 1.)
        self.assertTrue(valid)
        self.assertEqual(rate, 60.)


if __name__ == '__main__': unittest.main()
