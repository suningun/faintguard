import unittest

import numpy as np
from scipy.signal import chirp

from iforest_v2_core import (FEATURES, QUALITY, DelayedProfile, compact_features,
                             ppg_bin, stream_features)
from prepare_personalized import CONTEXTS


def priors():
    return {c: dict(mean_bpm=70., scale_bpm=10.) for c in CONTEXTS}


class ForestV2Tests(unittest.TestCase):
    def test_quality_accepts_clean_slow_pulses(self):
        fs = 100
        time = np.arange(1000)/fs
        signal = np.sin(2*np.pi*35/60*time)
        rate, quality = ppg_bin(time, signal, 5, 10, fs)
        self.assertAlmostEqual(rate, 35, delta=.5)
        self.assertGreater(quality, .9)

    def test_quality_preserves_sustained_rate_decline(self):
        fs = 100
        time = np.arange(3500)/fs
        signal = chirp(time, f0=100/60, f1=45/60, t1=35, method='linear')
        bins = [ppg_bin(time, signal, start, start+5, fs) for start in range(5, 31, 5)]
        self.assertTrue(all(q >= QUALITY['minimum_period_correlation'] for _, q in bins))
        self.assertGreater(bins[0][0]-bins[-1][0], 30)

    def test_noise_fails_period_agreement(self):
        fs = 100
        time = np.arange(1000)/fs
        _, quality = ppg_bin(time, np.random.default_rng(13).normal(size=1000), 5, 10, fs)
        self.assertLess(quality, QUALITY['minimum_period_correlation'])

    def test_recent_observations_cannot_change_reference(self):
        p = DelayedProfile(priors())
        p.observe('low', 90., 5.)
        self.assertEqual(p.reference('low', 124.999)[2], 0)
        self.assertEqual(p.reference('low', 125.)[2], 5)
        self.assertGreater(p.reference('low', 125.)[0], 70)

    def test_gap_and_invalid_bin_require_fresh_history(self):
        rows = [dict(end_seconds=e, context='low', rate_bpm=70., valid=v)
                for e, v in [(5, True), (10, True), (15, True), (25, True), (30, False),
                             (35, True), (40, True), (45, True)]]
        generated = list(stream_features(rows, priors(), 15))
        self.assertEqual([row['end_seconds'] for row, x, *_ in generated if x is not None], [15, 45])

    def test_transition_uses_transition_context(self):
        rows = [dict(end_seconds=e, context=c, rate_bpm=70., valid=True)
                for e, c in [(5, 'low'), (10, 'low'), (15, 'moderate')]]
        self.assertEqual(list(stream_features(rows, priors(), 15))[-1][2], 'transition')

    def test_context_coverage_denominator_does_not_depend_on_quality(self):
        rows = [dict(end_seconds=e, context=c, rate_bpm=70., valid=v)
                for e, c, v in [(5, 'low', True), (10, 'moderate', False), (15, 'moderate', True)]]
        _, vector, context, _ = list(stream_features(rows, priors(), 15))[-1]
        self.assertIsNone(vector)
        self.assertEqual(context, 'transition')

    def test_drop_and_rise_are_distinguished(self):
        drop = compact_features([95, 85, 75, 65, 55, 45], 70, 10)
        rise = compact_features([45, 55, 65, 75, 85, 95], 70, 10)
        self.assertEqual(drop.shape, (len(FEATURES),))
        self.assertLess(drop[3], 0)
        self.assertGreater(drop[6], 0)
        self.assertEqual(rise[6], 0)
        self.assertTrue(np.isfinite(drop).all())


if __name__ == '__main__': unittest.main()
