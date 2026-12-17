import unittest

import numpy as np
from scipy.signal import chirp

from extract_features_and_split import RejectedWindow
from pulse_cleaning_v3 import metrics, passes, accepts, motion_overlap, clean_segments


class PulseCleaningTests(unittest.TestCase):
    def test_clean_slow_pulses_are_not_rejected_for_low_rate(self):
        fs = 128
        t = np.arange(fs*12)/fs
        x = np.sin(2*np.pi*35/60*t)
        result = metrics(t, x, 7, 12, fs)
        self.assertAlmostEqual(result['rate_bpm'], 35, delta=1)
        self.assertTrue(passes(result, 'balanced'))

    def test_real_rate_decline_survives_waveform_checks(self):
        fs = 128
        t = np.arange(fs*35)/fs
        x = chirp(t, f0=100/60, f1=45/60, t1=35, method='linear')
        rates = []
        for end in range(10, 36, 5):
            a, b = np.searchsorted(t, [end-10, end])
            result = metrics(t[a:b], x[a:b], end-5, end, fs)
            self.assertTrue(passes(result, 'balanced'))
            rates.append(result['rate_bpm'])
        self.assertGreater(rates[0]-rates[-1], 30)

    def test_contact_step_and_small_noise_are_not_valid_pulses(self):
        fs = 128
        t = np.arange(fs*10)/fs
        raw = .1*(t >= 6)+1e-4*np.sin(2*np.pi*3.5*t)
        cleaned = clean_segments(raw, np.zeros(len(t), dtype=int), fs)
        try:
            result = metrics(t, cleaned, 5, 10, fs)
        except RejectedWindow:
            return
        self.assertFalse(passes(result, 'balanced'))

    def test_motion_cadence_match_is_unknown_not_a_corrected_rate(self):
        fs = 128
        t = np.arange(fs*10)/fs
        pulse = np.sin(2*np.pi*t)
        motion = np.c_[.1*pulse, np.zeros(len(t)), np.zeros(len(t))]
        result = metrics(t, pulse, 5, 10, fs)
        overlap, rms = motion_overlap(t, pulse, t, motion, 5, 10)
        self.assertGreater(overlap, .99)
        self.assertTrue(accepts(result, 'balanced'))
        self.assertFalse(accepts(result, 'balanced', overlap, rms, True))

    def test_causal_filter_does_not_change_when_future_changes(self):
        fs = 128
        t = np.arange(fs*15)/fs
        a = np.sin(2*np.pi*t)
        b = a.copy();b[fs*10:] += 100
        segments = np.zeros(len(t), dtype=int)
        np.testing.assert_array_equal(clean_segments(a, segments, fs)[:fs*10], clean_segments(b, segments, fs)[:fs*10])


if __name__ == '__main__': unittest.main()
