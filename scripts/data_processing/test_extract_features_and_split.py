import unittest

import numpy as np

from extract_features_and_split import (
    FEATURE_NAMES, RejectedWindow, assign_participants, detect_pulses,
    check_spectral_agreement, extract_window, features_from_beats, filter_segments,
)


class FeatureTests(unittest.TestCase):
    def test_one_window_is_one_eleven_feature_row(self):
        features, quality = features_from_beats(np.arange(-1, 30, 1.0))
        self.assertEqual(features.shape, (11,))
        self.assertEqual(len(FEATURE_NAMES), 11)
        np.testing.assert_allclose(features[:6], 60)
        np.testing.assert_allclose(features[6:], 0)
        self.assertEqual(quality["interval_count"], 30)

    def test_six_bins_preserve_rate_changes(self):
        beats = [-1.0]
        while beats[-1] < 30:
            beats.append(beats[-1] + (1.0 if beats[-1] < 15 else 0.5))
        features, _ = features_from_beats(beats)
        np.testing.assert_allclose(features[:6], [60, 60, 60, 120, 120, 120])
        np.testing.assert_allclose(features[6:], [0, 0, 60, 0, 0])

    def test_slow_intervals_are_not_removed_as_artifacts(self):
        features, _ = features_from_beats(np.arange(-3, 31, 3.0))
        np.testing.assert_allclose(features[:6], 20)

    def test_missing_bin_is_rejected_not_imputed(self):
        with self.assertRaisesRegex(RejectedWindow, "missing_intervals"):
            features_from_beats([1, 2, 3, 4])

    def test_split_groups_all_recordings_and_windows_of_one_person(self):
        rows = [dict(dataset=dataset, participant_key=f"{dataset}:{subject}", recording=record)
                for dataset in ["a", "b"] for subject in range(8) for record in ["first", "second"]]
        assignment = assign_participants(rows)
        self.assertEqual(assignment, assign_participants(list(reversed(rows))))
        for dataset in ["a", "b"]:
            self.assertEqual({assignment[f"{dataset}:{p}"] for p in range(8)}, {"train", "val", "test"})
        self.assertEqual(len(assignment), 16)

    def test_synthetic_pulses_at_each_source_rate(self):
        for rate in [25, 128, 256]:
            t = np.arange(int(35 * rate)) / rate
            raw = np.sin(2 * np.pi * t)
            segments = np.zeros(len(t), dtype=int)
            filtered, _ = filter_segments(raw, segments, rate)
            peaks = detect_pulses(filtered, rate)
            features, _ = features_from_beats(t[peaks] - 5)
            np.testing.assert_allclose(features[:6], 60, atol=2)

    def test_future_signal_does_not_change_past_filter_output(self):
        rate = 25
        t = np.arange(1000) / rate
        raw = np.sin(2 * np.pi * t)
        segments = np.zeros(len(t), dtype=int)
        first, _ = filter_segments(raw, segments, rate)
        raw[750:] = 1e6
        second, _ = filter_segments(raw, segments, rate)
        np.testing.assert_array_equal(first[:750], second[:750])

    def test_flat_window_and_segment_reset(self):
        rate = 25
        raw = np.zeros(750)
        segments = np.zeros(750, dtype=int)
        filtered, starts = filter_segments(raw, segments, rate)
        row = dict(start_sample=0, stop_sample=750, waveform_points=750, segment_id=0,
                   start_seconds=0, end_seconds=30, sample_rate_hz=rate, sample_id="demo")
        with self.assertRaisesRegex(RejectedWindow, "flat_waveform"):
            extract_window(row, np.arange(750)/rate, raw, np.ones(750, dtype=bool),
                           segments, filtered, starts)
        values = np.r_[np.sin(np.arange(100)/4), np.nan, np.cos(np.arange(100)/4)]
        seg = np.r_[np.zeros(100, dtype=int), -1, np.ones(100, dtype=int)]
        result, starts = filter_segments(values, seg, rate)
        separate, _ = filter_segments(values[101:], np.zeros(100, dtype=int), rate)
        np.testing.assert_array_equal(result[101:], separate)
        self.assertEqual(starts[1], 101)

    def test_spectral_check_rejects_missing_pulses_not_a_slow_rate_itself(self):
        rate = 25
        t = np.arange(750) / rate
        with self.assertRaisesRegex(RejectedWindow, "spectrum_disagreement"):
            check_spectral_agreement(np.full(11, 6), np.sin(2*np.pi*t), t, 0, rate)
        check_spectral_agreement(np.full(11, 20), np.sin(2*np.pi*t/3), t, 0, rate)

    def test_full_window_extraction_after_past_context(self):
        for rate in [25, 128, 256]:
            t = np.arange(35*rate) / rate
            raw = np.sin(2*np.pi*t)
            valid = np.ones(len(t), dtype=bool)
            segments = np.zeros(len(t), dtype=int)
            filtered, starts = filter_segments(raw, segments, rate)
            row = dict(start_sample=5*rate, stop_sample=35*rate, waveform_points=30*rate,
                       segment_id=0, start_seconds=5, end_seconds=35,
                       sample_rate_hz=rate, sample_id="demo")
            vector, _ = extract_window(row, t, raw, valid, segments, filtered, starts)
            self.assertEqual(vector.shape, (11,))
            np.testing.assert_allclose(vector[:6], 60, atol=2)


if __name__ == "__main__":
    unittest.main()
