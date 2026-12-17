import unittest

import numpy as np

from diagnose_tilt_features import past_reference, summaries, with_reference


class TiltDiagnosisTests(unittest.TestCase):
    def test_reference_change_preserves_rates_and_deltas(self):
        rates = np.array([[60., 65, 70, 75, 80, 85], [90., 80, 70, 60, 50, 40]])
        original = np.c_[rates, np.diff(rates, axis=1), np.zeros((2, 6))]
        changed = with_reference(original, [70, 60], [5, 10])
        np.testing.assert_array_equal(changed[:, :11], original[:, :11])
        np.testing.assert_allclose(changed[:, 11:], (rates-np.array([[70], [60]]))/np.array([[5], [10]]))
        np.testing.assert_array_equal(original[:, 11:], 0)

    def test_snapshot_ignores_future_and_unscorable_rows(self):
        rows = [dict(end_seconds=t, scorable=valid) for t, valid in [(30, 'True'), (35, 'False'), (40, 'True')]]
        self.assertIs(past_reference(rows, 39), rows[0])
        self.assertIsNone(past_reference(rows, 29))

    def test_rate_summary_retains_direction_of_change(self):
        rates = np.array([[90., 80, 70, 60, 50, 40]])
        values = summaries(np.c_[rates, np.diff(rates, axis=1), np.zeros((1, 6))])
        self.assertEqual(values['net_change_bpm'][0], -50)
        self.assertEqual(values['max_adjacent_change_bpm'][0], 10)


if __name__ == '__main__':
    unittest.main()
