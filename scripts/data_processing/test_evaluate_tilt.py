import unittest

import numpy as np

from evaluate_tilt import extract_ecg_features, select_targets, summarize


class TiltEvaluationTests(unittest.TestCase):
    def test_controls_are_before_the_positive_window(self):
        rows=[dict(sample_file="p",source_recording="one",**{"class":"1"},start_seconds="300",end_seconds_exclusive="330"),
              dict(sample_file="before",source_recording="one",**{"class":"0"},start_seconds="270",end_seconds_exclusive="300"),
              dict(sample_file="future",source_recording="one",**{"class":"0"},start_seconds="330",end_seconds_exclusive="360")]
        self.assertEqual({r["sample_file"] for r in select_targets(rows)},{"p","before"})

    def signal(self):
        time=np.arange(70*200)/200
        ecg=sum(np.exp(-((time-point)/.012)**2) for point in np.arange(.5,70,1))
        return np.column_stack([time,np.zeros(len(time)),ecg])

    def test_selects_clearer_ecg2_and_extracts_shared_eleven_features(self):
        features,lead,_=extract_ecg_features(self.signal(),30,60)
        self.assertEqual(lead,"ECG2")
        self.assertEqual(features.shape,(11,))
        np.testing.assert_allclose(features[:6],60,atol=.5)

    def test_future_ecg_cannot_change_earlier_features_or_lead(self):
        data=self.signal();a=extract_ecg_features(data,0,30)
        data[6000:,1:]=1e9
        b=extract_ecg_features(data,0,30)
        np.testing.assert_array_equal(a[0],b[0]);self.assertEqual(a[1],b[1])

    def test_unscorable_samples_remain_in_coverage_denominator(self):
        rows=[dict(context_assumption="low",**{"class":1},scorable=True,flagged=True),
              dict(context_assumption="low",**{"class":1},scorable=False,flagged=False)]
        summary=summarize(rows,"low")["class1"]
        self.assertEqual(summary["coverage"],.5)
        self.assertEqual(summary["flag_fraction_all"],.5)
        self.assertEqual(summary["flag_fraction_scorable"],1)


if __name__=="__main__":
    unittest.main()
