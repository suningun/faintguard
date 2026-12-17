import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from create_ppg_samples import load_sample, main, recording_windows, source_path


class WindowTests(unittest.TestCase):
    def fixture(self, rate=25, seconds=65):
        size = int(rate * seconds)
        record = dict(dataset="demo", participant="p1", participant_key="demo:p1",
                      recording="r1", file="recordings/demo/r1.npz", sample_rate_hz=rate, samples=size)
        data = dict(time_seconds=np.arange(size) / rate, ppg=np.ones(size),
                    valid=np.ones(size, dtype=bool), segment_id=np.zeros(size, dtype=np.int32),
                    activity_id=np.zeros(size, dtype=np.uint8))
        return record, data, {"0": "rest", "1": "walking"}

    def test_rates_duration_and_exclusive_boundaries(self):
        for rate in [25, 128, 256]:
            record, data, labels = self.fixture(rate)
            rows, tail = recording_windows(record, data, labels)
            self.assertEqual(len(rows), 2)
            self.assertAlmostEqual(tail, 5)
            self.assertEqual(rows[0]["waveform_points"], rate * 30)
            self.assertEqual(rows[0]["stop_sample"], rows[1]["start_sample"])
            self.assertEqual(rows[1]["end_seconds"], 60)

    def test_mixed_activity_composition(self):
        record, data, labels = self.fixture(seconds=30)
        data["activity_id"][250:] = 1
        rows, _ = recording_windows(record, data, labels)
        self.assertEqual(rows[0]["activity"], "mixed_activity")
        fractions = json.loads(rows[0]["activity_composition"])
        self.assertAlmostEqual(fractions["rest"], 1 / 3)
        self.assertAlmostEqual(sum(fractions.values()), 1)

    def test_invalid_span_and_segment_restart(self):
        record, data, labels = self.fixture(seconds=70)
        data["valid"][750:875] = False
        data["segment_id"][750:875] = -1
        data["segment_id"][875:] = 1
        rows, tail = recording_windows(record, data, labels)
        self.assertEqual([r["start_seconds"] for r in rows], [0, 35])
        self.assertEqual([r["segment_id"] for r in rows], [0, 1])
        self.assertAlmostEqual(tail, 5)

    def test_jitter_uses_time_not_fixed_point_count(self):
        record, data, labels = self.fixture()
        data["time_seconds"] *= 1.01
        rows, _ = recording_windows(record, data, labels)
        self.assertNotEqual(rows[0]["waveform_points"], 750)
        self.assertEqual(rows[0]["end_seconds"] - rows[0]["start_seconds"], 30)

    def test_gap_inside_segment_is_rejected(self):
        record, data, labels = self.fixture()
        data["time_seconds"][100:] += 2
        with self.assertRaisesRegex(ValueError, "Timing gap"):
            recording_windows(record, data, labels)

    def test_short_segment_and_unannotated_label(self):
        record, data, labels = self.fixture(seconds=20)
        rows, tail = recording_windows(record, data, labels)
        self.assertEqual(rows, [])
        self.assertEqual(tail, 20)
        record, data, _ = self.fixture(seconds=30)
        rows, _ = recording_windows(record, data, {"0": "daily_living_unannotated"})
        self.assertEqual(rows[0]["activity"], "daily_living_unannotated")

    def test_load_sample_round_trip(self):
        record, data, labels = self.fixture()
        rows, _ = recording_windows(record, data, labels)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / record["file"]
            path.parent.mkdir(parents=True)
            np.savez_compressed(path, **data)
            sample = load_sample(rows[1], root)
            self.assertEqual(len(sample["ppg"]), 750)
            self.assertEqual(sample["time_seconds"][0], 0)
            np.testing.assert_array_equal(sample["ppg"], data["ppg"][750:1500])
            with self.assertRaisesRegex(ValueError, "escapes"):
                source_path(root, "../outside.npz")

    def test_incomplete_source_is_rejected_before_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "report.json").write_text(json.dumps({"complete": False}))
            output = root / "out"
            with self.assertRaisesRegex(ValueError, "complete"):
                main(["--input-root", str(root), "--output-dir", str(output)])
            self.assertFalse(output.exists())

    def test_cli_is_reproducible_and_refuses_overwrite(self):
        record, data, labels = self.fixture()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "report.json").write_text(json.dumps({"complete": True, "recordings": 1}))
            (root / "manifest.jsonl").write_text(json.dumps(record) + "\n")
            (root / "activities.json").write_text(json.dumps(labels))
            path = root / record["file"]
            path.parent.mkdir(parents=True)
            np.savez_compressed(path, **data)
            for name in ["first", "second"]:
                main(["--input-root", str(root), "--output-dir", str(root / name)])
            for filename in ["samples.csv", "counts_by_dataset.csv", "counts_by_activity.csv", "report.json"]:
                self.assertEqual((root / "first" / filename).read_bytes(),
                                 (root / "second" / filename).read_bytes())
            with self.assertRaises(FileExistsError):
                main(["--input-root", str(root), "--output-dir", str(root / "first")])


if __name__ == "__main__":
    unittest.main()
