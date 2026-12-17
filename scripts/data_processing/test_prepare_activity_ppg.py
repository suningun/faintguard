"""Run with: python -m unittest discover -s scripts/data_processing -v"""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.io import savemat

from prepare_activity_ppg import (
    ACTIVITIES, main, read_galaxy, read_wild, read_wrist, segment_ids, write_recording,
)


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def galaxy(self):
        path = self.root / "GalaxyPPG.1/Dataset/P02/GalaxyWatch/PPG.csv"
        path.parent.mkdir(parents=True)
        path.write_text(
            "dataReceived,timestamp,ppg,status\n"
            "99999,1000000,10,0\n99999,1000040,11,500\n"
            "99999,1000080,12,-999\n99999,1000120,13,0\n"
            "99999,1001000,14,0\n"
        )
        (path.parents[1] / "Event.csv").write_text(
            "timestamp,session,status\n1000000,baseline,ENTER\n"
            "1000080,baseline,EXIT\n1000080,walking,ENTER\n1000160,walking,EXIT\n"
        )
        return path

    def test_galaxy_labels_status_and_real_sample_timing(self):
        r = read_galaxy(self.galaxy())
        np.testing.assert_allclose(r.time, [0, .04, .08, .12, 1])
        np.testing.assert_array_equal(r.ppg, [10, 11, 12, 13, 14])
        np.testing.assert_array_equal(r.valid, [True, True, False, True, True])
        labels = [r.canonical_labels[i] for i in r.source_ids]
        self.assertEqual(labels, ["rest", "rest", "walking", "walking", "unlabeled"])
        np.testing.assert_array_equal(segment_ids(r.time, r.valid, r.rate), [0, 0, -1, 1, 2])

    def test_galaxy_rejects_clock_reversal(self):
        path = self.galaxy()
        path.write_text(path.read_text().replace("1000040", "999000"))
        with self.assertRaisesRegex(ValueError, "timestamps"):
            read_galaxy(path)

    def test_real_world_event_status_capitalization(self):
        path = self.galaxy()
        events = path.parents[1] / "Event.csv"
        events.write_text(events.read_text().replace("EXIT", "EXIt"))
        self.assertEqual(read_galaxy(path).canonical_labels, ["unlabeled", "rest", "walking"])

    def test_galaxy_rejects_mismatched_events(self):
        path = self.galaxy()
        events = path.parents[1] / "Event.csv"
        events.write_text(events.read_text().replace("1000080,baseline,EXIT", "1000080,running,EXIT"))
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            read_galaxy(path)

    def test_same_canonical_event_mismatch_is_logged(self):
        path = self.galaxy()
        events = path.parents[1] / "Event.csv"
        events.write_text(events.read_text().replace("baseline,ENTER", "rest-1,ENTER")
                          .replace("baseline,EXIT", "rest-2,EXIT"))
        r = read_galaxy(path)
        self.assertEqual(r.source_labels[1], "rest-1")
        self.assertEqual(r.metadata["annotation_warnings"][0]["exit_label"], "rest-2")

    def test_wild_author_indices_and_honest_activity_label(self):
        path = self.root / "WildPPG/data/WildPPG_Part_demo.mat"
        path.parent.mkdir(parents=True)
        savemat(path, {"id": "demo", "notes": "Index 2 to 3 of all data from the wrist should be excluded from analysis (Matlab-indexing).",
                      "wrist": {"ppg_g": {"v": np.arange(5, dtype=float), "fs": 128}}})
        r = read_wild(path)
        np.testing.assert_array_equal(r.valid, [True, False, False, True, True])
        self.assertEqual(r.canonical_labels, ["daily_living_unannotated"])
        np.testing.assert_array_equal(r.ppg, np.arange(5))

    def test_wrist_calibration_and_missing_sentinel(self):
        path = self.root / "WRIST/s1_walk.hea"
        path.parent.mkdir(parents=True)
        path.write_text("s1_walk 2 256 3\ns1_walk.dat 16 1(0)/mV 0 0 0 0 0 chest_ecg\n"
                        "s1_walk.dat 16 2(10)/mV 0 0 0 0 0 wrist_ppg\n")
        np.array([[1, 12], [2, -32768], [3, 16]], dtype="<i2").tofile(path.with_suffix(".dat"))
        r = read_wrist(path)
        np.testing.assert_allclose(r.ppg, [1, np.nan, 3])
        np.testing.assert_array_equal(r.valid, [True, False, True])
        np.testing.assert_allclose(r.time, np.arange(3) / 256)
        self.assertEqual(r.canonical_labels, ["walking"])

    def test_written_arrays_round_trip_and_index_coverage(self):
        r = read_galaxy(self.galaxy())
        output = self.root / "out"
        manifest, rows = write_recording(r, output, self.root)
        with np.load(output / manifest["file"], allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ppg"], r.ppg)
            self.assertEqual([ACTIVITIES[i] for i in data["activity_id"]],
                             ["rest", "rest", "walking", "walking", "unlabeled"])
        self.assertEqual(sum(row["samples"] for row in rows), len(r.ppg))
        self.assertEqual(sum(row["valid_samples"] for row in rows), int(r.valid.sum()))
        self.assertEqual(manifest["participant_key"], "galaxyppg:P02")

    def test_cli_output_and_no_overwrite(self):
        self.galaxy()
        output = self.root / "out"
        args = ["--input-root", str(self.root), "--output-dir", str(output), "--datasets", "galaxyppg"]
        main(args)
        self.assertTrue(json.loads((output / "report.json").read_text())["complete"])
        with (output / "activity_index.csv").open() as h:
            self.assertEqual(len(list(csv.DictReader(h))), 3)
        with self.assertRaises(FileExistsError):
            main(args)

    def test_dry_run_does_not_write(self):
        self.galaxy()
        output = self.root / "out"
        main(["--input-root", str(self.root), "--output-dir", str(output),
              "--datasets", "galaxyppg", "--dry-run"])
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
