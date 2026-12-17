"""Offline PPG-only gate audit against synchronized WildPPG ECG; not model input."""

from collections import defaultdict
import json

import numpy as np
from scipy.io import loadmat

from create_ppg_samples import ROOT, write_csv
from prepare_personalized import read_csv
from extract_features_and_split import filter_segments, RejectedWindow
from evaluate_tilt import choose_ecg_lead
from iforest_v2_core import ppg_bin, QUALITY


def main():
    groups = defaultdict(list)
    for r in read_csv(ROOT/"data/train/metadata.csv"):
        if r["dataset"] == "wildppg": groups[r["source_file"]].append(r)
    manifest = {r["file"]: r for r in map(json.loads, (ROOT/"data/processed/activity_ppg/manifest.jsonl").read_text().splitlines())}
    result = []
    for source in sorted(groups)[:3]:
        record = manifest[source]
        raw = loadmat(ROOT/"data/original_data"/record["source"], simplify_cells=True, variable_names=["sternum"])["sternum"]["ecg"]
        ecg, ecg_fs = np.asarray(raw["v"]).reshape(-1), float(raw["fs"])
        with np.load(ROOT/"data/processed/activity_ppg"/source) as d:
            t, ppg, seg = d["time_seconds"], d["ppg"], d["segment_id"]
        fs = record["sample_rate_hz"]
        assert fs == ecg_fs and len(ecg) == len(ppg)
        filtered, starts = filter_segments(ppg, seg, fs)
        windows = sorted(groups[source], key=lambda r: float(r["start_seconds"]))
        for i in np.linspace(0, len(windows)-1, 100, dtype=int):
            window = windows[i]
            start, end = float(window["start_seconds"])+10, float(window["start_seconds"])+15
            lo, hi = np.searchsorted(t, [max(t[starts[int(window["segment_id"])]], start-5), end])
            try:
                rate, q = ppg_bin(t[lo:hi], filtered[lo:hi], start, end, fs)
            except RejectedWindow:
                continue
            lead, leads = choose_ecg_lead(np.column_stack([ecg[lo:hi], ecg[lo:hi]]), fs, minimum_quality=.8)
            if lead is None: continue
            beats = t[lo+leads[lead].peak_samples]
            intervals = np.diff(beats)
            mask = (beats[1:] >= start) & (beats[1:] < end)
            if not mask.any(): continue
            reference = float(np.median(60/intervals[mask]))
            result.append(dict(source=source, start_seconds=start, ppg_bpm=rate, ecg_bpm=reference,
                absolute_error_bpm=abs(rate-reference), period_correlation=q,
                retained=q >= QUALITY["minimum_period_correlation"]))
        print(f"Audited {source}", flush=True)
    out = ROOT/"data/processed/iforest_v2_experiment"
    write_csv(out/"ppg_ecg_audit.csv", list(result[0]), result)
    report = dict(source="Three training WildPPG recordings, 100 uniformly spaced candidate bins each",
                  reference="Detector-derived synchronized sternum ECG with heuristic quality >=0.8; not manual beat annotations",
                  note="ECG is for offline auditing only; the gate and model do not receive ECG", groups={})
    for name, selected in [("before_gate", result), ("after_gate", [r for r in result if r["retained"]])]:
        errors = np.array([r["absolute_error_bpm"] for r in selected])
        report["groups"][name] = dict(n=len(errors), median_error_bpm=float(np.median(errors)),
            mean_error_bpm=float(errors.mean()), p90_error_bpm=float(np.quantile(errors, .9)),
            fraction_within5_bpm=float(np.mean(errors <= 5)))
    (out/"ppg_ecg_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
