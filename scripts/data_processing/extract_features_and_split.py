"""Extract 11 beat-timing features per 30-second window; split whole participants."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfilt, sosfilt_zi

from create_ppg_samples import FIELDS, ROOT, source_path, write_csv


FEATURE_NAMES = tuple(f"median_bpm_{i}_{i+5}s" for i in range(0, 30, 5)) + tuple(
    f"delta_bpm_bin_{i+1}_to_{i+2}" for i in range(5))
DETECTOR = {
    "name": "SciPy peaks with adaptive local RMS prominence",
    "filter_order": 2, "filter_band_hz": [0.3, 5.0],
    "amplitude_reference_seconds": 2.0, "prominence_rms_fraction": 0.4,
    "prominence_neighborhood_seconds": 2.0,
    "refractory_seconds": 0.25, "past_context_seconds": 5.0,
    "minimum_rate_to_dominant_frequency_ratio": 0.45,
    "quality_scope": "Pulse coverage and heuristic spectral agreement; not ECG-validated signal quality",
}
QUALITY_FIELDS = ["pulse_count", "interval_count", "bin_interval_counts"]


class RejectedWindow(ValueError):
    pass


def detect_pulses(filtered, rate):
    """Local statistics inspect only the supplied past context/current window."""
    width = max(1, round(DETECTOR["amplitude_reference_seconds"] * rate))
    rms = np.sqrt(np.maximum(0.0, uniform_filter1d(filtered ** 2, width, mode="nearest")))
    peaks, _ = find_peaks(
        filtered, distance=max(1, round(DETECTOR["refractory_seconds"] * rate)),
        prominence=DETECTOR["prominence_rms_fraction"] * rms,
        wlen=max(3, round(DETECTOR["prominence_neighborhood_seconds"] * rate)),
    )
    return peaks


def check_spectral_agreement(features, filtered, time, start, rate):
    """Reject gross pulse-period disagreement without imposing a clinical rate floor."""
    low = DETECTOR["minimum_rate_to_dominant_frequency_ratio"]
    for index in range(6):
        a, b = np.searchsorted(time, [start + 5 * index, start + 5 * (index + 1)])
        signal = filtered[a:b]
        if len(signal) < 3 or not np.isfinite(signal).all():
            raise RejectedWindow(f"insufficient_waveform_bin_{index+1}")
        centered = signal - np.mean(signal)
        power = np.abs(np.fft.rfft(centered * np.hanning(len(signal)))) ** 2
        frequencies = np.fft.rfftfreq(len(signal), 1 / rate)
        inside = (frequencies >= DETECTOR["filter_band_hz"][0]) & (frequencies <= DETECTOR["filter_band_hz"][1])
        if not inside.any() or not np.any(power[inside] > 0):
            raise RejectedWindow(f"no_periodic_energy_bin_{index+1}")
        spectral_bpm = 60 * frequencies[inside][np.argmax(power[inside])]
        if features[index] / spectral_bpm < low:
            raise RejectedWindow(f"pulse_spectrum_disagreement_bin_{index+1}")


def features_from_beats(beat_seconds, window_seconds=30.0):
    """Intervals may start in past context; assign each to its ending beat's bin."""
    beats = np.asarray(beat_seconds, dtype=float)
    if beats.ndim != 1 or not np.isfinite(beats).all() or (np.diff(beats) <= 0).any():
        raise RejectedWindow("invalid_beat_times")
    intervals = np.diff(beats)
    ending = beats[1:]
    inside = (ending >= 0) & (ending < window_seconds)
    rates = 60.0 / intervals[inside]
    bins = np.floor(ending[inside] / 5).astype(int)
    counts = np.bincount(bins, minlength=6)
    if (counts == 0).any():
        raise RejectedWindow("missing_intervals_in_bin_" + "_".join(str(i + 1) for i in np.flatnonzero(counts == 0)))
    medians = np.array([np.median(rates[bins == i]) for i in range(6)])
    features = np.r_[medians, np.diff(medians)]
    if not np.isfinite(features).all():
        raise RejectedWindow("nonfinite_features")
    quality = dict(pulse_count=int(np.sum((beats >= 0) & (beats < window_seconds))),
                   interval_count=int(counts.sum()), bin_interval_counts=json.dumps(counts.tolist()))
    return features, quality


def filter_segments(ppg, segments, rate):
    filtered = np.full(len(ppg), np.nan)
    starts = {}
    sos = butter(DETECTOR["filter_order"], DETECTOR["filter_band_hz"], fs=rate, btype="bandpass", output="sos")
    edges = np.r_[0, np.flatnonzero(np.diff(segments) != 0) + 1, len(ppg)]
    for a, b in zip(edges[:-1], edges[1:]):
        segment_id = int(segments[a])
        if segment_id < 0:
            continue
        values = np.asarray(ppg[a:b], dtype=float)
        if not np.isfinite(values).all() or segment_id in starts:
            raise ValueError("Invalid or reused acquisition segment")
        filtered[a:b], _ = sosfilt(sos, values, zi=sosfilt_zi(sos) * values[0])
        starts[segment_id] = int(a)
    return filtered, starts


def extract_window(row, time, raw, valid, segments, filtered, segment_starts):
    a, b = int(row["start_sample"]), int(row["stop_sample"])
    segment_id = int(row["segment_id"])
    start, end = float(row["start_seconds"]), float(row["end_seconds"])
    if (a < 0 or b > len(raw) or a >= b or b - a != int(row["waveform_points"])
            or not valid[a:b].all() or not np.all(segments[a:b] == segment_id)
            or time[a] < start or time[b-1] >= end or abs(end - start - 30) > 1e-6):
        raise ValueError(f"Sample index disagrees with source: {row['sample_id']}")
    values = raw[a:b]
    if np.ptp(values) <= np.finfo(float).eps * max(1.0, float(np.max(np.abs(values)))):
        raise RejectedWindow("flat_waveform")
    context = max(segment_starts[segment_id], int(np.searchsorted(time, start - DETECTOR["past_context_seconds"])))
    pulse_indices = detect_pulses(filtered[context:b], float(row["sample_rate_hz"])) + context
    features, quality = features_from_beats(time[pulse_indices] - start)
    check_spectral_agreement(features, filtered[a:b], time[a:b], start, float(row["sample_rate_hz"]))
    return features, quality


def assign_participants(rows, seed=42):
    by_dataset = defaultdict(set)
    for row in rows:
        by_dataset[row["dataset"]].add(row["participant_key"])
    rng = np.random.default_rng(seed)
    assignment = {}
    for dataset, keys in sorted(by_dataset.items()):
        ordered = rng.permutation(sorted(keys)).tolist()
        if len(ordered) < 3:
            raise ValueError(f"Need at least 3 participants for dataset {dataset}")
        held_out = max(1, round(0.2 * len(ordered)))
        for i, key in enumerate(ordered):
            assignment[key] = "val" if i < held_out else "test" if i < held_out * 2 else "train"
    return assignment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-root", type=Path, default=ROOT / "data/processed/activity_ppg_samples")
    parser.add_argument("--recordings-root", type=Path, default=ROOT / "data/processed/activity_ppg")
    parser.add_argument("--output-root", type=Path, default=ROOT / "data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    samples_root, recordings_root, output = args.samples_root.resolve(), args.recordings_root.resolve(), args.output_root.resolve()
    sample_report = json.loads((samples_root / "report.json").read_text())
    if not sample_report.get("complete"):
        raise ValueError("Sample index is incomplete")
    source_hash = hashlib.sha256((recordings_root / "manifest.jsonl").read_bytes()).hexdigest()
    if source_hash != sample_report["source_manifest_sha256"]:
        raise ValueError("Source manifest changed since window indexing")
    with (samples_root / "samples.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != sample_report["windows"] or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Invalid sample index count or duplicate sample IDs")
    assignment = assign_participants(rows, args.seed)
    reserved = [output / name for name in ["train", "val", "test", "feature_split_report.json", "participant_splits.csv", "feature_rejections.csv", "feature_activity_counts.csv"]]
    if any(p.exists() for p in reserved):
        raise FileExistsError("Output already exists; choose a new --output-root")
    output.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        (output / split).mkdir()
    write_csv(output / "participant_splits.csv", ["participant_key", "split"],
              [dict(participant_key=key, split=split) for key, split in sorted(assignment.items())])
    report = dict(schema_version=1, complete=False, seed=args.seed, requested_ratios=[0.6, 0.2, 0.2],
                  split_unit="participant within dataset, assigned before quality checks",
                  feature_names=FEATURE_NAMES, features_per_window=11, window_seconds=30,
                  subwindow_seconds=5, source_manifest_sha256=source_hash,
                  source_samples_sha256=hashlib.sha256((samples_root / "samples.csv").read_bytes()).hexdigest(),
                  detector=DETECTOR, candidate_windows=len(rows), accepted_windows=0, rejected_windows=0,
                  splits={}, rejection_reasons={},
                  label_scope="Presumed-normal PPG activities only; no faint labels, ECG validation, or personalization")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["source_file"]].append(row)
    features = defaultdict(list)
    metadata = defaultdict(list)
    rejected = []
    reasons = Counter()
    activity_counts = Counter()
    try:
        for number, (filename, group) in enumerate(grouped.items(), 1):
            accepted = 0
            with np.load(source_path(recordings_root, filename), allow_pickle=False) as data:
                time, raw, valid, segments = (data[k] for k in ["time_seconds", "ppg", "valid", "segment_id"])
                filtered, starts = filter_segments(raw, segments, float(group[0]["sample_rate_hz"]))
                for row in group:
                    split = assignment[row["participant_key"]]
                    try:
                        vector, quality = extract_window(row, time, raw, valid, segments, filtered, starts)
                    except RejectedWindow as exc:
                        reason = str(exc)
                        rejected.append(dict(**row, split=split, reason=reason))
                        reasons[reason] += 1
                        activity_counts[split, row["dataset"], row["activity"], "rejected"] += 1
                        continue
                    features[split].append(vector)
                    metadata[split].append(dict(**row, **quality))
                    activity_counts[split, row["dataset"], row["activity"], "accepted"] += 1
                    accepted += 1
            print(f"[{number}/{len(grouped)}] {filename}: {accepted}/{len(group)} accepted", flush=True)
        for split in ["train", "val", "test"]:
            X = np.asarray(features[split], dtype=np.float64).reshape(-1, 11)
            if not len(X):
                raise ValueError(f"No accepted windows in {split}")
            np.savez_compressed(output / split / "features.npz", X=X,
                                feature_names=np.array(FEATURE_NAMES),
                                sample_ids=np.array([r["sample_id"] for r in metadata[split]]))
            write_csv(output / split / "features.csv", FEATURE_NAMES,
                      [dict(zip(FEATURE_NAMES, vector)) for vector in X])
            write_csv(output / split / "metadata.csv", list(FIELDS) + QUALITY_FIELDS, metadata[split])
            counts = dict(Counter(r["dataset"] for r in metadata[split]))
            stats = dict(windows=len(X), shape=list(X.shape), by_dataset=counts,
                         assigned_participants=sum(value == split for value in assignment.values()),
                         accepted_participants=len({r["participant_key"] for r in metadata[split]}))
            report["splits"][split] = stats
            (output / split / "schema.json").write_text(json.dumps(dict(feature_names=FEATURE_NAMES,
                dtype="float64", features_per_sample=11, sample_definition="One 30-second window with six 5-second bins"), indent=2))
        write_csv(output / "feature_rejections.csv", list(FIELDS) + ["split", "reason"], rejected)
        write_csv(output / "feature_activity_counts.csv", ["split", "dataset", "activity", "status", "windows"],
                  [dict(split=s, dataset=d, activity=a, status=status, windows=n)
                   for (s, d, a, status), n in sorted(activity_counts.items())])
        report["accepted_windows"] = sum(len(value) for value in features.values())
        report["rejected_windows"] = len(rejected)
        report["rejection_reasons"] = dict(reasons)
        report["complete"] = True
    finally:
        (output / "feature_split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
