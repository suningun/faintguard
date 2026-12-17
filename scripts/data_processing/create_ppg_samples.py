"""Index non-overlapping 30-second PPG windows without duplicating waveforms."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/processed/activity_ppg"
WINDOW_SECONDS = 30.0
FIELDS = (
    "sample_id", "dataset", "participant", "participant_key", "recording",
    "source_file", "segment_id", "start_sample", "stop_sample", "start_seconds",
    "end_seconds", "waveform_points", "sample_rate_hz", "activity", "activity_composition",
)


def recording_windows(record, data, activities):
    time = data["time_seconds"]
    segment = data["segment_id"]
    valid = data["valid"]
    activity = data["activity_id"]
    ppg = data["ppg"]
    size = record["samples"]
    rate = float(record["sample_rate_hz"])
    if (size == 0 or not np.isfinite(rate) or rate <= 0
            or any(a.shape != (size,) for a in [time, segment, valid, activity, ppg])
            or not np.isfinite(time).all()
            or not np.array_equal(valid, segment >= 0)
            or not np.isfinite(ppg[valid]).all()):
        raise ValueError(f"Invalid recording: {record['file']}")
    edges = np.r_[0, np.flatnonzero(np.diff(segment) != 0) + 1, size]
    seen = set()
    tail_seconds = 0.0
    window_number = 0
    rows = []
    for left, right in zip(edges[:-1], edges[1:]):
        segment_id = int(segment[left])
        if segment_id < 0:
            continue
        if segment_id in seen:
            raise ValueError(f"Reused discontinuous segment ID: {record['file']}")
        seen.add(segment_id)
        times = time[left:right]
        dt = np.diff(times)
        if (dt <= 0).any() or (dt > 2.5 / rate).any():
            raise ValueError(f"Timing gap inside segment: {record['file']}")
        duration = float(times[-1] + 1 / rate - times[0])
        count = int(np.floor(duration / WINDOW_SECONDS + 1e-9))
        tail_seconds += max(0.0, duration - count * WINDOW_SECONDS)
        boundaries = times[0] + np.arange(count + 1) * WINDOW_SECONDS
        cuts = np.searchsorted(times, boundaries, side="left") + left
        for index, (start, stop) in enumerate(zip(cuts[:-1], cuts[1:])):
            if start == stop:
                raise ValueError(f"Empty window: {record['file']}")
            ids, counts = np.unique(activity[start:stop], return_counts=True)
            composition = {activities[str(int(key))]: int(n) / int(stop - start)
                           for key, n in zip(ids, counts)}
            label = next(iter(composition)) if len(composition) == 1 else "mixed_activity"
            rows.append(dict(
                sample_id=f"{record['dataset']}:{record['recording']}:{window_number:06d}",
                dataset=record["dataset"], participant=record["participant"],
                participant_key=record["participant_key"], recording=record["recording"],
                source_file=record["file"], segment_id=segment_id,
                start_sample=int(start), stop_sample=int(stop),
                start_seconds=float(boundaries[index]), end_seconds=float(boundaries[index + 1]),
                waveform_points=int(stop - start), sample_rate_hz=rate, activity=label,
                activity_composition=json.dumps(composition, sort_keys=True, separators=(",", ":")),
            ))
            window_number += 1
    return rows, tail_seconds


def source_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Source path escapes input root: {relative}")
    return path


def load_sample(row, input_root=INPUT):
    """Load one indexed sample; returned time is relative to its 30-second window."""
    sl = slice(int(row["start_sample"]), int(row["stop_sample"]))
    with np.load(source_path(Path(input_root), row["source_file"]), allow_pickle=False) as data:
        result = {key: data[key][sl].copy() for key in
                  ["time_seconds", "ppg", "valid", "segment_id", "activity_id"]}
    if (len(result["ppg"]) != int(row["waveform_points"])
            or not result["valid"].all()
            or not np.all(result["segment_id"] == int(row["segment_id"]))):
        raise ValueError(f"Source no longer matches window: {row['sample_id']}")
    result["time_seconds"] -= float(row["start_seconds"])
    return result


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=INPUT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/activity_ppg_samples")
    args = parser.parse_args(argv)
    root = args.input_root.resolve()
    source_report = json.loads((root / "report.json").read_text())
    if not source_report.get("complete") or source_report.get("partial_selection"):
        raise ValueError("Input must be a complete, unlimited activity_ppg conversion")
    manifest_bytes = (root / "manifest.jsonl").read_bytes()
    records = [json.loads(line) for line in manifest_bytes.decode().splitlines() if line.strip()]
    if len(records) != source_report["recordings"] or not records:
        raise ValueError("Manifest count disagrees with input report")
    activities = json.loads((root / "activities.json").read_text())
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(schema_version=1, complete=False, input_root=str(root),
                  window_seconds=WINDOW_SECONDS, step_seconds=WINDOW_SECONDS,
                  source_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                  recordings=0, windows=0, mixed_activity_windows=0, unused_tail_seconds=0.0,
                  composition_definition="Fraction of waveform points per canonical activity",
                  validity_definition="Acquisition-valid candidates; pulse quality not yet checked")
    dataset_totals = {}
    activity_counts = Counter()
    participants = defaultdict(set)
    sample_ids = set()
    try:
        with (output / "samples.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            for record in records:
                with np.load(source_path(root, record["file"]), allow_pickle=False) as data:
                    rows, tails = recording_windows(record, data, activities)
                for row in rows:
                    if row["sample_id"] in sample_ids:
                        raise ValueError(f"Duplicate sample ID: {row['sample_id']}")
                    sample_ids.add(row["sample_id"])
                    activity_counts[record["dataset"], row["activity"]] += 1
                writer.writerows(rows)
                handle.flush()
                name = record["dataset"]
                participants[name].add(record["participant_key"])
                total = dataset_totals.setdefault(name, dict(dataset=name, recordings=0, participants=0,
                                                          windows=0, waveform_points=0, unused_tail_seconds=0.0))
                total["recordings"] += 1
                total["participants"] = len(participants[name])
                total["windows"] += len(rows)
                total["waveform_points"] += sum(row["waveform_points"] for row in rows)
                total["unused_tail_seconds"] += tails
                report["recordings"] += 1
                report["windows"] += len(rows)
                report["mixed_activity_windows"] += sum(row["activity"] == "mixed_activity" for row in rows)
                report["unused_tail_seconds"] += tails
                print(f"[{report['recordings']}/{len(records)}] {name}/{record['recording']}: {len(rows)} windows", flush=True)
        write_csv(output / "counts_by_dataset.csv",
                  ["dataset", "recordings", "participants", "windows", "waveform_points", "unused_tail_seconds"],
                  [dataset_totals[key] for key in sorted(dataset_totals)])
        write_csv(output / "counts_by_activity.csv", ["dataset", "activity", "windows"],
                  [dict(dataset=d, activity=a, windows=n) for (d, a), n in sorted(activity_counts.items())])
        (output / "activities.json").write_text(json.dumps(activities, indent=2))
        report["complete"] = True
    finally:
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
