"""Standardize activity-labelled wrist PPG; do not filter or extract features yet."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[2]
ACTIVITIES = (
    "unlabeled", "daily_living_unannotated", "adaptation", "rest", "standing",
    "walking", "jogging", "running", "typing", "reading", "meditation",
    "stress_task", "cycling_low_resistance", "cycling_high_resistance",
)
ACTIVITY_ID = {name: index for index, name in enumerate(ACTIVITIES)}
INDEX_FIELDS = (
    "dataset", "participant", "recording", "file", "activity", "source_activity",
    "start_sample", "stop_sample", "start_seconds", "end_seconds", "samples",
    "valid_samples", "sample_rate_hz",
)


@dataclass
class Recording:
    dataset: str
    participant: str
    name: str
    source: Path
    rate: float
    time: np.ndarray
    ppg: np.ndarray
    valid: np.ndarray
    source_labels: list[str]
    source_ids: np.ndarray
    canonical_labels: list[str]
    metadata: dict = field(default_factory=dict)


def canonical_galaxy(label: str) -> str:
    if label == "baseline" or label.startswith("rest-"):
        return "rest"
    if label.startswith("meditation-"):
        return "meditation"
    if label.startswith(("tsst-", "ssst-")):
        return "stress_task"
    if label in ("keyboard-typing", "mobile-typing"):
        return "typing"
    if label == "screen-reading":
        return "reading"
    if label in ACTIVITY_ID:
        return label
    raise ValueError(f"Unknown Galaxy activity: {label!r}")


def read_events(path: Path, warnings: list | None = None) -> list[tuple[float, float, str]]:
    """Validate ENTER/EXIT pairs; intervals are left-closed, right-open."""
    intervals = []
    opened = None
    last_time = -np.inf
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            time = float(row["timestamp"]) / 1000
            label = row["session"].strip()
            status = row["status"].strip().upper()
            if status != row["status"] and warnings is not None:
                warnings.append({"kind": "event_status_normalized", "original": row["status"],
                                 "normalized": status, "timestamp_seconds": time})
            if not np.isfinite(time) or time < last_time:
                raise ValueError(f"Unordered/nonfinite events: {path}")
            last_time = time
            if status == "ENTER" and opened is None:
                opened = (time, label)
            elif status == "EXIT" and opened is not None:
                start, expected = opened
                if time <= start or (expected != label and canonical_galaxy(expected) != canonical_galaxy(label)):
                    raise ValueError(f"Mismatched/empty event: {path}: {row}")
                if expected != label and warnings is not None:
                    warnings.append({"kind": "same_activity_event_name_mismatch",
                                     "enter_label": expected, "exit_label": label,
                                     "start_seconds": start, "stop_seconds": time})
                intervals.append((start, time, expected))
                opened = None
            else:
                raise ValueError(f"Malformed event sequence: {path}: {row}")
    if opened is not None:
        raise ValueError(f"Unclosed event: {path}: {opened}")
    return intervals


def read_galaxy(path: Path) -> Recording:
    raw = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(1, 2, 3), ndmin=2)
    times, ppg, status = raw.T
    if not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError(f"Galaxy timestamps must increase; do not silently sort: {path}")
    origin = times[0] / 1000
    times = times / 1000 - origin
    labels = ["unlabeled"]
    ids = np.zeros(len(times), dtype=np.uint16)
    event_path = path.parents[1] / "Event.csv"
    if not event_path.exists():
        raise ValueError(f"Missing Galaxy annotations: {event_path}")
    warnings = []
    for start, stop, label in read_events(event_path, warnings):
        if label not in labels:
            labels.append(label)
        left, right = np.searchsorted(times, [start - origin, stop - origin])
        ids[left:right] = labels.index(label)
    # 500 means status reporting is unsupported, not an invalid measurement.
    valid = np.isfinite(ppg) & np.isin(status, [0, 500])
    return Recording(
        "galaxyppg", path.parents[1].name, path.parents[1].name, path, 25.0,
        times, ppg, valid, labels, ids, [canonical_galaxy(s) for s in labels],
        {"time_origin_unix_seconds": origin,
         "annotation_warnings": warnings,
         "sensor_status_counts": dict(Counter(str(int(s)) for s in status)),
         "status_reporting_unsupported_samples": int(np.sum(status == 500))},
    )


def read_wrist(path: Path) -> Recording:
    lines = path.read_text().splitlines()
    record, channels, rate, samples = lines[0].split()[:4]
    channels, samples, rate = int(channels), int(samples), float(rate)
    channel = next(i for i, line in enumerate(lines[1:channels + 1])
                   if line.split()[-1] == "wrist_ppg")
    spec = lines[channel + 1].split()
    if spec[1] != "16" or int(spec[4]) != 0 or int(spec[7]) != 0:
        raise ValueError(f"Unsupported WFDB encoding (expected unskewed format 16): {path}")
    match = re.fullmatch(r"([\d.eE+-]+)(?:\(([\d.eE+-]+)\))?/(.+)", spec[2])
    if match is None:
        raise ValueError(f"Invalid WFDB calibration: {path}")
    gain = float(match[1])
    baseline = float(match[2]) if match[2] is not None else float(spec[4])
    if gain <= 0:
        raise ValueError(f"Invalid WFDB gain: {path}")
    data_path = path.parent / spec[0]
    if any(line.split()[0] != spec[0] for line in lines[1:channels + 1]):
        raise ValueError(f"Expected one interleaved WFDB data file: {path}")
    if data_path.stat().st_size != samples * channels * 2:
        raise ValueError(f"WFDB file size disagrees with header: {data_path}")
    raw = np.memmap(data_path, mode="r", dtype="<i2", shape=(samples, channels))
    adc = np.array(raw[:, channel])
    valid = adc != -32768  # WFDB's format-16 missing-value sentinel.
    ppg = (adc.astype(np.float64) - baseline) / gain
    ppg[~valid] = np.nan
    del raw
    source_label = record.split("_", 1)[1]
    label = {"walk": "walking", "run": "running",
             "low_resistance_bike": "cycling_low_resistance",
             "high_resistance_bike": "cycling_high_resistance"}[source_label]
    return Recording(
        "wrist", record.split("_")[0], record, path, rate,
        np.arange(samples, dtype=np.float64) / rate, ppg, valid,
        [source_label], np.zeros(samples, dtype=np.uint16), [label],
        {"units": match[3], "waveform_calibration": "(ADC - baseline) / gain",
         "timing": "WFDB sample index / header sampling rate"},
    )


def read_wild(path: Path) -> Recording:
    data = loadmat(path, simplify_cells=True, variable_names=["id", "notes", "wrist"])
    trace = data["wrist"]["ppg_g"]
    ppg = np.asarray(trace["v"]).reshape(-1)
    rate = float(trace["fs"])
    participant = str(data["id"])
    notes = data.get("notes", "")
    notes = notes if isinstance(notes, str) else ""
    valid = np.isfinite(ppg)
    exclusions = []
    # Author notes use one-based inclusive MATLAB indices, not seconds.
    for start, stop in re.findall(r"Index\s+(\d+)\s+to\s+(\d+)", notes):
        left, right = int(start) - 1, int(stop)
        if not 0 <= left < right <= len(ppg):
            raise ValueError(f"Invalid author exclusion in {path}: {start}..{stop}")
        valid[left:right] = False
        exclusions.append({"start_sample": left, "stop_sample": right})
    if "should be excluded" in notes and not exclusions:
        raise ValueError(f"Unrecognized author exclusion; inspect notes in {path}")
    return Recording(
        "wildppg", participant, path.stem, path, rate,
        np.arange(len(ppg), dtype=np.float64) / rate, ppg, valid,
        ["daily_living_unannotated"], np.zeros(len(ppg), dtype=np.uint16),
        ["daily_living_unannotated"],
        {"notes": notes, "author_exclusions": exclusions, "channel": "wrist.ppg_g",
         "timing": "synchronized sample index / trace sampling rate"},
    )


def segment_ids(time: np.ndarray, valid: np.ndarray, rate: float) -> np.ndarray:
    """Identify contiguous usable acquisition spans, without filling gaps."""
    starts = np.zeros(len(time), dtype=bool)
    starts[0] = valid[0]
    dt = np.diff(time)
    starts[1:] = valid[1:] & (~valid[:-1] | (dt <= 0) | (dt > 2.5 / rate))
    ids = np.cumsum(starts, dtype=np.int32) - 1
    ids[~valid] = -1
    return ids


def write_recording(record: Recording, output: Path, source_root: Path) -> tuple[dict, list[dict]]:
    size = len(record.ppg)
    if (size == 0 or not np.isfinite(record.rate) or record.rate <= 0
            or any(len(a) != size for a in [record.time, record.valid, record.source_ids])
            or not np.isfinite(record.time).all()):
        raise ValueError(f"Invalid recording arrays: {record.source}")
    canonical = np.array([ACTIVITY_ID[s] for s in record.canonical_labels], dtype=np.uint8)
    activity = canonical[record.source_ids]
    segments = segment_ids(record.time, record.valid, record.rate)
    relative_file = Path("recordings") / record.dataset / f"{record.name}.npz"
    target = output / relative_file
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target, time_seconds=record.time, ppg=record.ppg, valid=record.valid,
        segment_id=segments, activity_id=activity, source_activity_id=record.source_ids,
    )
    edges = np.r_[0, np.flatnonzero(np.diff(record.source_ids) != 0) + 1, size]
    index = []
    for left, right in zip(edges[:-1], edges[1:]):
        source_id = int(record.source_ids[left])
        index.append(dict(
            dataset=record.dataset, participant=record.participant, recording=record.name,
            file=relative_file.as_posix(), activity=record.canonical_labels[source_id],
            source_activity=record.source_labels[source_id], start_sample=int(left),
            stop_sample=int(right), start_seconds=float(record.time[left]),
            end_seconds=float(record.time[right - 1] + 1 / record.rate),
            samples=int(right - left), valid_samples=int(np.sum(record.valid[left:right])),
            sample_rate_hz=record.rate,
        ))
    manifest = dict(
        dataset=record.dataset, participant=record.participant,
        participant_key=f"{record.dataset}:{record.participant}", recording=record.name,
        source=record.source.relative_to(source_root).as_posix(), file=relative_file.as_posix(),
        sample_rate_hz=record.rate, samples=size, valid_samples=int(np.sum(record.valid)),
        segments=int(np.sum(np.r_[True, np.diff(segments) != 0] & (segments >= 0))),
        source_activities=record.source_labels, metadata=record.metadata,
    )
    return manifest, index


def discover(root: Path, dataset: str) -> list[Path]:
    patterns = {
        "galaxyppg": "GalaxyPPG.1/Dataset/*/GalaxyWatch/PPG.csv",
        "wildppg": "WildPPG/data/*.mat",
        "wrist": "WRIST/**/*.hea",
    }
    files = sorted(root.glob(patterns[dataset]))
    if not files:
        raise FileNotFoundError(f"No {dataset} inputs under {root}")
    return files


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT / "data/original_data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/activity_ppg")
    parser.add_argument("--datasets", nargs="+", choices=["galaxyppg", "wildppg", "wrist"],
                        default=["galaxyppg", "wildppg", "wrist"])
    parser.add_argument("--limit-per-dataset", type=int, help="For smoke runs; output is marked partial")
    parser.add_argument("--dry-run", action="store_true", help="List inputs without writing outputs")
    args = parser.parse_args(argv)
    if args.limit_per_dataset is not None and args.limit_per_dataset < 1:
        parser.error("--limit-per-dataset must be positive")
    root = args.input_root.resolve()
    inputs = [(d, p) for d in dict.fromkeys(args.datasets)
              for p in discover(root, d)[:args.limit_per_dataset]]
    for dataset in dict.fromkeys(args.datasets):
        print(f"{dataset}: {sum(d == dataset for d, _ in inputs)} recordings", flush=True)
    if args.dry_run:
        return 0
    output = args.output_dir.resolve()
    # Never overwrite an earlier run, including partially completed runs.
    output.mkdir(parents=True, exist_ok=False)
    (output / "activities.json").write_text(json.dumps(dict(enumerate(ACTIVITIES)), indent=2))
    report = {"schema_version": 1, "complete": False, "input_root": str(root),
              "datasets": list(dict.fromkeys(args.datasets)),
              "limit_per_dataset": args.limit_per_dataset,
              "partial_selection": args.limit_per_dataset is not None,
              "validity_definition": "Finite PPG, supported availability status, author exclusions; NOT pulse quality or medical normality",
              "recordings": 0, "samples": 0, "valid_samples": 0}
    totals = {}
    readers = {"galaxyppg": read_galaxy, "wildppg": read_wild, "wrist": read_wrist}
    try:
        with (output / "manifest.jsonl").open("w", encoding="utf-8") as manifest_file, \
                (output / "activity_index.csv").open("w", encoding="utf-8", newline="") as index_file:
            writer = csv.DictWriter(index_file, fieldnames=INDEX_FIELDS)
            writer.writeheader()
            for dataset, path in inputs:
                print(f"[{report['recordings'] + 1}/{len(inputs)}] {dataset}: {path.relative_to(root)}", flush=True)
                manifest, index = write_recording(readers[dataset](path), output, root)
                manifest_file.write(json.dumps(manifest) + "\n")
                manifest_file.flush()
                writer.writerows(index)
                index_file.flush()
                for row in index:
                    key = (dataset, row["activity"])
                    item = totals.setdefault(key, dict(dataset=dataset, activity=row["activity"],
                                                      samples=0, valid_samples=0, valid_sample_seconds=0.0))
                    for name in ["samples", "valid_samples"]:
                        item[name] += row[name]
                    item["valid_sample_seconds"] += row["valid_samples"] / row["sample_rate_hz"]
                report["recordings"] += 1
                report["samples"] += manifest["samples"]
                report["valid_samples"] += manifest["valid_samples"]
        with (output / "activity_summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["dataset", "activity", "samples", "valid_samples", "valid_sample_seconds"])
            writer.writeheader()
            writer.writerows(totals[key] for key in sorted(totals))
        report["complete"] = True
    finally:
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
