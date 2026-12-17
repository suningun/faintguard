"""Cache PPG-only quality-reviewed bins and five-second sliding feature splits."""

import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path

import numpy as np

from create_ppg_samples import ROOT, write_csv
from extract_features_and_split import filter_segments, RejectedWindow
from prepare_personalized import read_csv, CONTEXTS
from iforest_v2_core import QUALITY, FEATURES, stream_features, ppg_bin


def learn_priors(rows):
    grouped = defaultdict(list)
    for r in rows:
        if r["split"] == "train" and r["valid"]:
            grouped[r["context"], r["participant_key"]].append(r["rate_bpm"])
    fallback = json.loads((ROOT/"data/processed/personalized/population_priors.json").read_text())["contexts"]
    result = {}
    for context in CONTEXTS:
        values = [np.median(v) for (c, _), v in grouped.items() if c == context and len(v) >= 6]
        if len(values) >= 3:
            center = np.median(values)
            scale = max(10., 1.4826*np.median(np.abs(values-center)))
            result[context] = dict(mean_bpm=float(center), scale_bpm=float(scale), participants=len(values))
        else:
            result[context] = fallback[context]
    return result


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    groups = defaultdict(list)
    for split in ["train", "val", "test"]:
        for row in read_csv(ROOT/f"data/{split}/metadata.csv"):
            groups[row["source_file"]].append(dict(row, split=split))
    recordings = {r["file"]: r for r in map(json.loads, (ROOT/"data/processed/activity_ppg/manifest.jsonl").read_text().splitlines())}
    rows = []
    for number, (source, metadata) in enumerate(sorted(groups.items()), 1):
        with np.load(ROOT/"data/processed/activity_ppg"/source) as data:
            t, signal, segment = data["time_seconds"], data["ppg"], data["segment_id"]
        fs = recordings[source]["sample_rate_hz"]
        filtered, starts = filter_segments(signal, segment, fs)
        for window in sorted(metadata, key=lambda r: float(r["start_seconds"])):
            contexts = json.loads(window["contexts"])
            start = float(window["start_seconds"])
            segment_start = t[starts[int(window["segment_id"])]]
            for bin_index, context in enumerate(contexts):
                a, end = start+bin_index*5, start+(bin_index+1)*5
                row = dict(source_file=source, participant_key=window["participant_key"], dataset=window["dataset"],
                           split=window["split"], end_seconds=end, context=context,
                           rate_bpm=float("nan"), period_correlation=-1., valid=False, reason="")
                try:
                    # Do not let pulse detection cross an acquisition discontinuity.
                    left = max(segment_start, a-5)
                    lo, hi = np.searchsorted(t, [left, end])
                    rate, quality = ppg_bin(t[lo:hi], filtered[lo:hi], a, end, fs)
                    row.update(rate_bpm=rate, period_correlation=quality,
                               valid=quality >= QUALITY["minimum_period_correlation"],
                               reason="" if quality >= QUALITY["minimum_period_correlation"] else "low_period_agreement")
                except RejectedWindow as error:
                    row["reason"] = str(error)
                rows.append(row)
        print(f"[{number}/{len(groups)}] quality bins: {source}", flush=True)
    write_csv(out/"bins.csv", list(rows[0]), rows)
    priors = learn_priors(rows)
    (out/"population_priors.json").write_text(json.dumps(priors, indent=2))
    per_recording = defaultdict(list)
    for row in rows: per_recording[row["source_file"]].append(row)
    report = dict(complete=False, stride_seconds=5, quality=QUALITY, features=list(FEATURES),
                  source="Existing participant assignment and motion metadata; raw PPG re-extracted without ECG",
                  quality_bins={s: dict(total=sum(r["split"] == s for r in rows),
                      valid=sum(r["split"] == s and r["valid"] for r in rows)) for s in ["train", "val", "test"]}, windows={})
    for seconds in [15, 30, 60]:
        arrays, metadata = defaultdict(list), defaultdict(list)
        for source, bins in per_recording.items():
            for row, vector, context, reference in stream_features(bins, priors, seconds):
                meta = dict(source_file=source, participant_key=row["participant_key"], dataset=row["dataset"],
                            end_seconds=row["end_seconds"], context=context, scorable=vector is not None,
                            baseline_bpm=reference[0], scale_bpm=reference[1], eligible_history_seconds=reference[2], vector_index=-1)
                if vector is not None:
                    meta["vector_index"] = len(arrays[row["split"]])
                    arrays[row["split"]].append(vector)
                metadata[row["split"]].append(meta)
        report["windows"][str(seconds)] = {}
        for split in ["train", "val", "test"]:
            folder = out/f"{seconds}s"/split
            folder.mkdir(parents=True)
            X = np.array(arrays[split]).reshape(-1, len(FEATURES))
            np.savez_compressed(folder/"features.npz", X=X, feature_names=np.array(FEATURES))
            write_csv(folder/"metadata.csv", list(metadata[split][0]), metadata[split])
            report["windows"][str(seconds)][split] = dict(total=len(metadata[split]), scorable=len(X),
                by_context=dict(Counter(r["context"] for r in metadata[split] if r["scorable"])))
    report["complete"] = True
    (out/"report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"data/processed/iforest_v2")
    prepare(parser.parse_args().output_dir.resolve())
