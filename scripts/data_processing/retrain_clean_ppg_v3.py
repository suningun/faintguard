"""Rebuild PPG-only bins with frozen cleaning, then fit and evaluate fixed V2 forests."""

from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from create_ppg_samples import ROOT, write_csv
from prepare_personalized import read_csv
from prepare_iforest_v2 import learn_priors
from iforest_v2_core import FEATURES, stream_features
from compare_sensors import fit_variant, normal_scores
from experiment_iforest_v2 import tilt_features, evaluate_tilt
from pulse_cleaning_v3 import CONFIG, GATES, clean_segments, metrics, accepts, motion_overlap
from extract_features_and_split import RejectedWindow
from investigate_pulses_v3 import OUT


def clean_recording(job):
    source, rows, fs, settings = job
    dest = OUT/"recordings_clean"/Path(source).parent.name/(Path(source).stem+".csv")
    if dest.exists(): return source, len(read_csv(dest)), "cached"
    with threadpool_limits(limits=1):
        with np.load(ROOT/"data/processed/activity_ppg"/source) as d:
            t, raw, segments = d["time_seconds"], d["ppg"], d["segment_id"]
        filtered = clean_segments(raw, segments, fs)
        edges = np.r_[0, np.flatnonzero(np.diff(segments) != 0)+1]
        starts = {int(segments[i]): t[i] for i in edges if segments[i] >= 0}
        mt, acceleration = None, None
        if settings["veto"]:
            path = ROOT/"data/processed/personalized/recordings"/Path(source).parent.name/(Path(source).stem+"_motion.npz")
            with np.load(path) as d: mt, acceleration = d["time_seconds"], d["acceleration_g"]
        result = []
        for index, row in enumerate(rows):
            end = float(row["end_seconds"])
            segment = int(segments[np.searchsorted(t, end-5)])
            lo, hi = np.searchsorted(t, [max(starts[segment], end-10), end])
            r = {key: row[key] for key in ["source_file", "participant_key", "dataset", "split", "end_seconds", "context"]}
            r.update(old_rate_bpm=float(row["rate_bpm"]), old_valid=row["valid"] == "True",
                rate_bpm=np.nan, valid=False, agreement=0., template=0., period=-1., spectral=0.,
                motion_overlap=0., motion_rms_g=0., reason="")
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    values = metrics(t[lo:hi], filtered[lo:hi], end-5, end, fs)
                r.update(**{key: values[key] for key in ["rate_bpm", "agreement", "template", "period", "spectral"]})
                overlap, rms = (motion_overlap(t[lo:hi], filtered[lo:hi], mt, acceleration, end-5, end)
                                if settings["veto"] else (0., 0.))
                r.update(motion_overlap=overlap, motion_rms_g=rms,
                    valid=accepts(values, settings["gate"], overlap, rms, settings["veto"]))
                if not r["valid"]: r["reason"] = "waveform_or_motion_quality"
            except (RejectedWindow, ValueError, IndexError, ZeroDivisionError) as error:
                r["reason"] = str(error)
            result.append(r)
        dest.parent.mkdir(parents=True, exist_ok=True)
        temporary = dest.with_suffix(".partial.csv")
        write_csv(temporary, list(result[0]), result)
        temporary.replace(dest)
    return source, len(result), sum(r["valid"] for r in result)


def load_clean():
    groups = {}
    for p in sorted((OUT/"recordings_clean").glob("*/*.csv")):
        rows = read_csv(p)
        for row in rows:
            row["end_seconds"], row["rate_bpm"] = float(row["end_seconds"]), float(row["rate_bpm"])
            row["valid"] = row["valid"] == "True"
        groups[rows[0]["source_file"]] = rows
    return groups


def prepare(workers=3):
    if (OUT/"preparation.json").exists(): return json.loads((OUT/"preparation.json").read_text())
    settings = json.loads((OUT/"audit_motion.json").read_text())["settings"]
    records = {r["file"]: r for r in map(json.loads, (ROOT/"data/processed/activity_ppg/manifest.jsonl").read_text().splitlines())}
    groups = defaultdict(list)
    for row in read_csv(ROOT/"data/processed/iforest_v2/bins.csv"): groups[row["source_file"]].append(row)
    jobs = [(source, rows, records[source]["sample_rate_hz"], settings) for source, rows in sorted(groups.items())]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(clean_recording, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            print(f"[{i}/{len(jobs)}] cleaned: {future.result()}", flush=True)
    groups = load_clean()
    rows = [r for values in groups.values() for r in values]
    priors = learn_priors(rows)
    (OUT/"population_priors.json").write_text(json.dumps(priors, indent=2))
    matrices, meta = defaultdict(list), defaultdict(list)
    for source, bins in groups.items():
        for row, vector, context, reference in stream_features(bins, priors, 30):
            split = row["split"]
            metadata = dict(source_file=source, participant_key=row["participant_key"], dataset=row["dataset"],
                end_seconds=row["end_seconds"], context=context, scorable=vector is not None, vector_index=-1,
                baseline_bpm=reference[0], scale_bpm=reference[1], eligible_history_seconds=reference[2])
            if vector is not None:
                metadata["vector_index"] = len(matrices[split])
                matrices[split].append(vector)
            meta[split].append(metadata)
    report = dict(complete=True, cleaning_config=CONFIG, quality=settings,
        features=list(FEATURES), window_seconds=30, stride_seconds=5,
        selection_sha256=hashlib.sha256((OUT/"audit_motion.json").read_bytes()).hexdigest(), splits={})
    for split in ["train", "val", "test"]:
        folder = OUT/"splits/ppg_cleaned"/split
        folder.mkdir(parents=True, exist_ok=True)
        X = np.array(matrices[split]).reshape(-1, len(FEATURES))
        np.savez_compressed(folder/"features.npz", X=X, feature_names=np.array(FEATURES))
        write_csv(folder/"metadata.csv", list(meta[split][0]), meta[split])
        report["splits"][split] = dict(total=len(meta[split]), scorable=len(X),
            participants=sorted({r["participant_key"] for r in meta[split]}),
            scorable_contexts=dict(Counter(r["context"] for r in meta[split] if r["scorable"])))
    (OUT/"preparation.json").write_text(json.dumps(report, indent=2))
    return report


def train():
    assert json.loads((OUT/"preparation.json").read_text())["complete"]
    priors = json.loads((OUT/"population_priors.json").read_text())
    bundle = fit_variant(OUT, "ppg_cleaned", priors)
    settings = json.loads((OUT/"preparation.json").read_text())["quality"]
    bundle.update(cleaning_config=CONFIG, quality=dict(settings, thresholds=GATES[settings["gate"]],
        motion_rms_threshold_g=.02, motion_spectral_overlap_threshold=.8),
        cleaning_source_sha256=hashlib.sha256(Path(__file__).with_name("pulse_cleaning_v3.py").read_bytes()).hexdigest(),
        data_fingerprints={f"{split}/{name}":hashlib.sha256((OUT/"splits/ppg_cleaned"/split/name).read_bytes()).hexdigest()
                           for split in ["train", "val", "test"] for name in ["features.npz", "metadata.csv"]},
        comparison_status="Experimental cleaned PPG candidate, not clinical validation", neurokit_version="0.3.0")
    joblib.dump(bundle, OUT/"models/ppg_cleaned.joblib")
    dest = ROOT/"model/artifacts/v3"
    dest.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, dest/"isolation_forest.joblib")
    return bundle


def test(bundle=None):
    bundle = bundle or joblib.load(OUT/"models/ppg_cleaned.joblib")
    if "cleaning_source_sha256" in bundle:
        assert hashlib.sha256(Path(__file__).with_name("pulse_cleaning_v3.py").read_bytes()).hexdigest() == bundle["cleaning_source_sha256"]
    for name, digest in bundle.get("data_fingerprints", {}).items():
        assert hashlib.sha256((OUT/"splits/ppg_cleaned"/name).read_bytes()).hexdigest() == digest
    previous = json.loads((ROOT/"data/processed/iforest_v2_experiment/report.json").read_text())
    protocol = previous["protocol"]
    cached = tilt_features(30, bundle["population_priors"])
    final, _ = evaluate_tilt(bundle, cached, set(protocol["final_sources"]))
    all_results, data = evaluate_tilt(bundle, cached, set(protocol["final_sources"]+protocol["development_sources"]))
    for name, rows in zip(["stream", "exact", "controls"], data):
        clean = [{k: v for k, v in row.items() if k != "vector"} for row in rows]
        write_csv(OUT/("tilt_"+name+".csv"), list(clean[0]), clean)
    results = dict(complete=True, selected_cleaning=json.loads((OUT/"audit_motion.json").read_text()),
        preparation=json.loads((OUT/"preparation.json").read_text()),
        normal_validation=normal_scores(OUT, bundle, "ppg_cleaned", "val"),
        normal_test=normal_scores(OUT, bundle, "ppg_cleaned", "test"),
        final_tilt=final, all_tilt_descriptive=all_results,
        previous_v2=dict(final_tilt=previous["final_tilt"], normal_test=previous["normal_test"], all_tilt_descriptive=previous["all_tilt_descriptive"]),
        limitations=["Cleaning selected on normal train/validation agreement, not tilt labels",
                     "Heuristic pulse and ECG quality; not manual beat annotations",
                     "Original participant splits and previously examined tilt recording partition preserved",
                     "Tilt ECG pulse extraction and 11-feature model settings unchanged; population priors rebuilt on clean PPG",
                     "Unknown signals are not normal predictions; no production promotion"])
    results["baseline_v2_sha256"] = hashlib.sha256((ROOT/"model/artifacts/v2/isolation_forest.joblib").read_bytes()).hexdigest()
    results["model_sha256"] = hashlib.sha256((OUT/"models/ppg_cleaned.joblib").read_bytes()).hexdigest()
    assert results["baseline_v2_sha256"] == previous["selected_model_sha256"]
    (OUT/"report.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    if (OUT/"report.json").exists(): raise FileExistsError("V3 report already exists")
    prepare()
    print(json.dumps(test(train()), indent=2))
