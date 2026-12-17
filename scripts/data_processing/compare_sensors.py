"""Matched WildPPG ECG/PPG experiment with fixed V2 features and tilt cutoffs."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.io import loadmat
from sklearn.ensemble import IsolationForest

from create_ppg_samples import ROOT, write_csv
from prepare_personalized import read_csv, CONTEXTS, CONFIG as PROFILE_CONFIG
from iforest_v2_core import FEATURES, QUALITY, PROFILE_DELAY_SECONDS, stream_features
from evaluate_tilt import choose_ecg_lead
from experiment_iforest_v2 import balanced_weights, score_rows, tilt_features, evaluate_tilt
from experiment.data.ecg.ecg_heart_peak import detect_heartbeats

DEFAULT = ROOT/"data/processed/sensor_comparison"
VARIANTS = ("ppg_paired", "ecg_paired", "ecg_available")


def ecg_rate(signal, times, start, end, fs, segment_start):
    a, b = np.searchsorted(times, [max(segment_start, start-5), end])
    detected = detect_heartbeats(signal[a:b], fs)
    if detected.quality < .55:
        return np.nan, False, detected.quality
    beats = times[a+detected.peak_samples]
    inside = (beats[1:] >= start-1e-7) & (beats[1:] < end-1e-7)
    if not inside.any():
        return np.nan, False, detected.quality
    return float(np.median(60/np.diff(beats)[inside])), True, detected.quality


def initialize(out):
    out.mkdir(parents=True, exist_ok=False)
    previous = json.loads((ROOT/"data/processed/iforest_v2_experiment/protocol.json").read_text())
    protocol = dict(window_seconds=30, stride_seconds=5, feature_names=list(FEATURES),
        n_estimators=128, max_samples=128, random_state=42, target_normal_flag_fraction=.01,
        normal_cohort="WildPPG only; unchanged participant assignment",
        primary="PPG and ECG use identical paired-quality bins for histories, windows, weights and contexts",
        shared_priors="Learned from paired-quality PPG bins of WildPPG training participants only; reused for both sensors",
        secondary="ECG-available windows retain more data and change profile histories; not an isolated sensor comparison",
        ecg_quality_minimum=.55, profile_delay_seconds=PROFILE_DELAY_SECONDS,
        development_sources=previous["development_sources"], final_sources=previous["final_sources"],
        model_selection="None: V2's 30s/128-tree/128-sample configuration is fixed before this comparison",
        limitations=["Same previously examined retrospective tilt partition; not untouched external validation",
                     "Paired quality selection favors readable PPG and can understate full real-world sensor differences",
                     "ECG and PPG beat detectors are unvalidated heuristics, not manual heartbeat annotations",
                     "Same timestamp bins may contain different per-sensor eligible profile updates under the identical bounded updater",
                     "Pressure-based candidate labels are not confirmed faint events"])
    (out/"protocol.json").write_text(json.dumps(protocol, indent=2))


def cache(out):
    if not out.exists(): initialize(out)
    folder = out/"recordings"
    folder.mkdir(exist_ok=True)
    groups = defaultdict(list)
    for row in read_csv(ROOT/"data/processed/iforest_v2/bins.csv"):
        if row["dataset"] == "wildppg": groups[row["source_file"]].append(row)
    records = {r["file"]: r for r in map(json.loads, (ROOT/"data/processed/activity_ppg/manifest.jsonl").read_text().splitlines())}
    for number, (source, rows) in enumerate(sorted(groups.items()), 1):
        dest = folder/(Path(source).stem+".csv")
        if dest.exists():
            assert len(read_csv(dest)) == len(rows)
            print(f"[{number}/{len(groups)}] cached: {source}", flush=True)
            continue
        record = records[source]
        ecg = loadmat(ROOT/"data/original_data"/record["source"], simplify_cells=True,
                      variable_names=["sternum"])["sternum"]["ecg"]
        signal, fs = np.asarray(ecg["v"]).reshape(-1), float(ecg["fs"])
        with np.load(ROOT/"data/processed/activity_ppg"/source) as arrays:
            times, segments = arrays["time_seconds"], arrays["segment_id"]
        if fs != record["sample_rate_hz"] or len(signal) != len(times):
            raise ValueError(f"ECG/PPG alignment mismatch in {source}")
        edges = np.r_[0, np.flatnonzero(np.diff(segments) != 0)+1]
        starts = {int(segments[i]): float(times[i]) for i in edges if segments[i] >= 0}
        assert np.allclose(times, np.arange(len(times))/fs, rtol=0, atol=1e-7)
        result = []
        for index, row in enumerate(rows):
            end = float(row["end_seconds"])
            first = np.searchsorted(times, end-5)
            segment = int(segments[first])
            assert segment >= 0
            rate, valid, quality = ecg_rate(signal, times, end-5, end, fs, starts[segment])
            result.append(dict(source_file=source, participant_key=row["participant_key"],
                split=row["split"], dataset="wildppg", end_seconds=end, context=row["context"],
                ppg_rate_bpm=float(row["rate_bpm"]), ppg_valid=row["valid"] == "True",
                ppg_period_correlation=float(row["period_correlation"]),
                ecg_rate_bpm=rate, ecg_valid=valid, ecg_quality=quality))
            if (index+1) % 3000 == 0: print(f"  {source}: {index+1}/{len(rows)} bins", flush=True)
        # An interrupted recording never leaves a partially complete cache file.
        temporary = dest.with_suffix(".partial.csv")
        write_csv(temporary, list(result[0]), result)
        temporary.replace(dest)
        print(f"[{number}/{len(groups)}] extracted ECG: {source}", flush=True)
    (out/"cache.json").write_text(json.dumps(dict(complete=True, recordings=len(groups),
        bins=sum(len(rows) for rows in groups.values()), ecg_detector="Same detector and .55 quality cutoff as tilt ECG",
        source_bins_sha256=hashlib.sha256((ROOT/"data/processed/iforest_v2/bins.csv").read_bytes()).hexdigest()), indent=2))


def load_bins(out):
    groups = {}
    for path in sorted((out/"recordings").glob("*.csv")):
        rows = read_csv(path)
        for row in rows:
            for key in ["end_seconds", "ppg_rate_bpm", "ecg_rate_bpm", "ecg_quality", "ppg_period_correlation"]:
                row[key] = float(row[key])
            for key in ["ppg_valid", "ecg_valid"]: row[key] = row[key] == "True"
        groups[rows[0]["source_file"]] = rows
    return groups


def shared_priors(groups):
    people = defaultdict(list)
    for rows in groups.values():
        for row in rows:
            if row["split"] == "train" and row["ppg_valid"] and row["ecg_valid"]:
                people[row["context"], row["participant_key"]].append(row["ppg_rate_bpm"])
    global_people = defaultdict(list)
    for (_, person), values in people.items(): global_people[person].extend(values)
    global_medians = [np.median(values) for values in global_people.values()]
    result = {}
    for context in CONTEXTS:
        values = [np.median(v) for (c, _), v in people.items() if c == context and len(v) >= 6]
        local = len(values) >= 3
        chosen = np.asarray(values if local else global_medians, dtype=float)
        center = float(np.median(chosen))
        scale = max(10., float(1.4826*np.median(np.abs(chosen-center))))
        result[context] = dict(mean_bpm=center, scale_bpm=scale, participants=len(values),
                               source="paired training PPG context" if local else "paired training PPG global fallback")
    return result


def selected_bins(rows, variant):
    sensor = "ppg" if variant == "ppg_paired" else "ecg"
    return [dict(row, rate_bpm=row[sensor+"_rate_bpm"],
        valid=(row["ppg_valid"] and row["ecg_valid"]) if variant.endswith("paired") else row["ecg_valid"])
        for row in rows]


def prepare(out, groups, priors):
    report = dict(complete=False, shared_priors=priors, variants={})
    for variant in VARIANTS:
        matrices, metadata = defaultdict(list), defaultdict(list)
        for source, rows in groups.items():
            for row, vector, context, reference in stream_features(selected_bins(rows, variant), priors, 30):
                split = row["split"]
                meta = dict(source_file=source, participant_key=row["participant_key"], dataset="wildppg",
                    end_seconds=row["end_seconds"], window_id=f"{source}:{row['end_seconds']:.6f}",
                    context=context, scorable=vector is not None, vector_index=-1,
                    baseline_bpm=reference[0], scale_bpm=reference[1], eligible_history_seconds=reference[2])
                if vector is not None:
                    meta["vector_index"] = len(matrices[split])
                    matrices[split].append(vector)
                metadata[split].append(meta)
        report["variants"][variant] = {}
        for split in ["train", "val", "test"]:
            folder = out/"splits"/variant/split
            folder.mkdir(parents=True, exist_ok=True)
            X = np.array(matrices[split]).reshape(-1, len(FEATURES))
            np.savez_compressed(folder/"features.npz", X=X, feature_names=np.array(FEATURES))
            write_csv(folder/"metadata.csv", list(metadata[split][0]), metadata[split])
            report["variants"][variant][split] = dict(total=len(metadata[split]), scorable=len(X),
                participants=sorted({r["participant_key"] for r in metadata[split]}),
                scorable_by_context=dict(Counter(r["context"] for r in metadata[split] if r["scorable"])))
    # Common histories must generate identical eligible windows and model-context assignment.
    for split in ["train", "val", "test"]:
        left = read_csv(out/"splits/ppg_paired"/split/"metadata.csv")
        right = read_csv(out/"splits/ecg_paired"/split/"metadata.csv")
        assert [(r["window_id"], r["scorable"], r["context"]) for r in left] == [(r["window_id"], r["scorable"], r["context"]) for r in right]
    report["complete"] = True
    (out/"preparation.json").write_text(json.dumps(report, indent=2))


def arrays(out, variant, split):
    folder = out/"splits"/variant/split
    with np.load(folder/"features.npz") as data: X = data["X"]
    rows = read_csv(folder/"metadata.csv")
    valid = [r for r in rows if r["scorable"] == "True"]
    assert [int(r["vector_index"]) for r in valid] == list(range(len(X)))
    return X, valid, rows


def fit_variant(out, variant, priors):
    X, meta, _ = arrays(out, variant, "train")
    val, val_meta, _ = arrays(out, variant, "val")
    contexts = np.array([r["context"] for r in meta])
    val_contexts = np.array([r["context"] for r in val_meta])
    bundle = dict(features=list(FEATURES), window_seconds=30, stride_seconds=5,
        quality=QUALITY, profile_delay_seconds=PROFILE_DELAY_SECONDS, profile_config=PROFILE_CONFIG,
        population_priors=priors, models={}, thresholds={}, variant=variant,
        comparison_status="Experimental sensor-control diagnostic, not a watch deployment model")
    for context in ["pooled"]+sorted(set(contexts)):
        mask = np.ones(len(X), dtype=bool) if context == "pooled" else contexts == context
        calibration = np.ones(len(val), dtype=bool) if context == "pooled" else val_contexts == context
        if context != "pooled" and (sum(mask) < 128 or sum(calibration) < 30): continue
        forest = IsolationForest(n_estimators=128, max_samples=min(128, sum(mask)), random_state=42, n_jobs=-1)
        forest.fit(X[mask], sample_weight=balanced_weights([r for r, keep in zip(meta, mask) if keep]))
        bundle["models"][context] = forest
        bundle["thresholds"][context] = float(np.quantile(-forest.score_samples(val[calibration]), .99, method="higher"))
    for context in sorted(set(val_contexts)):
        if context not in bundle["thresholds"] and sum(val_contexts == context) >= 30:
            scores = -bundle["models"]["pooled"].score_samples(val[val_contexts == context])
            bundle["thresholds"][context] = float(np.quantile(scores, .99, method="higher"))
    dest = out/"models"/(variant+".joblib")
    dest.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, dest)
    return bundle


def normal_scores(out, bundle, input_variant, split):
    X, meta, all_rows = arrays(out, input_variant, split)
    scores, flags = score_rows(bundle, X, [r["context"] for r in meta])
    result = dict(attempted=len(all_rows), scorable=len(X), flagged=int(sum(flags)),
                  flag_fraction_scorable=float(np.mean(flags)), by_context={})
    for context in sorted({r["context"] for r in meta}):
        mask = np.array([r["context"] == context for r in meta])
        result["by_context"][context] = dict(scorable=int(sum(mask)), flagged=int(sum(flags[mask])))
    return result


def run(out):
    if (out/"report.json").exists(): raise FileExistsError("Comparison already complete")
    cache(out)
    groups = load_bins(out)
    priors = shared_priors(groups)
    prepare(out, groups, priors)
    protocol = json.loads((out/"protocol.json").read_text())
    results, bundles = {}, {}
    cached_tilt = tilt_features(30, priors)
    for variant in VARIANTS:
        bundle = fit_variant(out, variant, priors)
        bundles[variant] = bundle
        normal = normal_scores(out, bundle, variant, "test")
        final, _ = evaluate_tilt(bundle, cached_tilt, set(protocol["final_sources"]))
        all_results, scored = evaluate_tilt(bundle, cached_tilt, set(protocol["final_sources"]+protocol["development_sources"]))
        results[variant] = dict(normal_test=normal, normal_validation=normal_scores(out, bundle, variant, "val"),
            final_tilt=final, all_tilt_descriptive=all_results, thresholds=bundle["thresholds"],
            fitted_contexts=list(bundle["models"]))
        for name, rows in zip(["stream", "exact", "controls"], scored):
            clean = [{k: v for k, v in r.items() if k != "vector"} for r in rows]
            write_csv(out/f"{variant}_tilt_{name}.csv", list(clean[0]), clean)
        print(json.dumps(dict(variant=variant, final_tilt=final, normal_test=normal)), flush=True)
    assert set(bundles["ppg_paired"]["models"]) == set(bundles["ecg_paired"]["models"])
    cross = {model: {sensor: normal_scores(out, bundles[model], sensor, "test")
                    for sensor in ["ppg_paired", "ecg_paired"]}
             for model in ["ppg_paired", "ecg_paired"]}
    report = dict(complete=True, protocol=protocol,
        preparation=json.loads((out/"preparation.json").read_text()), results=results,
        matched_normal_test_cross_sensor=cross,
        existing_all_dataset_v2_reference=json.loads((ROOT/"data/processed/iforest_v2_experiment/report.json").read_text())["final_tilt"])
    (out/"report.json").write_text(json.dumps(report, indent=2))
    print("Saved comparison:", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT)
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    (cache if args.cache_only else run)(args.output_dir.resolve())
