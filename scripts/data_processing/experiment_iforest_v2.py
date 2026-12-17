"""Normal-only forest fitting, validation calibration, development selection and final tilt test."""

from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from create_ppg_samples import ROOT, write_csv
from prepare_personalized import read_csv, CONFIG as PROFILE_CONFIG
from extract_features_and_split import DETECTOR
from iforest_v2_core import FEATURES, QUALITY, PROFILE_DELAY_SECONDS, stream_features, compact_features, DelayedProfile

DATA = ROOT/"data/processed/iforest_v2"
OUT = ROOT/"data/processed/iforest_v2_experiment"
ARTIFACTS = ROOT/"model/artifacts/v2"


def load_normal(seconds, split):
    folder = DATA/f"{seconds}s"/split
    with np.load(folder/"features.npz") as d: X = d["X"]
    meta = read_csv(folder/"metadata.csv")
    valid = [r for r in meta if r["scorable"] == "True"]
    assert [int(r["vector_index"]) for r in valid] == list(range(len(X)))
    return X, valid, meta


def balanced_weights(meta):
    counts = Counter(r["participant_key"] for r in meta)
    people = defaultdict(set)
    for r in meta: people[r["dataset"]].add(r["participant_key"])
    w = np.array([1/(counts[r["participant_key"]]*len(people[r["dataset"]])) for r in meta])
    return w/w.mean()


def score_rows(bundle, X, contexts):
    scores, thresholds = np.zeros(len(X)), np.zeros(len(X))
    for context in sorted(set(contexts)):
        mask = np.array([c == context for c in contexts])
        key = context if context in bundle["models"] else "pooled"
        scores[mask] = -bundle["models"][key].score_samples(X[mask])
        thresholds[mask] = bundle["thresholds"].get(context, bundle["thresholds"]["pooled"])
    return scores, scores > thresholds


def train(seconds, max_samples, protocol):
    X, train_meta, _ = load_normal(seconds, "train")
    val, val_meta, _ = load_normal(seconds, "val")
    bundle = dict(schema_version=3, features=list(FEATURES), window_seconds=seconds, stride_seconds=5,
        quality=QUALITY, profile_delay_seconds=PROFILE_DELAY_SECONDS, models={}, thresholds={},
        population_priors=json.loads((DATA/"population_priors.json").read_text()),
        protocol_sha256=hashlib.sha256((OUT/"protocol.json").read_bytes()).hexdigest(),
        motion_rules=json.loads((ROOT/"data/processed/personalized/motion_rules.json").read_text()),
        profile_config=PROFILE_CONFIG, pulse_detector=DETECTOR,
        data_fingerprints={f"{split}/{name}": hashlib.sha256((DATA/f"{seconds}s"/split/name).read_bytes()).hexdigest()
                           for split in ["train", "val", "test"] for name in ["features.npz", "metadata.csv"]},
        status="experimental_candidate_not_production_validated",
        notes="Experimental PPG-trained model; ECG tilt transfer and quality coverage require further validation")
    train_context = np.array([r["context"] for r in train_meta])
    val_context = np.array([r["context"] for r in val_meta])
    for context in ["pooled"]+sorted(set(train_context)):
        mask = np.ones(len(X), dtype=bool) if context == "pooled" else train_context == context
        calibration = np.ones(len(val), dtype=bool) if context == "pooled" else val_context == context
        if context != "pooled" and (sum(mask) < 128 or sum(calibration) < 30): continue
        selected_meta = [r for r, keep in zip(train_meta, mask) if keep]
        forest = IsolationForest(n_estimators=protocol["n_estimators"], max_samples=min(max_samples, sum(mask)),
                                 random_state=42, n_jobs=-1)
        forest.fit(X[mask], sample_weight=balanced_weights(selected_meta))
        bundle["models"][context] = forest
        scores = -forest.score_samples(val[calibration])
        bundle["thresholds"][context] = float(np.quantile(scores, .99, method="higher"))
    for context in sorted(set(val_context)):
        if context not in bundle["thresholds"] and sum(val_context == context) >= 30:
            scores = -bundle["models"]["pooled"].score_samples(val[val_context == context])
            bundle["thresholds"][context] = float(np.quantile(scores, .99, method="higher"))
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, ARTIFACTS/f"candidate_{seconds}s_{max_samples}.joblib")
    return bundle


def normal_metrics(bundle, split):
    X, valid, all_meta = load_normal(bundle["window_seconds"], split)
    scores, flags = score_rows(bundle, X, [r["context"] for r in valid])
    result = dict(total=len(all_meta), scorable=len(valid), coverage=len(valid)/len(all_meta),
                  flagged=int(sum(flags)), flag_fraction_scorable=float(np.mean(flags)), by_context={})
    indexed_flags = {int(r["vector_index"]): bool(flag) for r, flag in zip(valid, flags)}
    previous_source, previous_end, streak, episodes = None, None, 0, 0
    for row in all_meta:
        end = float(row["end_seconds"])
        contiguous = row["source_file"] == previous_source and abs(end-previous_end-5) < 1e-5
        if not contiguous: streak = 0
        flag = row["scorable"] == "True" and indexed_flags.get(int(row["vector_index"]), False)
        streak = streak+1 if flag else 0
        episodes += int(streak == 3)
        previous_source, previous_end = row["source_file"], end
    result["three_consecutive_flag_episodes"] = episodes
    result["observed_hours"] = len(all_meta)*5/3600
    result["scorable_hours"] = len(valid)*5/3600
    for context in sorted({r["context"] for r in all_meta}):
        ids = [i for i, r in enumerate(valid) if r["context"] == context]
        total = sum(r["context"] == context for r in all_meta)
        result["by_context"][context] = dict(total=total, scorable=len(ids), flagged=int(sum(flags[ids])),
            flag_fraction_scorable=float(np.mean(flags[ids])) if ids else None)
    return result


def tilt_features(seconds, priors):
    rows = read_csv(OUT/"tilt_bins.csv")
    groups = defaultdict(list)
    for r in rows:
        r.update(end_seconds=float(r["end_seconds"]), valid=r["valid"] == "True", rate_bpm=float(r["rate_bpm"]))
        groups[r["source_file"]].append(r)
    probes = defaultdict(list)
    for r in read_csv(OUT/"tilt_probes.csv"):
        probes[r["source_file"]].append(r)
    streams, exact = [], []
    for source, bins in groups.items():
        # Independent replay for each duration shares identical delayed update policy.
        snapshots = {}
        profile = DelayedProfile(priors)
        probe_endpoints = sorted({float(p["end_seconds"]) for p in probes[source]})
        probe_index = 0
        for row in bins:
            end = row["end_seconds"]
            # Snapshot at arbitrary probe times before the next grid observation.
            while probe_index < len(probe_endpoints) and probe_endpoints[probe_index] < end-1e-7:
                cutoff = probe_endpoints[probe_index]
                snapshots[cutoff] = copy.deepcopy(profile).reference("low", cutoff)
                probe_index += 1
            reference = profile.reference("low", end)
            if probe_index < len(probe_endpoints) and abs(probe_endpoints[probe_index]-end) < 1e-7:
                snapshots[probe_endpoints[probe_index]] = reference
                probe_index += 1
            if row["valid"]: profile.observe("low", row["rate_bpm"], end)
        while probe_index < len(probe_endpoints):
            cutoff = probe_endpoints[probe_index]
            snapshots[cutoff] = copy.deepcopy(profile).reference("low", cutoff)
            probe_index += 1
        for row, vector, context, reference in stream_features(bins, priors, seconds):
            streams.append(dict(source_file=source, end_seconds=row["end_seconds"], context=context,
                scorable=vector is not None, vector=vector,
                baseline_bpm=reference[0], scale_bpm=reference[1]))
        for row in probes[source]:
            rates = np.array(json.loads(row["rates"]))[-seconds//5:]
            valid = all(json.loads(row["valid_bins"])[-seconds//5:])
            reference = snapshots[float(row["end_seconds"])]
            vector = compact_features(rates, reference[0], reference[1]) if valid else None
            exact.append(dict(source_file=source, sample_file=row["sample_file"], end_seconds=float(row["end_seconds"]),
                lead_seconds=int(row["lead_seconds"]), candidate_seconds=float(row["candidate_seconds"]),
                candidate_signals=row["candidate_signals"], context="low", scorable=valid, vector=vector,
                baseline_bpm=reference[0], scale_bpm=reference[1]))
    return streams, exact


def evaluate_tilt(bundle, cached, sources):
    stream, exact = cached
    stream = [dict(r) for r in stream if r["source_file"] in sources]
    exact = [dict(r) for r in exact if r["source_file"] in sources]
    for rows in [stream, exact]:
        valid = [r for r in rows if r["scorable"]]
        X = np.array([r["vector"] for r in valid]).reshape(-1, len(FEATURES))
        scores, flags = score_rows(bundle, X, [r["context"] for r in valid])
        for r in rows: r.update(score=None, flagged=False)
        for r, score, flag in zip(valid, scores, flags): r.update(score=float(score), flagged=bool(flag))
    by_source = defaultdict(list)
    for r in stream: by_source[r["source_file"]].append(r)
    for rows in by_source.values():
        streak = 0
        for r in rows:
            streak = streak+1 if r["flagged"] else 0
            r["persistent_flag"] = streak >= 3
    result = dict(exact={}, events=0, events_with_any_flag_last30=0, events_with_3flags_last30=0)
    for lead in [10, 5]:
        subset = [r for r in exact if r["lead_seconds"] == lead]
        result["exact"][str(lead)] = dict(total=len(subset), scorable=sum(r["scorable"] for r in subset),
            flagged=sum(r["flagged"] for r in subset), flag_fraction_all=sum(r["flagged"] for r in subset)/len(subset))
        result["exact"][str(lead)]["includes_hr"] = dict(total=sum("heart rate" in r["candidate_signals"] for r in subset),
            flagged=sum(r["flagged"] and "heart rate" in r["candidate_signals"] for r in subset))
    for event in [r for r in exact if r["lead_seconds"] == 5]:
        recent = [r for r in by_source[event["source_file"]] if event["candidate_seconds"]-30 <= r["end_seconds"] < event["candidate_seconds"]]
        result["events"] += 1
        result["events_with_any_flag_last30"] += int(any(r["flagged"] for r in recent))
        result["events_with_3flags_last30"] += int(any(r["persistent_flag"] for r in recent))
    controls = []
    for c in read_csv(OUT/"tilt_controls.csv"):
        if c["source_recording"] not in sources: continue
        matching = [r for r in by_source[c["source_recording"]] if r["end_seconds"] == float(c["end_seconds"])]
        assert len(matching) == 1
        controls.append(dict(matching[0], sample_file=c["sample_file"]))
    result["controls"] = dict(total=len(controls), scorable=sum(r["scorable"] for r in controls), flagged=sum(r["flagged"] for r in controls))
    lookup = {(r["source_file"], r["end_seconds"]): r for r in stream}
    available = []
    for row in read_csv(ROOT.parent/"faint_alert/data/tilt_data_classes/manifest.csv"):
        if row["class"] == "0" and row["source_recording"] in sources:
            scored = lookup.get((row["source_recording"], float(row["end_seconds_exclusive"])))
            if scored is not None: available.append(scored)
    result["all_available_pre_marker_class0"] = dict(total=len(available),
        scorable=sum(r["scorable"] for r in available), flagged=sum(r["flagged"] for r in available),
        note="All class0 clip cutoffs covered by the cached pre-marker source histories; provisional controls")
    return result, (stream, exact, controls)


def baseline_metrics(sources):
    previous = ROOT/"data/processed/tilt_near_event"
    probes = [r for r in read_csv(previous/"exact_probes.csv") if r["source_recording"] in sources]
    controls = [r for r in read_csv(previous/"controls.csv") if r["source_recording"] in sources]
    return dict(exact={str(lead):dict(total=sum(r["lead_seconds"] == str(lead) for r in probes),
        flagged=sum(r["lead_seconds"] == str(lead) and r["flagged"] == "True" for r in probes)) for lead in [10, 5]},
        controls=dict(total=len(controls), flagged=sum(r["flagged"] == "True" for r in controls)))


def paired_class0_metrics(new_stream, protocol):
    original = {(r["source_recording"], float(r["end_seconds"])): r
                for r in read_csv(ROOT/"data/processed/tilt_near_event/stream.csv")}
    current = {(r["source_file"], float(r["end_seconds"])): r for r in new_stream}
    manifest = read_csv(ROOT.parent/"faint_alert/data/tilt_data_classes/manifest.csv")
    result = {}
    for tag, sources in [("final", set(protocol["final_sources"])),
                         ("all", set(protocol["final_sources"]+protocol["development_sources"]))]:
        keys = [(r["source_recording"], float(r["end_seconds_exclusive"])) for r in manifest
                if r["class"] == "0" and r["source_recording"] in sources]
        common = [key for key in keys if key in original and key in current]
        groups = {}
        for label, lookup in [("original", original), ("v2", current)]:
            selected = [lookup[key] for key in common]
            groups[label] = dict(total=len(selected),
                scorable=sum(str(r["scorable"]) == "True" for r in selected),
                flagged=sum(str(r["flagged"]) == "True" for r in selected))
        result["broad_class0_paired_"+tag] = groups
    return result


def test_selected():
    """Rescore the fixed selected model; never fit, select a model or recalibrate."""
    path = OUT/"report.json"
    report = json.loads(path.read_text())
    protocol = report["protocol"]
    bundle = joblib.load(ARTIFACTS/"isolation_forest.joblib")
    assert bundle["features"] == list(FEATURES) and bundle["quality"] == QUALITY
    assert bundle["profile_delay_seconds"] == PROFILE_DELAY_SECONDS and bundle["profile_config"] == PROFILE_CONFIG
    for relative, expected in bundle.get("data_fingerprints", {}).items():
        assert hashlib.sha256((DATA/f"{bundle['window_seconds']}s"/relative).read_bytes()).hexdigest() == expected
    cached = tilt_features(bundle["window_seconds"], bundle["population_priors"])
    for key, sources in [("final_tilt", protocol["final_sources"]),
                         ("all_tilt_descriptive", protocol["development_sources"]+protocol["final_sources"])]:
        report[key], rows = evaluate_tilt(bundle, cached, set(sources))
        if key == "all_tilt_descriptive":
            for name, data in zip(["tilt_stream.csv", "tilt_exact.csv", "tilt_controls_scored.csv"], rows):
                clean = [{k: v for k, v in r.items() if k != "vector"} for r in data]
                write_csv(OUT/name, list(clean[0]), clean)
    report["normal_test"] = normal_metrics(bundle, "test")
    report["selected"]["normal_validation"] = normal_metrics(bundle, "val")
    report["selected_model_sha256"] = hashlib.sha256((ARTIFACTS/"isolation_forest.joblib").read_bytes()).hexdigest()
    report["deployment_status"] = "Experimental: limited normal PPG coverage; original model preserved"
    report.update(paired_class0_metrics(rows[0], protocol))
    assert hashlib.sha256((ROOT/"model/artifacts/isolation_forest.joblib").read_bytes()).hexdigest() == protocol["baseline_model_sha256"]
    path.write_text(json.dumps(report, indent=2))
    return report


def run():
    if (OUT/"report.json").exists(): raise FileExistsError("Experiment already complete")
    assert json.loads((DATA/"report.json").read_text())["complete"]
    assert json.loads((OUT/"tilt_cache.json").read_text())["complete"]
    protocol = json.loads((OUT/"protocol.json").read_text())
    candidates, caches = [], {}
    for seconds in protocol["window_seconds"]:
        priors = json.loads((DATA/"population_priors.json").read_text())
        caches[seconds] = tilt_features(seconds, priors)
        for max_samples in protocol["max_samples"]:
            bundle = train(seconds, max_samples, protocol)
            dev, _ = evaluate_tilt(bundle, caches[seconds], set(protocol["development_sources"]))
            utility = np.mean([v["flag_fraction_all"] for v in dev["exact"].values()])-dev["controls"]["flagged"]/dev["controls"]["total"]
            candidate = dict(window_seconds=seconds, max_samples=max_samples, development=dev,
                             normal_validation=normal_metrics(bundle, "val"), selection_utility=float(utility))
            candidates.append(candidate)
            print(json.dumps(candidate), flush=True)
    # Selection is fixed before any candidate is evaluated on final recordings.
    selected = max(candidates, key=lambda c: (c["selection_utility"], -c["window_seconds"], -c["max_samples"]))
    (OUT/"development_selection.json").write_text(json.dumps(dict(candidates=candidates, selected=selected), indent=2))
    bundle = joblib.load(ARTIFACTS/f"candidate_{selected['window_seconds']}s_{selected['max_samples']}.joblib")
    joblib.dump(bundle, ARTIFACTS/"isolation_forest.joblib")
    final, rows = evaluate_tilt(bundle, caches[selected["window_seconds"]], set(protocol["final_sources"]))
    all_results, all_rows = evaluate_tilt(bundle, caches[selected["window_seconds"]], set(protocol["final_sources"]+protocol["development_sources"]))
    for name, data in zip(["tilt_stream.csv", "tilt_exact.csv", "tilt_controls_scored.csv"], all_rows):
        clean = [{k: v for k, v in r.items() if k != "vector"} for r in data]
        write_csv(OUT/name, list(clean[0]), clean)
    report = dict(complete=True, protocol=protocol, selected=selected, final_tilt=final,
        all_tilt_descriptive=all_results, normal_test=normal_metrics(bundle, "test"),
        baseline_final=baseline_metrics(set(protocol["final_sources"])),
        baseline_all=baseline_metrics(set(protocol["final_sources"]+protocol["development_sources"])),
        quality_audit=json.loads((OUT/"ppg_ecg_audit.json").read_text()),
        model_path=str(ARTIFACTS/"isolation_forest.joblib"),
        limitations=["Retrospective partition after earlier aggregate inspection; independent prospective replication still needed",
                     "Provisional waveform-rule labels, pressure-only markers may have no pre-marker rate anomaly",
                     "ECG-to-PPG transfer unvalidated; PPG quality gate coverage must accompany normal flag metrics",
                     "Three consecutive flags are descriptive, not a validated vibration policy",
                     "No target watch timing or export benchmark"])
    report.update(paired_class0_metrics(all_rows[0], protocol))
    report["deployment_status"] = "Experimental: limited normal PPG coverage; original model preserved"
    assert hashlib.sha256((ROOT/"model/artifacts/isolation_forest.joblib").read_bytes()).hexdigest() == protocol["baseline_model_sha256"]
    (OUT/"report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__": run()
