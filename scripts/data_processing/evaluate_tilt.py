"""Frozen-model tilt ECG diagnostic; motion context is an explicit assumption."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np

from create_ppg_samples import ROOT, write_csv
from extract_features_and_split import RejectedWindow, features_from_beats
from prepare_personalized import CONFIG, NAMES, PersonalProfile

ANALYSIS = ROOT.parent / "faint_alert"
sys.path.insert(0, str(ANALYSIS))
from experiment.data.ecg.ecg_heart_peak import TILT_SAMPLE_RATE_HZ, choose_ecg_lead


def select_targets(manifest):
    positives = [r for r in manifest if r["class"] == "1"]
    if not positives:
        raise ValueError("No class-1 windows in manifest")
    negatives = defaultdict(list)
    for row in manifest:
        if row["class"] == "0":
            negatives[row["source_recording"]].append(row)
    targets = {r["sample_file"]: r for r in positives}
    for positive in positives:
        preceding = [r for r in negatives[positive["source_recording"]]
                     if float(r["end_seconds_exclusive"]) <= float(positive["start_seconds"])]
        if preceding:
            control = max(preceding, key=lambda r: float(r["end_seconds_exclusive"]))
            targets[control["sample_file"]] = control
    return list(targets.values())


def extract_ecg_features(prefix, start, end, lead_mode="auto"):
    fs = TILT_SAMPLE_RATE_HZ
    a, b = max(0, round((start-5)*fs)), round(end*fs)
    selected, leads = choose_ecg_lead(prefix[a:b, 1:], fs)
    details = {"ECG1_quality": leads["ECG1"].quality, "ECG2_quality": leads["ECG2"].quality}
    if lead_mode != "auto":
        selected = lead_mode if leads[lead_mode].quality >= .55 else None
    if selected is None:
        raise RejectedWindow("both_leads_need_review" if lead_mode == "auto" else "requested_lead_needs_review")
    beats = prefix[a + leads[selected].peak_samples, 0] - start
    features, quality = features_from_beats(beats)
    return features, selected, details | quality


def summarize(rows, context):
    result = {}
    for label in [0, 1]:
        selected = [r for r in rows if r["context_assumption"] == context and r["class"] == label]
        scorable = [r for r in selected if r["scorable"]]
        flagged = sum(r["flagged"] for r in scorable)
        result[f"class{label}"] = dict(total=len(selected), scorable=len(scorable), flagged=int(flagged),
            coverage=len(scorable)/len(selected) if selected else None,
            flag_fraction_scorable=flagged/len(scorable) if scorable else None,
            flag_fraction_all=flagged/len(selected) if selected else None)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes-root", type=Path, default=ANALYSIS/"data/tilt_data_classes")
    parser.add_argument("--source-root", type=Path, default=ANALYSIS/"data/tilt-data")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"data/processed/tilt_evaluation")
    parser.add_argument("--contexts", nargs="+", choices=["low","moderate","high"], default=["low","moderate","high"])
    parser.add_argument("--lead", choices=["auto","ECG1","ECG2"], default="auto")
    args = parser.parse_args(argv)
    classes, source, output = args.classes_root.resolve(), args.source_root.resolve(), args.output_dir.resolve()
    model_file = ROOT/"model/artifacts/isolation_forest.joblib"
    model_hash = hashlib.sha256(model_file.read_bytes()).hexdigest()
    bundle = joblib.load(model_file)
    if bundle["feature_names"] != list(NAMES):
        raise ValueError("Saved model is not the expected 17-feature model")
    if bundle["motion_rules"]["config"] != CONFIG:
        raise ValueError("Personal-profile configuration changed since model export")
    with (classes/"manifest.csv").open() as handle:
        manifest = list(csv.DictReader(handle))
    targets = select_targets(manifest)
    grouped = defaultdict(list)
    for row in targets:
        grouped[row["source_recording"]].append(row)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(complete=False, primary_context="low" if "low" in args.contexts else args.contexts[0],
                  contexts=args.contexts, lead_mode=args.lead, source_recordings=len(grouped),
                  model_sha256=model_hash, threshold=bundle["threshold"], model_retrained=False,
                  source_label_basis="waveform_rule; class1 candidate occurs AFTER the input window within next 30 seconds",
                  assumptions=["No accelerometer: fixed context scenarios, not measured activities",
                               "Personal references replay prior ECG-only windows, not wearable PPG history",
                               "PPG-to-ECG feature transfer is not established by this test",
                               "Matched class0 clips are provisional no-marker controls, not confirmed healthy recordings",
                               "No samples after the prediction time enter ECG lead choice, features, or baseline updates"],
                  metrics_scope="Conditional candidate-window flag fractions, not clinical sensitivity or specificity")
    results, vectors, vector_ids, vector_labels, trace = [], [], [], [], []
    contexts = list(dict.fromkeys(args.contexts))
    try:
        for number, (name, target_rows) in enumerate(sorted(grouped.items()), 1):
            stop = max(float(r["end_seconds_exclusive"]) for r in target_rows)
            fs = TILT_SAMPLE_RATE_HZ
            path = (source/name).resolve()
            if not path.is_relative_to(source):
                raise ValueError("Source path escapes source root")
            values = np.loadtxt(path, delimiter=",", usecols=(0,2,3), max_rows=round(stop*fs), ndmin=2)
            expected = np.arange(len(values))/fs
            if len(values) != round(stop*fs) or not np.allclose(values[:,0],expected,atol=1e-6,rtol=0):
                raise ValueError(f"Unexpected source timing: {path}")
            by_end = {}
            for row in target_rows:
                start, end = float(row["start_seconds"]), float(row["end_seconds_exclusive"])
                clip_path = (classes/row["sample_file"]).resolve()
                if not clip_path.is_relative_to(classes) or end-start != 30:
                    raise ValueError("Invalid class sample reference")
                clip = np.loadtxt(clip_path, delimiter=",", skiprows=1, usecols=(0,2,3), ndmin=2)
                if clip.shape != (6000,3) or not np.array_equal(clip,values[round(start*fs):round(end*fs)]):
                    raise ValueError(f"Class clip differs from source: {clip_path}")
                by_end[round(end)] = row
            profiles = {context: PersonalProfile(bundle["population_priors"]["contexts"]) for context in contexts}
            for end in range(30, round(stop)+1, 30):
                start = end-30
                target = by_end.get(end)
                selected, details, reason = "", {}, ""
                try:
                    features, selected, details = extract_ecg_features(values, start, end, args.lead)
                except RejectedWindow as error:
                    reason = str(error)
                for context, profile in profiles.items():
                    record = None
                    if target is not None:
                        candidate = float(target["candidate_seconds"]) if target["candidate_seconds"] else None
                        record = dict(sample_file=target["sample_file"], source_recording=name,
                            **{"class":int(target["class"])}, start_seconds=start, end_seconds=end,
                            candidate_seconds=candidate, candidate_signals=target["candidate_signals"],
                            available_warning_seconds=candidate-end if candidate is not None else None,
                            context_assumption=context, manifest_lead=target["ecg_lead"], selected_lead=selected,
                            scorable=not bool(reason), reason=reason, score="", flagged=False,
                            ECG1_quality=details.get("ECG1_quality",""), ECG2_quality=details.get("ECG2_quality",""),
                            baseline_bpm="", scale_bpm="", eligible_history_seconds="")
                    if not reason:
                        baseline, scale, seconds, _, _ = profile.reference(context)
                        deviations = (features[:6]-baseline)/scale
                        vector = np.r_[features,deviations]
                        score = float(-bundle["model"].score_samples(vector.reshape(1,-1))[0]) if target else None
                        # Score/reference snapshot precedes update, irrespective of class label.
                        updated = profile.update([context]*6,features[:6],deviations,features[6:])
                        if record is not None:
                            record.update(score=score,flagged=score>bundle["threshold"],baseline_bpm=baseline,
                                          scale_bpm=scale,eligible_history_seconds=seconds)
                            vectors.append(vector);vector_ids.append(f"{context}:{target['sample_file']}")
                            vector_labels.append(int(target["class"]))
                        if context == report["primary_context"]:
                            trace.append(dict(source_recording=name,end_seconds=end,lead=selected,
                                median_bpm=float(np.median(features[:6])),baseline_bpm=baseline,scale_bpm=scale,
                                eligible_history_seconds=seconds,updated_bins=sum(updated)))
                    if record is not None:
                        results.append(record)
            print(f"[{number}/{len(grouped)}] {name}: {len(target_rows)} target/control clips",flush=True)
        write_csv(output/"results.csv",list(results[0]),results)
        if trace:
            write_csv(output/"baseline_trace.csv",list(trace[0]),trace)
        np.savez_compressed(output/"features.npz",X=np.array(vectors).reshape(-1,17),feature_names=np.array(NAMES),
                            sample_ids=np.array(vector_ids),provisional_labels=np.array(vector_labels))
        report["contexts_results"] = {context:summarize(results,context) for context in contexts}
        primary = [r for r in results if r["context_assumption"]==report["primary_context"]]
        report["class1_selected_leads"] = dict(Counter(r["selected_lead"] or "unscorable" for r in primary if r["class"]==1))
        report["class1_manifest_leads"] = dict(Counter(r["manifest_lead"] for r in primary if r["class"]==1))
        if hashlib.sha256(model_file.read_bytes()).hexdigest()!=model_hash:
            raise ValueError("Saved model unexpectedly changed")
        report["complete"] = True
    finally:
        (output/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
