"""Compare saved tilt features and causal baseline counterfactuals; never fit."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from create_ppg_samples import ROOT, write_csv
from evaluate_tilt import ANALYSIS, choose_ecg_lead
from extract_features_and_split import features_from_beats


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def summaries(X):
    return dict(median_bpm=np.median(X[:, :6], axis=1),
                net_change_bpm=X[:, 5]-X[:, 0],
                max_adjacent_change_bpm=np.max(np.abs(X[:, 6:11]), axis=1),
                bin_range_bpm=np.ptp(X[:, :6], axis=1),
                max_abs_deviation=np.max(np.abs(X[:, 11:]), axis=1))


def quantiles(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0)
    return dict(n=len(values), **dict(zip(
        ["p01", "p10", "p25", "median", "p75", "p90", "p99"],
        np.quantile(values, [.01, .1, .25, .5, .75, .9, .99]).tolist())))


def weighted_quality_summary(X, weights):
    jumps = summaries(X)["max_adjacent_change_bpm"]
    order = np.argsort(jumps)
    cumulative = np.cumsum(weights[order])/weights.sum()
    return dict(weighted_median_largest_adjacent_jump_bpm=float(jumps[order][np.searchsorted(cumulative, .5)]),
                weighted_fraction_adjacent_jump_over20_bpm=float(weights[jumps > 20].sum()/weights.sum()))


def with_reference(X, center, scale):
    result = X.copy()
    result[:, 11:] = (result[:, :6]-np.asarray(center).reshape(-1, 1))/np.asarray(scale).reshape(-1, 1)
    return result


def past_reference(rows, cutoff):
    eligible = [r for r in rows if float(r["end_seconds"]) <= cutoff and r["scorable"] == "True"]
    return eligible[-1] if eligible else None


def plot_training_and_example(report, rows, all_X, normal_arrays, out):
    keys = ["train_galaxyppg", "train_wildppg", "train_wrist", "train_all_low"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    values = [report["normal_ppg"][key]["adjacent_step_over20_bpm"]/report["normal_ppg"][key]["windows"]*100 for key in keys]
    bars = axes[0].bar(["GalaxyPPG", "WildPPG", "WRIST", "All-low subset"], values)
    axes[0].bar_label(bars, fmt="%.1f%%", padding=3)
    axes[0].set(ylabel="Windows with a >20 BPM adjacent-bin jump (%)", ylim=(0, 100), title="Presumed-normal TRAINING features: audit indicator")
    for key, label in [("train_all", "All normal PPG training"), ("train_all_low", "All-low normal PPG training")]:
        axes[1].hist(summaries(normal_arrays[key])["max_adjacent_change_bpm"], bins=np.arange(0, 201, 5), density=True, histtype="step", lw=2, label=label)
    tilt = [float(r["max_adjacent_change_bpm"]) for r in rows if r["group"] == "class1_5s"]
    axes[1].hist(tilt, bins=np.arange(0, 201, 5), density=True, histtype="step", lw=2, label="Tilt class1 -5s")
    axes[1].set(xlabel="Largest adjacent five-second-bin change (BPM)", ylabel="Density", title="The training distribution is much broader")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/"training_feature_audit.png", dpi=150)
    plt.close(fig)

    candidates = [r for r in rows if r["group"] == "class1_5s" and "heart rate" in r["candidate_signals"]
                  and float(r["actual_score"]) <= report["threshold"]]
    example = min(candidates, key=lambda r: float(r["net_change_bpm"]))
    vector = all_X[int(example["vector_index"])]
    start, end, marker = [float(example[k]) for k in ["start_seconds", "end_seconds", "candidate_seconds"]]
    a, b = round((start-5)*200), round(end*200)
    values = np.loadtxt(ANALYSIS/"data/tilt-data"/example["source_recording"], delimiter=",", usecols=(0, 2, 3), skiprows=a, max_rows=b-a)
    selected, leads = choose_ecg_lead(values[:, 1:], 200)
    assert selected == example["selected_lead"]
    beats = values[leads[selected].peak_samples, 0]
    mask = (beats[1:] >= start) & (beats[1:] < end)
    rates = 60/np.diff(beats)[mask]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(beats[1:][mask]-marker, rates, ".", alpha=.6, label="Detected beat-to-beat rate")
    centers = start+np.arange(6)*5+2.5-marker
    ax.plot(centers, vector[:6], "o-", lw=2, label="Six model-input rate medians")
    ax.axhline(float(example["baseline_bpm"]), color="black", ls="--", label="Current personal reference")
    frozen = float(example["baseline_bpm"])-float(example["baseline_shift_last120s_bpm"])
    ax.axhline(frozen, color="green", ls=":", label="Reference frozen 120s earlier")
    ax.axvline(end-marker, color="grey", ls="--", label="Prediction cutoff")
    ax.set(xlabel="Seconds relative to provisional marker", ylabel="ECG-derived BPM",
           title=f"Unflagged example: {example['sample_file']} — score {float(example['actual_score']):.3f} < {report['threshold']:.3f}")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out/"missed_rate_drop.png", dpi=150)
    plt.close(fig)
    return dict(sample_file=example["sample_file"], source_recording=example["source_recording"] ,
                selection="Largest first-to-last bin fall among unflagged -5s probes whose marker includes heart rate",
                median_rate_bins_bpm=vector[:6].tolist(), personal_deviations=vector[11:].tolist(),
                score=float(example["actual_score"]),
                freeze_120s_score=float(example["freeze_120s_before_cutoff_score"]),
                freeze_early_score=float(example["freeze_first_5min_score"]),
                baseline_bpm=float(example["baseline_bpm"]),
                scale_bpm=float(example["scale_bpm"]),
                baseline_shift_last120s_bpm=float(example["baseline_shift_last120s_bpm"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"data/processed/tilt_feature_diagnosis")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    previous = ROOT/"data/processed/tilt_near_event"
    report_before = json.loads((previous/"report.json").read_text())
    assert report_before["complete"]
    model_path = ROOT/"model/artifacts/isolation_forest.joblib"
    fingerprint = hashlib.sha256(model_path.read_bytes()).hexdigest()
    assert fingerprint == report_before["model_sha256"]
    bundle = joblib.load(model_path)
    model, threshold = bundle["model"], bundle["threshold"]
    with np.load(previous/"features.npz") as data:
        all_X = data["X"]
    probes = read_csv(previous/"exact_probes.csv")
    controls = read_csv(previous/"controls.csv")
    stream = read_csv(previous/"stream.csv")
    by_source = defaultdict(list)
    for row in stream:
        by_source[row["source_recording"]].append(row)
    groups = {
        "class0": controls,
        "class1_10s": [r for r in probes if r["lead_seconds"] == "10"],
        "class1_5s": [r for r in probes if r["lead_seconds"] == "5"],
    }
    groups["class1_5s_pressure_only"] = [r for r in groups["class1_5s"] if r["candidate_signals"] == "pressure"]
    groups["class1_5s_includes_hr"] = [r for r in groups["class1_5s"] if "heart rate" in r["candidate_signals"]]
    priors = bundle["population_priors"]["contexts"]["low"]
    population_center = priors["mean_bpm"]
    population_scale = priors["scale_bpm"]*np.sqrt(2)
    report = dict(model_sha256=fingerprint, threshold=threshold, model_retrained=False,
                  quantile_probabilities=[.01, .1, .25, .5, .75, .9, .99],
                  population_center_bpm=population_center, population_startup_scale_bpm=population_scale,
                  caveats=["Provisional waveform-rule markers, not confirmed fainting",
                           "Descriptive repeated-window statistics; events and controls are not independent people",
                           "ECG/PPG domain shift; no threshold optimization or clinical performance estimate",
                           "Feature quantiles are unweighted descriptive summaries; training uses dataset/participant-balanced weights",
                           "Frozen-reference variants change model inputs; they are diagnostics, not validated alternative models",
                           "Beat variability below is detector-derived and not artifact-corrected or clinical HRV"],
                  groups={}, normal_ppg={}, reference_variants={})
    exported = []
    for name, rows in groups.items():
        valid = [r for r in rows if r["scorable"] == "True"]
        X = all_X[[int(r["vector_index"]) for r in valid]]
        scores = -model.score_samples(X)
        summary = {k: quantiles(v) for k, v in summaries(X).items()}
        summary.update(total=len(rows), scorable=len(valid), flagged=int(sum(scores > threshold)),
                       score=quantiles(scores),
                       baseline_bpm=quantiles([float(r["baseline_bpm"]) for r in valid]),
                       scale_bpm=quantiles([float(r["scale_bpm"]) for r in valid]))
        report["groups"][name] = summary
        if name not in ["class0", "class1_10s", "class1_5s"]:
            continue
        references = {
            "actual": (np.array([float(r["baseline_bpm"]) for r in valid]),
                       np.array([float(r["scale_bpm"]) for r in valid])),
            "population_startup": (np.full(len(valid), population_center), np.full(len(valid), population_scale)),
        }
        snapshots = {}
        for variant in ["freeze_first_5min", "freeze_120s_before_cutoff"]:
            refs = [past_reference(by_source[r["source_recording"]],
                     min(300, float(r["start_seconds"])) if variant == "freeze_first_5min" else float(r["end_seconds"])-120)
                    for r in valid]
            assert all(ref is not None and float(ref["end_seconds"]) <= float(r["start_seconds"])
                       for r, ref in zip(valid, refs))
            centers = np.array([float(ref["baseline_bpm"]) for ref in refs])
            scales = np.array([float(ref["scale_bpm"]) for ref in refs])
            references[variant] = (centers, scales)
            snapshots[variant] = refs
        references["freeze_120s_center_only"] = (references["freeze_120s_before_cutoff"][0], references["actual"][1])
        references["freeze_120s_scale_only"] = (references["actual"][0], references["freeze_120s_before_cutoff"][1])
        variant_scores = {}
        for variant, (centers, scales) in references.items():
            changed = with_reference(X, centers, scales)
            if variant == "actual":
                np.testing.assert_allclose(changed, X)
            rescored = -model.score_samples(changed)
            variant_scores[variant] = rescored
            report["reference_variants"].setdefault(variant, {})[name] = dict(
                total=len(valid), flagged=int(sum(rescored > threshold)),
                new_flags_vs_actual=int(sum((rescored > threshold) & (scores <= threshold))),
                lost_flags_vs_actual=int(sum((rescored <= threshold) & (scores > threshold))),
                score_delta=quantiles(rescored-scores),
                baseline_difference_bpm=quantiles(centers-references["actual"][0]),
                scale_difference_bpm=quantiles(scales-references["actual"][1]))
        measures = summaries(X)
        for index, row in enumerate(valid):
            detail = dict(group=name, sample_file=row["sample_file"], source_recording=row["source_recording"],
                          start_seconds=float(row["start_seconds"]), end_seconds=float(row["end_seconds"]),
                          candidate_signals=row.get("candidate_signals", ""),
                          candidate_seconds=row.get("candidate_seconds", ""),
                          selected_lead=row["selected_lead"], vector_index=int(row["vector_index"]),
                          baseline_bpm=float(row["baseline_bpm"]), scale_bpm=float(row["scale_bpm"]),
                          eligible_history_seconds=float(row["eligible_history_seconds"]))
            detail.update({k: float(v[index]) for k, v in measures.items()})
            for variant, values in variant_scores.items():
                detail[variant+"_score"] = float(values[index])
                detail[variant+"_flagged"] = bool(values[index] > threshold)
            for variant, refs in snapshots.items():
                detail[variant+"_snapshot_seconds"] = float(refs[index]["end_seconds"])
            detail["baseline_shift_last120s_bpm"] = float(references["actual"][0][index]-references["freeze_120s_before_cutoff"][0][index])
            detail["scale_shift_last120s_bpm"] = float(references["actual"][1][index]-references["freeze_120s_before_cutoff"][1][index])
            exported.append(detail)

    # Compare ECG values with the actual presumed-normal PPG feature distributions.
    normal_arrays = {}
    for split in ["train", "test"]:
        with np.load(ROOT/f"data/{split}/features.npz") as data:
            X = data["X"]
            weights = data["sample_weights"]
        if split == "train":
            report["training_weighted_quality"] = weighted_quality_summary(X, weights)
        metadata = read_csv(ROOT/f"data/{split}/metadata.csv")
        low = np.array([all(c == "low" for c in json.loads(r["contexts"])) for r in metadata])
        selections = {"all": np.ones(len(X), dtype=bool), "all_low": low}
        for dataset in sorted({r["dataset"] for r in metadata}):
            selections[dataset] = np.array([r["dataset"] == dataset for r in metadata])
        for key, mask in selections.items():
            selected = X[mask]
            measures = summaries(selected)
            report["normal_ppg"][split+"_"+key] = dict(
                windows=len(selected), **{k: quantiles(v) for k, v in measures.items()},
                adjacent_step_over20_bpm=int(sum(measures["max_adjacent_change_bpm"] > 20)),
                net_drop_at_least40_bpm=int(sum(selected[:, 0]-selected[:, 5] >= 40)),
                monotonic_net_drop_at_least20_bpm=int(sum((selected[:, 6:11] < 0).all(axis=1) & (selected[:, 0]-selected[:, 5] >= 20))))
            normal_arrays[split+"_"+key] = selected
        if split == "train":
            lower, upper = np.quantile(X, [.01, .99], axis=0)
            for name, rows in groups.items():
                a = all_X[[int(r["vector_index"]) for r in rows if r["scorable"] == "True"]]
                outside = (a < lower) | (a > upper)
                report["groups"][name]["raw_columns_outside_train_1_99_percentiles"] = int(outside[:, :11].any(axis=1).sum())
                report["groups"][name]["deviation_columns_outside_train_1_99_percentiles"] = int(outside[:, 11:].any(axis=1).sum())

    # Match each event to its own preceding class0 control; keep reuse explicit.
    with (ANALYSIS/"data/tilt_data_classes/manifest.csv").open() as handle:
        manifest = list(csv.DictReader(handle))
    class0 = defaultdict(list)
    original_events = {}
    for row in manifest:
        if row["class"] == "0": class0[row["source_recording"]].append(row)
        else: original_events[row["sample_file"]] = row
    control_features = {r["sample_file"]: all_X[int(r["vector_index"])] for r in controls if r["scorable"] == "True"}
    pairs = []
    for probe in groups["class1_5s"]:
        original = original_events[probe["sample_file"]]
        candidates = [r for r in class0[probe["source_recording"]]
                      if float(r["end_seconds_exclusive"]) <= float(original["start_seconds"])]
        if not candidates: continue
        control = max(candidates, key=lambda r: float(r["end_seconds_exclusive"]))
        if control["sample_file"] not in control_features: continue
        a = all_X[int(probe["vector_index"])].reshape(1, -1)
        b = control_features[control["sample_file"]].reshape(1, -1)
        pairs.append(dict(sample_file=probe["sample_file"], control_file=control["sample_file"],
                     **{k: float(v[0]-summaries(b)[k][0]) for k, v in summaries(a).items()}))
    report["within_recording_pairs_5s_minus_control"] = dict(
        pairs=len(pairs), unique_controls=len({r["control_file"] for r in pairs}),
        **{k: quantiles([r[k] for r in pairs]) for k in summaries(np.zeros((1, 17)))})
    write_csv(out/"paired_differences.csv", list(pairs[0]), pairs)

    # Audit beat-level information discarded by the six five-second medians.
    raw_targets = defaultdict(list)
    for row in exported: raw_targets[row["source_recording"]].append(row)
    for number, (source, rows) in enumerate(sorted(raw_targets.items()), 1):
        stop = round(max(r["end_seconds"] for r in rows)*200)
        values = np.loadtxt(ANALYSIS/"data/tilt-data"/source, delimiter=",", usecols=(0, 2, 3), max_rows=stop)
        for row in rows:
            start, end = row["start_seconds"], row["end_seconds"]
            a, b = max(0, round((start-5)*200)), round(end*200)
            lead, leads = choose_ecg_lead(values[a:b, 1:], 200)
            assert lead == row["selected_lead"]
            beats = values[a+leads[lead].peak_samples, 0]-start
            vector, _ = features_from_beats(beats)
            np.testing.assert_allclose(vector, all_X[row["vector_index"], :11])
            intervals = np.diff(beats)
            mask = (beats[1:] >= 0) & (beats[1:] < 30)
            rr = intervals[mask]
            rates = 60/rr
            bins = np.floor(beats[1:][mask]/5).astype(int)
            row.update(beat_rate_p10=float(np.quantile(rates, .1)), beat_rate_p90=float(np.quantile(rates, .9)),
                       beat_rate_p90_p10_range_bpm=float(np.quantile(rates, .9)-np.quantile(rates, .1)),
                       max_beat_to_bin_median_distance_bpm=float(np.max(abs(rates-vector[:6][bins]))),
                       interval_rmssd_ms=float(np.sqrt(np.mean(np.diff(rr)**2))*1000),
                       rr_p90_p10_ms=float(np.ptp(np.quantile(rr, [.1, .9]))*1000),
                       lead_quality=float(leads[lead].quality))
        print(f"[{number}/{len(raw_targets)}] audited beat features: {source}", flush=True)
    write_csv(out/"windows.csv", list(exported[0]), exported)
    for name in ["class0", "class1_10s", "class1_5s"]:
        selected = [r for r in exported if r["group"] == name]
        report["groups"][name]["beat_audit"] = {k: quantiles([r[k] for r in selected]) for k in [
            "beat_rate_p90_p10_range_bpm", "max_beat_to_bin_median_distance_bpm", "interval_rmssd_ms", "rr_p90_p10_ms"]}
        report["groups"][name]["baseline_shift_last120s_bpm"] = quantiles([r["baseline_shift_last120s_bpm"] for r in selected])
        report["groups"][name]["scale_shift_last120s_bpm"] = quantiles([r["scale_shift_last120s_bpm"] for r in selected])

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    names = ["class0", "class1_10s", "class1_5s"]
    labels = ["Tilt controls\n(n=84)", "Tilt -10s\n(n=94)", "Tilt -5s\n(n=94)", "Normal PPG test\n(all-low windows)"]
    for ax, metric, title in zip(axes.flat, ["median_bpm", "net_change_bpm", "max_adjacent_change_bpm", "max_abs_deviation"],
                                 ["Median of six rate bins (BPM)", "Last minus first bin (BPM)", "Largest adjacent bin change (BPM)", "Largest absolute personal deviation"]):
        arrays = [np.array([r[metric] for r in exported if r["group"] == name]) for name in names]
        arrays.append(summaries(normal_arrays["test_all_low"])[metric])
        ax.boxplot(arrays, tick_labels=labels, showfliers=False)
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Feature overlap: boxes show median and middle 50%; whiskers use 1.5 IQR")
    fig.tight_layout()
    fig.savefig(out/"feature_comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, label in [("class0", "Tilt controls"), ("class1_5s", "Class1 -5s")]:
        rows = [r for r in exported if r["group"] == name]
        axes[0].hist([r["actual_score"] for r in rows], bins=np.linspace(.36, .72, 24), alpha=.5, label=label)
        axes[1].scatter([r["actual_score"] for r in rows], [r["freeze_120s_before_cutoff_score"] for r in rows], alpha=.6, label=label)
    axes[0].axvline(threshold, color="red", ls="--", label="Frozen threshold")
    axes[0].set(xlabel="Actual anomaly score", ylabel="Windows", title="Scores overlap")
    axes[1].axhline(threshold, color="red", ls="--")
    axes[1].axvline(threshold, color="red", ls="--")
    axes[1].plot([.35, .72], [.35, .72], color="grey", ls=":")
    axes[1].set(xlabel="Actual score", ylabel="Score with reference frozen 120s earlier", title="Freeze both baseline center and scale")
    for ax in axes: ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/"baseline_counterfactual.png", dpi=150)
    plt.close(fig)
    report["missed_example"] = plot_training_and_example(report, exported, all_X, normal_arrays, out)
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == fingerprint
    report["complete"] = True
    (out/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(dict(output=str(out), complete=True,
        flags={k: {group: v["flagged"] for group, v in groups.items()} for k, groups in report["reference_variants"].items()}), indent=2))


if __name__ == "__main__":
    main()
