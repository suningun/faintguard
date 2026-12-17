"""Review plots and readable results for the fixed pulse cleaning experiment."""

import json
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

from create_ppg_samples import ROOT
from extract_features_and_split import filter_segments, detect_pulses
from pulse_cleaning_v3 import clean_segments, multiscale_peaks
from evaluate_tilt import choose_ecg_lead
from investigate_pulses_v3 import OUT
from prepare_personalized import read_csv


def full_validation_agreement():
    result = {}
    by_source = []
    for path in sorted((ROOT/"data/processed/sensor_comparison/recordings").glob("*.csv")):
        with path.open() as handle:
            reader = csv.DictReader(handle)
            first = next(reader)
            if first["split"] != "val": continue
            original = [first, *reader]
        cleaned = {float(r["end_seconds"]): r for r in read_csv(OUT/"recordings_clean/wildppg"/path.name)}
        by_source.append((original, cleaned))
    for quality in [.55, .9]:
        before, after, reference_count = [], [], 0
        for original, cleaned in by_source:
            for row in original:
                if row["ecg_valid"] != "True" or float(row["ecg_quality"]) < quality: continue
                reference_count += 1
                reference = float(row["ecg_rate_bpm"])
                new = cleaned[float(row["end_seconds"])]
                if row["ppg_valid"] == "True": before.append(abs(float(row["ppg_rate_bpm"])-reference))
                if new["valid"] == "True": after.append(abs(float(new["rate_bpm"])-reference))
        result[str(quality)] = dict(reference_bins=reference_count,
            old=dict(retained=len(before), median_difference_bpm=float(np.median(before)), mean_difference_bpm=float(np.mean(before))),
            new=dict(retained=len(after), median_difference_bpm=float(np.median(after)), mean_difference_bpm=float(np.mean(after))))
    (OUT/"full_validation_agreement.json").write_text(json.dumps(result, indent=2))
    return result


def waveform(person, end, title, name):
    with np.load(ROOT/f"data/processed/activity_ppg/recordings/wildppg/WildPPG_Part_{person}.npz") as d:
        t, raw, seg = d["time_seconds"], d["ppg"], d["segment_id"]
    old, _ = filter_segments(raw, seg, 128)
    new = clean_segments(raw, seg, 128)
    ecg = loadmat(ROOT/f"data/original_data/WildPPG/data/WildPPG_Part_{person}.mat", simplify_cells=True,
                  variable_names=["sternum"])["sternum"]["ecg"]["v"]
    a, b = np.searchsorted(t, [end-10, end])
    time = t[a:b]-end
    before = detect_pulses(old[a:b], 128)
    after = multiscale_peaks(new[a:b], 128)
    _, leads = choose_ecg_lead(np.c_[ecg[a:b], ecg[a:b]], 128)
    beats = leads["ECG1"].peak_samples
    fig, axes = plt.subplots(4, 1, figsize=(13, 8), sharex=True)
    for ax, values, peaks, label in [(axes[0], raw[a:b], None, "Raw PPG"),
        (axes[1], old[a:b], before, "Old filter / peaks"), (axes[2], new[a:b], after, "New filter / peaks"),
        (axes[3], ecg[a:b], beats, "ECG reference")]:
        ax.plot(time, values, lw=1)
        if peaks is not None: ax.scatter(time[peaks], values[peaks], s=20, marker="x", color="red")
        ax.axvspan(-5, 0, alpha=.08, color="green")
        ax.set_ylabel(label)
    axes[-1].set_xlabel("Seconds relative to current prediction cutoff; shaded area is the current bin")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(OUT/name, dpi=130)
    plt.close(fig)


def generate():
    r = json.loads((OUT/"report.json").read_text())
    heldout = json.loads((OUT/"heldout_audit.json").read_text())
    audit = json.loads((OUT/"audit.json").read_text())
    motion = json.loads((OUT/"audit_motion.json").read_text())
    full_validation = full_validation_agreement()
    old = audit["old_gate_baseline"]["val"]
    new = motion["reports"][motion["selected"]]["val"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, old_values, new_values, labels, ylabel in [
        (axes[0], [old["median_absolute_error_bpm"], heldout["old"]["median_error_bpm"]],
         [new["median_error_bpm"], heldout["new"]["median_error_bpm"]], ["Validation audit", "Held-out normal audit"], "Median absolute PPG/ECG difference (BPM)"),
        (axes[1], [old["fraction_within5_bpm"]*100, heldout["old"]["within5_bpm"]*100],
         [new["fraction_within5_bpm"]*100, heldout["new"]["within5_bpm"]*100], ["Validation audit", "Held-out normal audit"], "Retained bins within 5 BPM (%)")]:
        x = np.arange(2)
        for shift, values, label in [(-.18, old_values, "Old"), (.18, new_values, "New")]:
            bars = ax.bar(x+shift, values, .36, label=label)
            ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set(xticks=x, xticklabels=labels, ylabel=ylabel)
        ax.set_ylim(0, max(old_values+new_values)*1.2)
        ax.legend()
    fig.suptitle("Same reference-qualified candidate pools; retained subsets differ (see counts in report)")
    fig.tight_layout()
    fig.savefig(OUT/"pulse_accuracy.png", dpi=150)
    plt.close(fig)
    before, after = r["previous_v2"]["final_tilt"], r["final_tilt"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    labels = ["Class1 at -10s", "Class1 at -5s", "Broader class0"]
    old_groups = [before["exact"]["10"], before["exact"]["5"], before["all_available_pre_marker_class0"]]
    new_groups = [after["exact"]["10"], after["exact"]["5"], after["all_available_pre_marker_class0"]]
    for shift, groups, label in [(-.18, old_groups, "V2"), (.18, new_groups, "Cleaned PPG V3")]:
        bars = axes[0].bar(np.arange(3)+shift, [v["flagged"]/v["total"]*100 for v in groups], .36, label=label)
        axes[0].bar_label(bars, labels=[f"{v['flagged']}/{v['total']}" for v in groups], padding=3)
    axes[0].set(xticks=np.arange(3), xticklabels=labels, ylabel="Flagged (%)", title="Same retrospective reserved tilt recordings")
    axes[0].legend(fontsize=8)
    axes[0].set_ylim(0, axes[0].get_ylim()[1]*1.2)
    old_test, new_test = r["previous_v2"]["normal_test"], r["normal_test"]
    bars = axes[1].bar(["V2", "V3"], [old_test["scorable"]/old_test["total"]*100,
        new_test["scorable"]/new_test["attempted"]*100])
    axes[1].bar_label(bars, fmt="%.1f%%", padding=3)
    axes[1].set(ylabel="Scorable normal test windows (%)", title="Quality-deferred windows remain unknown", ylim=(0, 100))
    fig.tight_layout()
    fig.savefig(OUT/"model_after_cleaning.png", dpi=150)
    plt.close(fig)
    waveform("u7y", 17710, "Corrected validation example: old 85.3 BPM, new 70.5 BPM, ECG estimate 71.1 BPM", "corrected_pulses.png")
    waveform("w4p", 43505, "Rejected validation example: a contact transient and small fluctuations were counted as pulses", "rejected_artifact.png")
    r["heldout_pulse_audit"] = heldout
    r["full_validation_agreement"] = full_validation
    r["normal_retention"] = {}
    for split in ["train", "val", "test"]:
        metadata = read_csv(OUT/"splits/ppg_cleaned"/split/"metadata.csv")
        valid = [row for row in metadata if row["scorable"] == "True"]
        r["normal_retention"][split] = dict(
            assigned_people=sorted({row["participant_key"] for row in metadata}),
            scorable_people=sorted({row["participant_key"] for row in valid}),
            scorable_datasets={dataset:sum(row["dataset"] == dataset for row in valid) for dataset in ["galaxyppg", "wildppg", "wrist"]})
    (OUT/"report.json").write_text(json.dumps(r, indent=2))
    lines = ["# Pulse extraction and retraining V3", "",
        "## What was wrong", "",
        "Waveform inspection found contact/baseline shifts and tiny motion/noise fluctuations counted as heartbeats. The old gate accepted a high correlation at the presumed pulse lag without requiring an actual periodic-correlation peak; a smooth contact transient can satisfy it. The old spectral check rejected only one direction of disagreement. Some cached ECG reference rates also missed visible QRS beats despite high template scores. Sample-index synchronization agrees with the dataset structure; these failures are not explained by a global timestamp offset.", "",
        "## Change", "",
        "Causal 0.5–4 Hz filtering, multiscale pulse candidates, independent Elgendi detection, one-to-one detector agreement, pulse-cycle shape consistency, a local periodic-correlation peak and spectral support. A motion-cadence overlap veto marks ambiguous pulses unknown. Neither ECG nor a maximum allowed heart-rate change is a production quality input. Beats are not inserted or adjusted to an expected normal rate.", "",
        "The configuration was selected from six normal train/validation audit alternatives, before running the new normal test and tilt evaluation. The selected setting is balanced waveform quality with movement ambiguity rejection. The independent offline ECG reference requires two detectors to agree and original template quality >=0.9. It remains an estimated reference, not manual annotation.", "",
        "## Pulse audit", "",
        f"Across the full WildPPG validation comparison using the original ECG-reference eligibility, median retained-bin PPG/ECG disagreement falls from {full_validation['0.55']['old']['median_difference_bpm']:.2f} to {full_validation['0.55']['new']['median_difference_bpm']:.2f} BPM. Old/new retained counts are {full_validation['0.55']['old']['retained']}/{full_validation['0.55']['new']['retained']} from the same {full_validation['0.55']['reference_bins']} ECG-eligible bins. This includes rejection of unreliable data and pulse-count correction, not a comparison on identical retained subsets. Using ECG quality >=0.9 gives the same direction of change; independent-reference sampled audits follow.", "",
        "| Audit | Old retained | New retained | Old median difference | New median difference | Old within 5 BPM | New within 5 BPM |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Validation, {old['reference_bins']} reference-qualified bins | {old['retained']} | {new['retained']} | {old['median_absolute_error_bpm']:.2f} | {new['median_error_bpm']:.2f} | {old['fraction_within5_bpm']:.1%} | {new['fraction_within5_bpm']:.1%} |",
        f"| Held-out normal, {heldout['old']['reference_bins']} reference-qualified bins | {heldout['old']['retained']} | {heldout['new']['retained']} | {heldout['old']['median_error_bpm']:.2f} | {heldout['new']['median_error_bpm']:.2f} | {heldout['old']['within5_bpm']:.1%} | {heldout['new']['within5_bpm']:.1%} |", "",
        "These compare retained subsets from the same reference-qualified candidate pool. Both rejecting unreliable measurements and changing pulse extraction affect the result. heldout_audit.json also reports the common-retained subset to distinguish this from rejection alone.", "",
        "## Fixed-model retraining and tilt check", "",
        "The forest still uses the 11 V2 features, 30-second inputs, five-second checks, 128 trees, max_samples=128, context-dependent models and 120-second delayed personal updates. All three normal PPG datasets retain the original participant splits. Population priors are recomputed on cleaned normal training data; thresholds use only normal validation people. Tilt ECG beat extraction is unchanged and low motion remains assumed.", "",
        "| Reserved tilt comparison | V2 | V3 |", "|---|---:|---:|",
        *[f"| {label} | {a['flagged']}/{a['total']} | {b['flagged']}/{b['total']} |" for label, a, b in zip(labels, old_groups, new_groups)], "",
        f"Normal test flags: V2 {old_test['flagged']}/{old_test['scorable']} ({old_test['flag_fraction_scorable']:.2%}); V3 {new_test['flagged']}/{new_test['scorable']} ({new_test['flag_fraction_scorable']:.2%}). These are conditional on each cleaner's scorable subset, not identical denominators. Coverage: V2 {old_test['coverage']:.2%}; V3 {new_test['scorable']/new_test['attempted']:.2%}.", "",
        "Pulse measurement quality improves, but the fixed-model tilt check does not establish an improved warning detector. Broader class0 flags increase. Full-window coverage remains limited, particularly during movement; some source/activity groups have no scorable examples after cleaning (see normal_retention in report.json). The candidate is not promoted over V2.", "",
        "Unknown windows are not normal predictions. Improved pulse extraction does not establish faint prediction: tilt markers are provisional, most depend on pressure, test uses ECG rather than PPG, and the recording partition was previously examined. No existing model is overwritten or automatically promoted for production.", "",
        "## Run", "",
        "Use model/train_v3.ipynb, then model/test_v3.ipynb with the FaintGuard kernel. Pulse processing and experiments are in scripts/data_processing; the notebooks only fit/score/read results. Generated data are under data/processed/pulse_extraction_v3, with a model copy under model/artifacts/v3.", "",
        "Algorithm references: [NeuroKit PPG detectors](https://neuropsychology.github.io/NeuroKit/_modules/neurokit2/ppg/ppg_findpeaks.html), [WildPPG dataset paper](https://static.siplab.org/papers/neurips2024-wildppg.pdf).",
    ]
    (OUT/"REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return r


if __name__ == "__main__": generate()
