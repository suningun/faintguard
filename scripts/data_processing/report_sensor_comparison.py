"""Summarize the fixed matched-sensor experiment without fitting or tuning."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from create_ppg_samples import write_csv
from compare_sensors import DEFAULT, VARIANTS, arrays, load_bins

LABELS = dict(ppg_paired="PPG: matched windows", ecg_paired="ECG: matched windows",
              ecg_available="ECG: all available (secondary)")


def summarize(out=DEFAULT):
    report = json.loads((out/"report.json").read_text())
    groups = load_bins(out)
    pairs = [row for rows in groups.values() for row in rows if row["ppg_valid"] and row["ecg_valid"]]
    rates = {}
    for split in ["train", "val", "test"]:
        selected = [r for r in pairs if r["split"] == split]
        delta = np.array([r["ppg_rate_bpm"]-r["ecg_rate_bpm"] for r in selected])
        rates[split] = dict(bins=len(selected), median_signed_ppg_minus_ecg_bpm=float(np.median(delta)),
            mean_absolute_difference_bpm=float(np.mean(abs(delta))),
            median_absolute_difference_bpm=float(np.median(abs(delta))),
            p90_absolute_difference_bpm=float(np.quantile(abs(delta), .9)),
            fraction_within5_bpm=float(np.mean(abs(delta) <= 5)))
    feature_rows = []
    for split in ["train", "val", "test"]:
        ppg, ppg_meta, _ = arrays(out, "ppg_paired", split)
        ecg, ecg_meta, _ = arrays(out, "ecg_paired", split)
        assert [r["window_id"] for r in ppg_meta] == [r["window_id"] for r in ecg_meta]
        for i, name in enumerate(report["protocol"]["feature_names"]):
            feature_rows.append(dict(split=split, feature=name, n=len(ppg),
                ppg_median=float(np.median(ppg[:, i])), ecg_median=float(np.median(ecg[:, i])),
                ppg_p99=float(np.quantile(ppg[:, i], .99)), ecg_p99=float(np.quantile(ecg[:, i], .99)),
                median_absolute_paired_difference=float(np.median(abs(ppg[:, i]-ecg[:, i])))))
    write_csv(out/"paired_feature_summary.csv", list(feature_rows[0]), feature_rows)
    report["paired_bin_rate_agreement"] = rates

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    test_pairs = [r for r in pairs if r["split"] == "test"]
    selected = [test_pairs[i] for i in np.linspace(0, len(test_pairs)-1, min(3000, len(test_pairs)), dtype=int)]
    axes[0].scatter([r["ecg_rate_bpm"] for r in selected], [r["ppg_rate_bpm"] for r in selected], s=7, alpha=.3)
    axes[0].plot([0, 260], [0, 260], color="black", ls="--")
    axes[0].set(xlabel="ECG-derived rate (BPM)", ylabel="PPG-derived rate (BPM)",
                title="Matched normal TEST bins: both quality gates passed", xlim=(0, 260), ylim=(0, 260))
    differences = np.array([r["ppg_rate_bpm"]-r["ecg_rate_bpm"] for r in test_pairs])
    limit = max(20, int(np.ceil(max(abs(differences))/5)*5))
    axes[1].hist(differences, bins=np.arange(-limit, limit+2, 2), density=True)
    axes[1].axvline(0, color="black", ls="--")
    axes[1].set(xlabel="PPG minus ECG rate (BPM)", ylabel="Density", title="Difference in estimated rates, not manual ground truth")
    fig.tight_layout()
    fig.savefig(out/"paired_rates.png", dpi=150)
    plt.close(fig)

    final = {v: report["results"][v]["final_tilt"] for v in VARIANTS}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    labels = ["PPG matched", "ECG matched", "ECG available\n(secondary)"]
    x = np.arange(3)
    for lead, offset in [(10, -.18), (5, .18)]:
        values = [final[v]["exact"][str(lead)] for v in VARIANTS]
        bars = axes[0].bar(x+offset, [r["flagged"]/r["total"]*100 for r in values], .36, label=f"Window ends {lead}s before marker")
        axes[0].bar_label(bars, labels=[f"{r['flagged']}/{r['total']}" for r in values], padding=3, fontsize=8)
    axes[0].set(xticks=x, xticklabels=labels, ylabel="Flagged / all markers (%)", title="Same retrospective reserved tilt ECG recordings")
    axes[0].legend(fontsize=7)
    axes[0].set_ylim(0, max(20, axes[0].get_ylim()[1]*1.2))
    controls = [final[v]["all_available_pre_marker_class0"] for v in VARIANTS]
    bars = axes[1].bar(x, [r["flagged"]/r["total"]*100 for r in controls])
    axes[1].bar_label(bars, labels=[f"{r['flagged']}/{r['total']}" for r in controls], padding=3)
    axes[1].set(xticks=x, xticklabels=labels, ylabel="Flagged / all controls (%)", title="Broader class0 alert cost on the same tilt ECG")
    axes[1].set_ylim(0, max(5, axes[1].get_ylim()[1]*1.2))
    fig.tight_layout()
    fig.savefig(out/"tilt_sensor_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    cross = report["matched_normal_test_cross_sensor"]
    values = [[cross[model][sensor]["flag_fraction_scorable"]*100
               for sensor in ["ppg_paired", "ecg_paired"]] for model in ["ppg_paired", "ecg_paired"]]
    ax.imshow(values, cmap="Oranges", vmin=0, vmax=max(1, np.max(values)))
    for i in range(2):
        for j in range(2): ax.text(j, i, f"{values[i][j]:.2f}%", ha="center", va="center")
    ax.set(xticks=[0, 1], xticklabels=["Normal PPG inputs", "Normal ECG inputs"],
           yticks=[0, 1], yticklabels=["PPG-trained forest", "ECG-trained forest"],
           title="Matched normal TEST window flags: identical window IDs")
    fig.tight_layout()
    fig.savefig(out/"normal_cross_sensor.png", dpi=150)
    plt.close(fig)

    preparation = report["preparation"]["variants"]
    for variant in VARIANTS:
        for split in ["train", "val", "test"]:
            _, valid, _ = arrays(out, variant, split)
            preparation[variant][split]["scorable_participants"] = sorted({r["participant_key"] for r in valid})
    p, e = final["ppg_paired"], final["ecg_paired"]
    delta_positive = e["exact"]["5"]["flag_fraction_all"]-p["exact"]["5"]["flag_fraction_all"]
    pc, ec = p["all_available_pre_marker_class0"], e["all_available_pre_marker_class0"]
    delta_controls = ec["flagged"]/ec["total"]-pc["flagged"]/pc["total"]
    if delta_positive <= 0:
        interpretation = "Switching the primary training input to ECG did not improve tilt results in this setup. This does not support PPG/ECG mismatch as the main explanation for missed markers; it does not establish that the sensors or their beat estimates are interchangeable."
    elif delta_controls > 0:
        interpretation = "ECG training raises pre-marker flags but also raises class0 control flags. This is a tradeoff rather than a clear improvement attributable to sensor matching."
    else:
        interpretation = "ECG training raises pre-marker flags without raising the broader class0 count in this matched experiment. This supports a contribution from the training sensor/processing pipeline, with the retrospective and limited-sample boundaries below."
    report["primary_interpretation"] = interpretation
    report["primary_difference_percentage_points"] = dict(
        class1_at_minus5_ecg_minus_ppg=100*delta_positive,
        broader_class0_ecg_minus_ppg=100*delta_controls)
    report["models_sha256"] = {}
    import hashlib
    for variant in VARIANTS:
        report["models_sha256"][variant] = hashlib.sha256((out/"models"/(variant+".joblib")).read_bytes()).hexdigest()
    (out/"report.json").write_text(json.dumps(report, indent=2))
    table = []
    for v in VARIANTS:
        result = final[v]
        controls = result["all_available_pre_marker_class0"]
        table.append(f"| {LABELS[v]} | {preparation[v]['train']['scorable']} | {result['exact']['10']['flagged']}/{result['exact']['10']['total']} | {result['exact']['5']['flagged']}/{result['exact']['5']['total']} | {controls['flagged']}/{controls['total']} |")
    normal_table = []
    for model in ["ppg_paired", "ecg_paired"]:
        a, b = cross[model]["ppg_paired"], cross[model]["ecg_paired"]
        normal_table.append(f"| {LABELS[model]} | {a['flagged']}/{a['scorable']} ({a['flag_fraction_scorable']:.2%}) | {b['flagged']}/{b['scorable']} ({b['flag_fraction_scorable']:.2%}) |")
    text = "\n".join([
        "# Matched WildPPG training sensor comparison", "",
        "Two primary forests differ only in which signal supplies normal beat-rate features: wrist PPG versus synchronized sternum ECG. Participants retain the original 10/3/3 train/validation/test assignment. No tilt labels fit the forests or calibrate thresholds. All model settings stay fixed at 30-second inputs, five-second checks, 11 V2 features, 128 trees, max_samples=128, random_state=42, and the same normal-validation 99th-percentile calibration rule.", "",
        "Both primary pipelines use exactly the same paired-quality bins for histories and eligible windows. Movement labels, sample weights and context model support are identical. Population priors are shared and use paired-quality PPG from normal training people only. Each signal builds its own causal personal history under the same 120-second delayed, bounded updater. The tilt ECG vectors and their reference histories are identical across the two primary models, so their scores differ through the learned forest and normal-validation calibration.", "",
        "## Reserved tilt recordings (retrospective)", "",
        "| Training input | Normal train windows | Class1 at -10s | Class1 at -5s | Broader class0 controls |",
        "|---|---:|---:|---:|---:|", *table, "",
        f"Primary ECG-minus-PPG difference at -5s: {100*delta_positive:+.2f} percentage points. Difference in broader class0 flags: {100*delta_controls:+.2f} percentage points. These are paired experimental results, not independent clinical sensitivity/specificity estimates.", "",
        interpretation, "",
        "The secondary ECG-available run uses more readable ECG bins and different profile histories. Its difference from the paired ECG model includes data availability and sample composition; it cannot be attributed solely to sensor type.", "",
        "## Matched normal test cross-check", "",
        "| Trained on | Tested on matched PPG | Tested on matched ECG |",
        "|---|---:|---:|", *normal_table, "",
        f"The two signals still disagree: among bins passing both gates, median absolute PPG/ECG rate difference is {rates['train']['median_absolute_difference_bpm']:.2f} BPM in training, {rates['val']['median_absolute_difference_bpm']:.2f} BPM in validation and {rates['test']['median_absolute_difference_bpm']:.2f} BPM in test. Passing these heuristic gates does not establish correct heartbeat detection; the validation disagreement deserves further waveform review.", "",
        "## Boundaries", "",
        "This measures the combined training sensor and beat-extraction pipeline. ECG and PPG quality masks differ, and the paired analysis deliberately conditions on both passing. It does not quantify behavior in the discarded noisy PPG periods. ECG quality is a template-based heuristic and can reject genuine irregular physiology. ECG-derived rates are estimated references, not manual heartbeat annotations.", "",
        "The tilt partition and all source recordings were previously examined. It is a retrospective diagnostic, not a fresh independent test. WildPPG and tilt still differ in people, recording protocol, ECG devices/leads and movement; changing the training modality does not remove those differences. Most class1 labels depend only on pressure, and the model receives no pressure. Unknown inputs stay in event denominators.", "",
        "The previous all-dataset V2 is included in report.json as a reference only; comparing it directly with a WildPPG-only model also changes the training cohort. No existing model or root train/validation/test split is replaced.", "",
        "## Reproduce", "",
        "Run `.venv\\Scripts\\python.exe scripts/data_processing/compare_sensors.py` from faintguard for a new default experiment. Recording caches can resume interrupted extraction; a completed experiment refuses to be overwritten. Choose `--output-dir` for a new run. Run `report_sensor_comparison.py`, then open `model/compare_sensors.ipynb` to inspect saved results. The notebook only reads results and plots.",
    ])
    (out/"REPORT.md").write_text(text, encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT)
    summarize(parser.parse_args().output_dir.resolve())
