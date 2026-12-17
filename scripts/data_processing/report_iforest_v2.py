"""Plots and readable report for the fixed V2 experiment."""

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from create_ppg_samples import ROOT
from prepare_personalized import read_csv
from experiment_iforest_v2 import OUT, ARTIFACTS


def generate():
    report = json.loads((OUT/"report.json").read_text())
    selection = json.loads((OUT/"development_selection.json").read_text())
    candidates = selection["candidates"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    labels = [f"{r['window_seconds']}s / {r['max_samples']}" for r in candidates]
    x = np.arange(len(candidates))
    axes[0].bar(x-.18, [r["development"]["exact"]["5"]["flag_fraction_all"]*100 for r in candidates], .36, label="Class1 at -5s")
    axes[0].bar(x+.18, [r["development"]["controls"]["flagged"]/r["development"]["controls"]["total"]*100 for r in candidates], .36, label="Matched class0")
    axes[0].set(xticks=x, xticklabels=labels, ylabel="Flagged (%)", title="Development comparisons only")
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].legend(fontsize=8)
    base, new = report["baseline_final"], report["final_tilt"]
    labels = ["Class1 at -10s", "Class1 at -5s", "Matched class0"]
    old_values = [base["exact"]["10"]["flagged"], base["exact"]["5"]["flagged"], base["controls"]["flagged"]]
    new_values = [new["exact"]["10"]["flagged"], new["exact"]["5"]["flagged"], new["controls"]["flagged"]]
    denominators = [new["exact"]["10"]["total"], new["exact"]["5"]["total"], new["controls"]["total"]]
    x = np.arange(3)
    for shift, values, label in [(-.18, old_values, "Original"), (.18, new_values, "V2")]:
        bars = axes[1].bar(x+shift, np.array(values)/denominators*100, .36, label=label)
        axes[1].bar_label(bars, labels=[f"{a}/{b}" for a, b in zip(values, denominators)], padding=3)
    axes[1].set(xticks=x, xticklabels=labels, ylabel="Flagged / all selected windows (%)", title="Reserved 23 recordings: retrospective final check", ylim=(0, 20))
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT/"model_comparison.png", dpi=150)
    plt.close(fig)

    test = report["normal_test"]
    contexts = list(test["by_context"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    coverage = [test["by_context"][c]["scorable"]/test["by_context"][c]["total"]*100 for c in contexts]
    bars = axes[0].bar(contexts, coverage)
    axes[0].bar_label(bars, fmt="%.1f%%", padding=3)
    axes[0].set(ylabel="Scorable windows (%)", title="Normal test coverage: unknown windows stay in denominator", ylim=(0, 105))
    axes[0].tick_params(axis="x", rotation=40)
    fractions = [test["by_context"][c]["flag_fraction_scorable"]*100 if test["by_context"][c]["scorable"] else 0 for c in contexts]
    bars = axes[1].bar(contexts, fractions)
    axes[1].bar_label(bars, labels=[f"{test['by_context'][c]['flagged']}/{test['by_context'][c]['scorable']}" for c in contexts], padding=3)
    axes[1].set(ylabel="Flagged / scorable windows (%)", title="Normal test flags, conditional on usable signal", ylim=(0, max(5, max(fractions)*1.3)))
    axes[1].tick_params(axis="x", rotation=40)
    fig.tight_layout()
    fig.savefig(OUT/"normal_coverage.png", dpi=150)
    plt.close(fig)

    example = "038-1955.csv"
    marker = 2651.905
    old = [r for r in read_csv(ROOT/"data/processed/tilt_near_event/stream.csv") if r["source_recording"] == example and marker-90 <= float(r["end_seconds"]) < marker]
    new = [r for r in read_csv(OUT/"tilt_stream.csv") if r["source_file"] == example and marker-90 <= float(r["end_seconds"]) < marker]
    bundle = joblib.load(ARTIFACTS/"isolation_forest.joblib")
    original_threshold = json.loads((ROOT/"data/processed/tilt_near_event/report.json").read_text())["threshold"]
    fig, ax = plt.subplots(figsize=(11, 4))
    for rows, threshold, label in [(old, original_threshold, "Original model"), (new, bundle["thresholds"]["low"], "V2 model")]:
        ax.plot([float(r["end_seconds"])-marker for r in rows],
                [float(r["score"])-threshold if r["scorable"] == "True" else np.nan for r in rows], "o-", label=label)
    ax.axhline(0, color="red", ls="--", label="Each model's own alert threshold")
    ax.set(xlabel="Seconds relative to provisional marker", ylabel="Score minus that model's calibrated threshold",
           title="Previously missed sustained decline: class1/28-class1.csv")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT/"recovered_example.png", dpi=150)
    plt.close(fig)
    final = report["final_tilt"]
    all_results = report["all_tilt_descriptive"]
    broad = report["broad_class0_paired_final"]
    markdown = f"""# FaintGuard Isolation Forest V2 experiment

The selected experimental candidate uses {report['selected']['window_seconds']} seconds, checked every five seconds, with 128 trees per fitted context forest and max_samples=128. Eleven compact rate-level and directional-trend features replace the redundant 17-column representation. Movement-specific forests use a pooled fallback for contexts with insufficient data. Personal updates are delayed 120 seconds and remain bounded. No ECG or pressure is used to train the model or to decide PPG quality.

## Results

| Evaluation | Original | V2 |
|---|---:|---:|
| Reserved recordings, exact -10s | {base['exact']['10']['flagged']}/{base['exact']['10']['total']} | {final['exact']['10']['flagged']}/{final['exact']['10']['total']} |
| Reserved recordings, exact -5s | {base['exact']['5']['flagged']}/{base['exact']['5']['total']} | {final['exact']['5']['flagged']}/{final['exact']['5']['total']} |
| Reserved matched class0 controls | {base['controls']['flagged']}/{base['controls']['total']} | {final['controls']['flagged']}/{final['controls']['total']} |
| Reserved broader class0 controls | {broad['original']['flagged']}/{broad['original']['total']} | {broad['v2']['flagged']}/{broad['v2']['total']} |
| All recordings, exact -5s (descriptive) | 1/94 | {all_results['exact']['5']['flagged']}/{all_results['exact']['5']['total']} |

All-recording matched class0 flags are {all_results['controls']['flagged']}/84 (previously 2/84). The V2 forest flags {all_results['exact']['5']['includes_hr']['flagged']}/24 markers involving heart rate at -5s. Sixty-second inputs did not win the predeclared development selection after accounting for matched-control flags.

The larger common class0 comparison shows an important cost: control flags rise from {broad['original']['flagged']/broad['original']['total']:.2%} to {broad['v2']['flagged']/broad['v2']['total']:.2%}. Matched controls alone obscure this tradeoff. These are provisional no-marker controls, not confirmed clinically normal periods.

Normal test: {test['flagged']}/{test['scorable']} scorable windows flagged ({test['flag_fraction_scorable']:.2%}). Only {test['scorable']}/{test['total']} attempted windows were scorable ({test['coverage']:.2%}). Low-context coverage is {test['by_context']['low']['scorable']}/{test['by_context']['low']['total']}. This is a significant limitation: quality-deferred windows are UNKNOWN, not normal predictions. The model has not been promoted over the original artifacts.

## Evaluation boundaries

Normal people retain the existing participant-disjoint train/val/test assignment. Quality priors and all forest fitting use normal training people; each threshold uses normal validation windows only. Six configurations (15/30/60 seconds x max_samples 128/256) are compared using 34 development tilt recordings. The winner is fixed before the 23 reserved recordings are scored. However, earlier work summarized all these recordings; this retrospective partition is not independent external validation. Repeated events from one recording are correlated.

Class1 markers are waveform-rule candidates, not confirmed faint onset. Most are pressure-only. Tilt inference uses ECG and assumes low motion, whereas training and its quality gate use wrist PPG. The absolute coverage and false-alarm statistics cannot be transferred directly to a watch.

## Pulse quality audit

On 277 bins with a qualifying synchronized ECG reference from three normal training WildPPG recordings, the old pulse estimates had median/mean absolute errors of 5.07/16.58 BPM. The PPG-only correlation gate retains 89 bins with median/mean errors of 0.93/6.38 BPM. This is a detector-based convenience audit, not manual beat annotation or an unbiased population estimate. A period-guided peak-spacing prototype retained 114 bins but worsened mean error to 16.73 BPM and was rejected. It is not used by the selected model.

The gate uses waveform evidence, not normal rate or maximum allowed slope. Synthetic tests check that a sustained rate decline and clean slow pulses remain usable. Irregular physiological signals can still fail periodicity checks; rejected ECG/PPG inputs remain explicit unknowns and are retained in event denominators.

## Reproduce

Open `model/train_v2.ipynb`, then `model/test_v2.ipynb`, using the FaintGuard kernel. The training notebook refits only the selected normal-data configuration. The testing notebook only scores and reports; it never fits or recalibrates. Preparation and experiment logic stay under `scripts/data_processing`.

For a fresh full experiment, choose new output directories; the preparation scripts protect existing outputs. `protocol.json` records the exact candidate set and recording assignment. The scripts currently use the documented default experiment roots; changing roots for a new experiment requires changing those roots consistently.

Reference for why wearable beat quality must be checked: [Charlton et al., Detecting beats in the photoplethysmogram](https://pmc.ncbi.nlm.nih.gov/articles/PMC9393905/).
"""
    (OUT/"REPORT.md").write_text(markdown, encoding="utf-8")
    return OUT


if __name__ == "__main__": print(generate())
