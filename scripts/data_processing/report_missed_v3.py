"""Reviewable case table, diagnostic figures and recommendations; no promotion."""

from collections import defaultdict
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from create_ppg_samples import write_csv
from prepare_personalized import read_csv
from diagnose_missed_v3 import OUT,V3


def generate():
    report=json.loads((OUT/"report.json").read_text())
    recent=json.loads((OUT/"recent_reference.json").read_text())
    audit=json.loads((OUT/"ecg_audit.json").read_text())
    rows=read_csv(OUT/"windows.csv")
    with np.load(OUT/"features.npz") as d:rates=d["rates"]
    stream=defaultdict(list)
    for r in read_csv(V3/"tilt_stream.csv"):stream[r["source_file"]].append(r)
    future={r["sample_file"]:r for r in read_csv(OUT/"future_outcomes_only.csv")}
    bin_audit=read_csv(OUT/"ecg_window_audit.csv")
    independent={r["sample_file"]:r for r in bin_audit}
    events=[r for r in rows if r["partition"]=="reserved" and r["class"]=="1"]
    detailed=[]
    for row in events:
        marker=float(row["candidate_seconds"])
        warnings=[r for r in stream[row["source_file"]] if marker-30<=float(r["end_seconds"])<marker and r["flagged"]=="True"]
        values=rates[int(row["vector_index"])]
        r=dict(sample_file=row["sample_file"],source_file=row["source_file"],candidate_signals=row["candidate_signals"],
            original_flag=row["flagged"]=="True",original_score=float(row["score"]),
            first10_bpm=float(row["first10_bpm"]),last10_bpm=float(row["last10_bpm"]),net_change_bpm=float(row["net_change_bpm"]),
            relative_drop=float(row["relative_drop"]),current_profile_baseline_bpm=float(row["baseline_bpm"]),
            current_profile_scale_bpm=float(row["scale_bpm"]),recent_anchor_bpm=float(row["recent_anchor_bpm"]),
            recent_scale_bpm=float(row["recent_scale_bpm"]),recent_person_deviation=float(row["recent_person_deviation"]),
            change120_bpm=float(row["change_120s_bpm"]),
            recent_reference_flag=-float(row["recent_person_deviation"])>recent["threshold"],
            any_flag_last30=bool(warnings),first_warning_lead_seconds=marker-float(warnings[0]["end_seconds"]) if warnings else "",
            rate_bins_bpm=json.dumps(values.tolist()),
            independent_disagreement_bins=int(independent[row["sample_file"]]["disagreeing_bins"]),
            diagnostic_only_minimum_future_rate_bpm=float(future[row["sample_file"]]["minimum_future_bin_bpm"]))
        detailed.append(r)
    write_csv(OUT/"reserved_cases.csv",list(detailed[0]),detailed)
    missed=[r for r in detailed if not r["original_flag"]]
    write_csv(OUT/"missed_27_review.csv",list(detailed[0]),missed)
    report["case_review"]=dict(exact_minus5_misses=len(missed),pressure_only_misses=sum(r["candidate_signals"]=="pressure" for r in missed),
        hr_involving_misses=sum("heart rate" in r["candidate_signals"] for r in missed),
        missed_with_at_least10percent_30s_drop=sum(r["relative_drop"]>=.1 for r in missed),
        missed_with_at_least10bpm_120s_fall=sum(r["change120_bpm"]<=-10 for r in missed),
        exact_missed_but_warned_last30=[r["sample_file"] for r in missed if r["any_flag_last30"]],
        events_without_any_flag_last30=sum(not r["any_flag_last30"] for r in detailed),
        recent_reference_newly_flagged=[r["sample_file"] for r in missed if r["recent_reference_flag"]],
        recent_reference_lost=[r["sample_file"] for r in detailed if r["original_flag"] and not r["recent_reference_flag"]])
    report["recent_reference_diagnostic"]=recent
    report["independent_ecg_diagnostic"]=audit
    (OUT/"report.json").write_text(json.dumps(report,indent=2))

    colors={"class0_unflagged":"#bbbbbb","class0_flagged":"#cc8800","class1_missed":"#2675bb","class1_flagged":"#c73535"}
    labels={"class0_unflagged":"Unflagged class0 (1222)","class0_flagged":"Flagged class0 (34)","class1_missed":"Missed class1 (27)","class1_flagged":"Flagged class1 (4)"}
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for group in colors:
        selected=[r for r in rows if r["partition"]=="reserved" and r["group"]==group and r["scorable"]=="True"]
        for ax,key in [(axes[0],"relative_drop"),(axes[1],"recent_person_deviation")]:
            ax.scatter([float(r[key]) for r in selected],[float(r["score"]) for r in selected],
                color=colors[group],s=14 if group.startswith("class0") else 60,
                marker="x" if group=="class1_missed" else "o",alpha=.4 if group=="class0_unflagged" else .9,label=labels[group])
    for ax in axes:ax.axhline(report["threshold"],color="black",ls="--",label="V3 threshold");ax.grid(alpha=.15)
    axes[0].set(xlabel="Fractional rate fall: first10s to last10s",ylabel="Frozen V3 score",title="Large falls and variability drive many flags")
    axes[1].axvline(-recent["threshold"],color="green",ls=":",label="Normal-calibrated recent-reference cutoff")
    axes[1].set(xlabel="Deviation from previous 5min (excluding current 30s)",ylabel="Frozen V3 score",title="Recent personal reference supplies different information")
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    fig.tight_layout();fig.savefig(OUT/"feature_overlap.png",dpi=150);plt.close(fig)

    fig,axes=plt.subplots(9,3,figsize=(15,24))
    for ax,row in zip(axes.flat,missed):
        x=np.arange(6)*5-32.5
        y=np.array(json.loads(row["rate_bins_bpm"]))
        ax.plot(x,y,"o-",ms=3,label="Input medians")
        ax.axhline(row["recent_anchor_bpm"],color="green",ls=":",label="Past-only anchor")
        f=np.array(json.loads(future[row["sample_file"]]["observed_future_rates_0_30s"]))
        ax.plot(np.arange(6)*5+2.5,f,".-",color="grey",alpha=.8,label="Outcome only")
        ax.axvspan(0,30,color="grey",alpha=.1)
        ax.axvline(-5,color="red",ls="--",lw=.7)
        ax.axvline(0,color="black",ls="--",lw=.7)
        short=row["sample_file"].split("/")[1]
        ax.set_title(f"{short} | {row['candidate_signals']}\nscore {row['original_score']:.3f}; recent flag {row['recent_reference_flag']}",fontsize=8)
        ax.set(xlim=(-35,30),xlabel="Seconds relative to marker",ylabel="BPM")
        ax.tick_params(labelsize=7)
    handles,legend=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,legend,loc="upper center",ncol=3)
    fig.suptitle("All 27 exact -5s misses: future outcomes are descriptive and never prediction inputs",y=.995)
    fig.tight_layout(rect=(0,0,1,.98));fig.savefig(OUT/"all_27_cases.png",dpi=120);plt.close(fig)

    summary=report["summary"]["reserved"]
    compare=[]
    for group in ["class1_missed","class1_flagged","class0_flagged","class0_unflagged"]:
        v=summary[group]
        compare.append(f"| {group} | {v['windows']} | {v['net_change_bpm']['median']:.1f} | {v['relative_drop']['median']:.1%} | {v['score']['median']:.3f} |")
    trend=report["ablations"]["trend_only"]["partitions"]
    rec=recent["partitions"]
    totals={part:{label:sum(r["partition"]==part and r["class"]==str(label) for r in rows) for label in [0,1]} for part in ["development","reserved"]}
    baseline={part:{label:sum(r["partition"]==part and r["class"]==str(label) and r["flagged"]=="True" for r in rows) for label in [0,1]} for part in ["development","reserved"]}
    text=["# V3: missed class1 review and candidate changes", "",
        "All features and predictions below remain causal at the exact cutoff five seconds before the provisional marker. Historical context ends before the current 30-second observation. Samples after the marker appear only in a separate outcome audit and the grey part of the case gallery; no prediction uses them.", "",
        "## What the 27 misses contain", "",
        f"There are 19 pressure-only and eight HR-involving label descriptions. Only {report['case_review']['missed_with_at_least10percent_30s_drop']}/27 have a first10-to-last10 rate fall of at least 10%. Six have a fall exceeding 10 BPM over 120 seconds, which is partly outside the current observation. These are descriptive bins, not medical decision rules.", "",
        "| Group | Windows | Median signed first10-to-last10 change (BPM) | Median fractional fall | Median score |",
        "|---|---:|---:|---:|---:|",*compare,"",
        "The 27 count is an exact-time window miss count. One of them, class1/93-class1.csv, was flagged on the five-second grid earlier in the previous 30 seconds. Thus 26/31 events had no flag anywhere in that 30-second horizon, versus 27/31 not flagged at the exact -5s probe.", "",
        "## Control flags", "",
        "The 34 class0 flags come from seven recordings; 24 come from 060-1987.csv and 123-1943.csv. Thirty-one show a negative window rate change, so merely restricting alarms to declining windows will not solve the problem. Some are elevated personal levels, some are substantial rate changes and some contain suspect single-bin drops. Class0 means no supplied marker in the next 30 seconds; it does not certify medically normal physiology.", "",
        "Independent ECG methods disagree with the original rate in at least one bin in 4/34 flagged controls, versus 0/34 sampled unflagged controls and 0/27 misses. This is evidence for reference review, not manual proof of artifact. An alternative-current-window counterfactual still flags 24 of 28 scorable flagged-control windows, with six unknown; it is not 24/34 verified false alarms. Histories were not rebuilt in this counterfactual.", "",
        "## Model and reference diagnostics", "",
        "| Diagnostic | Development class1 | Development class0 | Reviewed reserved class1 | Reviewed reserved class0 |",
        "|---|---:|---:|---:|---:|",
        f"| Frozen V3 | {baseline['development'][1]}/{totals['development'][1]} | {baseline['development'][0]}/{totals['development'][0]} | {baseline['reserved'][1]}/{totals['reserved'][1]} | {baseline['reserved'][0]}/{totals['reserved'][0]} |",
        f"| Normal-only trend IF | {trend['development']['1']['flagged']}/{totals['development'][1]} | {trend['development']['0']['flagged']}/{totals['development'][0]} | {trend['reserved']['1']['flagged']}/{totals['reserved'][1]} | {trend['reserved']['0']['flagged']}/{totals['reserved'][0]} |",
        f"| Normal-calibrated recent-reference falling-rate score | {rec['development']['1']['flagged']}/{totals['development'][1]} | {rec['development']['0']['flagged']}/{totals['development'][0]} | {rec['reserved']['1']['flagged']}/{totals['reserved'][1]} | {rec['reserved']['0']['flagged']}/{totals['reserved'][0]} |", "",
        "Denominators retain unknown inputs, including the one unscorable reserved class0 cutoff. Trend-only IF uses the same 128 trees, max_samples=128 and 99th-percentile normal validation calibration, with the three level coordinates removed. No tilt label fits its trees or threshold. Level-only IF performs poorly (141 class0 flags, three class1 flags in the reviewed reserved set).", "",
        f"The recent-reference prototype is a calibrated one-sided score, NOT a newly validated Isolation Forest. It compares the current last10s median with a median/MAD of prior same-context rates from [cutoff-300s, cutoff-30s], requires at least 12 valid history bins, and floors the scale at 2 BPM. The threshold {recent['threshold']:.4f} is the normal PPG validation 99th percentile. It flags 2/218 eligible low-context normal validation windows and 0/115 eligible low-context normal test windows. These are small, overlapping, quality-qualified subsets, not full-day coverage or proof of zero false alarms.", "",
        "It newly flags class1/2, /78, /90 and /92 but loses the existing class1/37 flag. That case falls rapidly from a temporary high rate toward its recent baseline; a level-vs-anchor score alone misses the trajectory. Do not deploy the prototype or OR-combine its alerts with IF without re-calibrating the complete policy.", "",
        "Lowering the original threshold does not address the overlap: a threshold of 0.60 gives eight class1 flags and 138 class0 flags, versus four and 34 at the existing threshold. The threshold sweep is diagnostic only and no replacement threshold is selected from it.", "",
        "## Recommended changes", "",
        "1. Add past-only, same-context personal anchors, within-person variability, history confidence and 60/120-second changes. Population priors remain a startup fallback rather than the sole physiological reference. The candidate above is evidence that history helps some misses.",
        "2. Separate dynamic-change warnings from population-level rarity. Trend-only IF reduces control flags with unchanged class1 count here. Test recent-reference features within a dynamics model and calibrate the final combined alert policy; naive unions can raise false alerts.",
        "3. Audit and correct the ECG benchmark before optimizing more models against its suspect drops. Rebuild complete histories if an ECG extractor changes. Improve signal quality rather than declaring isolated drops clinically normal or abnormal from rate alone.",
        "4. Review the event labels and collect abnormal wrist PPG with meaningful onset annotations. Heart-rate-only features have little pre-cutoff separation for many pressure-only candidates. Evaluate additional PPG waveform features on actual PPG events; ECG-only testing cannot validate those features.",
        "5. Evaluate false alert episodes per wear-hour, coverage and warning time on new recordings. Three overlapping 30-second scores share data and are not independent confirmations. These recordings have now been inspected for diagnosis; the numbers are retrospective hypothesis-generating evidence, not fresh held-out performance.", "",
        "No production model, threshold or data split is replaced. The complete per-window feature table is windows.csv, the 27-case review is missed_27_review.csv, and future outcomes are separately marked in future_outcomes_only.csv.", "",
        "References: [scikit-learn novelty detection](https://scikit-learn.org/stable/modules/outlier_detection.html), [review of syncope response patterns](https://pmc.ncbi.nlm.nih.gov/articles/PMC11292037/).",
    ]
    (OUT/"REPORT.md").write_text("\n".join(text),encoding="utf-8")
    return report


if __name__=="__main__":generate()
