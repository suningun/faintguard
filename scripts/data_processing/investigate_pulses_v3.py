"""Normal train/validation detector audit; no tilt data or normal test selection."""

from collections import defaultdict
import json
from pathlib import Path
import warnings

import neurokit2 as nk
import numpy as np
from scipy.io import loadmat

from create_ppg_samples import ROOT, write_csv
from compare_sensors import DEFAULT, load_bins
from extract_features_and_split import RejectedWindow
from pulse_cleaning_v3 import CONFIG, GATES, clean_segments, metrics, passes

OUT = ROOT/"data/processed/pulse_extraction_v3"


def second_ecg_rate(raw, time, start, end, fs):
    a, b = np.searchsorted(time, [start-5, end])
    cleaned = nk.ecg_clean(raw[a:b], sampling_rate=fs, method="neurokit")
    peaks = nk.ecg_findpeaks(cleaned, sampling_rate=fs, method="neurokit")["ECG_R_Peaks"]
    beats = time[a+peaks]
    inside = (beats[1:] >= start) & (beats[1:] < end)
    if not inside.any(): return np.nan
    return float(np.median(60/np.diff(beats)[inside]))


def summarize(rows, gate, subset="uniform"):
    result = {}
    for split in ["train", "val"]:
        selected = [r for r in rows if r["split"] == split and r["selection"] == subset and r["reference_valid"]]
        retained = [r for r in selected if r.get(gate+"_valid", False)]
        errors = np.array([abs(r["new_rate_bpm"]-r["ecg_rate_bpm"]) for r in retained])
        people = defaultdict(list)
        for r in selected: people[r["participant_key"]].append(r)
        utilities = []
        for values in people.values():
            good = sum(r.get(gate+"_valid", False) and abs(r["new_rate_bpm"]-r["ecg_rate_bpm"]) <= 5 for r in values)
            bad = sum(r.get(gate+"_valid", False) and abs(r["new_rate_bpm"]-r["ecg_rate_bpm"]) > 5 for r in values)
            utilities.append((good-2*bad)/len(values))
        result[split] = dict(reference_bins=len(selected), retained=len(retained),
            coverage=len(retained)/len(selected) if selected else 0,
            median_absolute_error_bpm=float(np.median(errors)) if len(errors) else None,
            mean_absolute_error_bpm=float(errors.mean()) if len(errors) else None,
            fraction_within5_bpm=float(np.mean(errors <= 5)) if len(errors) else 0,
            macro_utility=float(np.mean(utilities)) if utilities else -1)
    return result


def run():
    if (OUT/"audit.json").exists(): raise FileExistsError("Pulse audit already complete")
    protocol = dict(config=CONFIG, gates=GATES, no_tilt_selection=True,
        selection="Highest uniform-validation macro participant (accurate retained - 2*inaccurate retained)/all reference bins, preferring >=85% within 5 BPM",
        reference="Cached ECG quality >=.9 and an independent NeuroKit ECG detector agrees within max(5 BPM, 5%)",
        samples="100 uniform bins plus up to 100 old-accepted challenge bins per train/validation WildPPG recording",
        runtime="No ECG-based gate in PPG processing or forest training; ECG is offline audit only",
        heldout="Normal test untouched for new-cleaner selection; prior aggregate results already known")
    (OUT/"protocol.json").write_text(json.dumps(protocol, indent=2))
    groups = load_bins(DEFAULT)
    all_rows = []
    for source, rows in groups.items():
        if rows[0]["split"] == "test": continue
        with np.load(ROOT/"data/processed/activity_ppg"/source) as arrays:
            time, raw, segments = arrays["time_seconds"], arrays["ppg"], arrays["segment_id"]
        ecg = loadmat(ROOT/"data/original_data/WildPPG/data"/(Path(source).stem+".mat"),
                      simplify_cells=True, variable_names=["sternum"])["sternum"]["ecg"]["v"]
        filtered = clean_segments(raw, segments, 128)
        uniform = [rows[i] for i in np.linspace(0, len(rows)-1, 100, dtype=int)]
        old_good = [r for r in rows if r["ppg_valid"]]
        challenge = [old_good[i] for i in np.linspace(0, len(old_good)-1, min(100, len(old_good)), dtype=int)]
        for selection, chosen in [("uniform", uniform), ("old_gate_challenge", challenge)]:
            for row in chosen:
                end = row["end_seconds"]
                lo, hi = np.searchsorted(time, [max(0, end-10), end])
                r = {k: row[k] for k in ["source_file", "participant_key", "split", "context", "end_seconds", "ppg_rate_bpm", "ppg_valid", "ecg_rate_bpm", "ecg_quality"]}
                r.update(selection=selection, reference_valid=False, independent_ecg_rate_bpm=np.nan,
                         new_rate_bpm=np.nan, reason="", **{gate+"_valid": False for gate in GATES})
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        reference = second_ecg_rate(ecg, time, end-5, end, 128)
                    r["independent_ecg_rate_bpm"] = reference
                    r["reference_valid"] = bool(row["ecg_quality"] >= .9 and np.isfinite(reference) and
                        abs(reference-row["ecg_rate_bpm"]) <= max(5, .05*reference))
                except (ValueError, IndexError, ZeroDivisionError): pass
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        values = metrics(time[lo:hi], filtered[lo:hi], end-5, end, 128)
                    r.update(new_rate_bpm=values["rate_bpm"], **{k: values[k] for k in ["agreement", "template", "period", "spectral"]})
                    for gate in GATES: r[gate+"_valid"] = passes(values, gate)
                except (RejectedWindow, ValueError, IndexError, ZeroDivisionError) as error:
                    r["reason"] = str(error)
                all_rows.append(r)
        print("Audited normal", rows[0]["split"], source, flush=True)
    fields = list(dict.fromkeys(k for row in all_rows for k in row))
    write_csv(OUT/"audit_windows.csv", fields, all_rows)
    reports = {gate: summarize(all_rows, gate) for gate in GATES}
    eligible = [g for g in GATES if reports[g]["val"]["fraction_within5_bpm"] >= .85 and reports[g]["val"]["retained"] >= 10]
    selected = max(eligible or list(GATES), key=lambda gate: reports[gate]["val"]["macro_utility"])
    report = dict(complete=True, selected_gate=selected, uniform=reports,
        old_gate_challenge={gate: summarize(all_rows, gate, "old_gate_challenge") for gate in GATES},
        protocol=protocol)
    # Baseline and new cleaner share the same independently qualified ECG references.
    report["old_gate_baseline"] = {}
    for split in ["train", "val"]:
        chosen = [r for r in all_rows if r["split"] == split and r["selection"] == "uniform" and r["reference_valid"]]
        valid = [r for r in chosen if r["ppg_valid"]]
        errors = np.array([abs(r["ppg_rate_bpm"]-r["ecg_rate_bpm"]) for r in valid])
        report["old_gate_baseline"][split] = dict(reference_bins=len(chosen), retained=len(valid),
            fraction_within5_bpm=float(np.mean(errors <= 5)) if len(errors) else 0,
            median_absolute_error_bpm=float(np.median(errors)) if len(errors) else None,
            mean_absolute_error_bpm=float(np.mean(errors)) if len(errors) else None)
    (OUT/"audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__": run()
