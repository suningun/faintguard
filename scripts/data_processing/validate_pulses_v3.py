"""One held-out normal audit after freezing cleaning; never selects settings."""

from collections import defaultdict
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.io import loadmat

from create_ppg_samples import ROOT, write_csv
from compare_sensors import DEFAULT, load_bins
from prepare_personalized import read_csv
from investigate_pulses_v3 import OUT, second_ecg_rate


def summary(rows, prefix):
    reference = [r for r in rows if r["reference_valid"]]
    retained = [r for r in reference if r[prefix+"_valid"]]
    errors = np.array([abs(r[prefix+"_bpm"]-r["ecg_bpm"]) for r in retained])
    return dict(reference_bins=len(reference), retained=len(retained),
        coverage=len(retained)/len(reference),
        median_error_bpm=float(np.median(errors)) if len(errors) else None,
        mean_error_bpm=float(np.mean(errors)) if len(errors) else None,
        within5_bpm=float(np.mean(errors <= 5)) if len(errors) else None)


def run():
    if (OUT/"heldout_audit.json").exists(): raise FileExistsError("Held-out audit already complete")
    selected = json.loads((OUT/"audit_motion.json").read_text())["selected"]
    groups = load_bins(DEFAULT)
    result = []
    for source, rows in groups.items():
        if rows[0]["split"] != "test": continue
        cleaned = {float(r["end_seconds"]): r for r in read_csv(OUT/"recordings_clean/wildppg"/(Path(source).stem+".csv"))}
        with np.load(ROOT/"data/processed/activity_ppg"/source) as d: time = d["time_seconds"]
        raw = loadmat(ROOT/"data/original_data/WildPPG/data"/(Path(source).stem+".mat"),
                      simplify_cells=True, variable_names=["sternum"])["sternum"]["ecg"]["v"]
        for index in np.linspace(0, len(rows)-1, 200, dtype=int):
            old = rows[index]
            end = old["end_seconds"]
            new = cleaned[end]
            r = dict(source_file=source, participant_key=old["participant_key"], end_seconds=end,
                old_bpm=old["ppg_rate_bpm"], old_valid=old["ppg_valid"],
                new_bpm=float(new["rate_bpm"]), new_valid=new["valid"] == "True",
                ecg_bpm=old["ecg_rate_bpm"], independent_ecg_bpm=np.nan, reference_valid=False)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    reference = second_ecg_rate(raw, time, end-5, end, 128)
                r["independent_ecg_bpm"] = reference
                r["reference_valid"] = bool(old["ecg_quality"] >= .9 and np.isfinite(reference) and
                    abs(reference-old["ecg_rate_bpm"]) <= max(5, .05*reference))
            except (ValueError, IndexError, ZeroDivisionError): pass
            result.append(r)
        print("Held-out pulse audit:", source, flush=True)
    write_csv(OUT/"heldout_audit_windows.csv", list(result[0]), result)
    common = [r for r in result if r["old_valid"] and r["new_valid"]]
    report = dict(complete=True, selected_cleaning=selected,
        sample_plan="200 uniformly spaced existing candidate bins per held-out WildPPG person; unchanged after selection",
        old=summary(result, "old"), new=summary(result, "new"),
        common_old=summary(common, "old"), common_new=summary(common, "new"),
        reference="Two agreeing ECG detectors with original shape quality >=.9; estimated, not manually annotated")
    (OUT/"heldout_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__": run()
