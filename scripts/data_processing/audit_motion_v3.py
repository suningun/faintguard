"""Compare predeclared movement-ambiguity vetoes on the normal audit only."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from create_ppg_samples import ROOT, write_csv
from prepare_personalized import read_csv
from pulse_cleaning_v3 import clean_segments, motion_overlap, GATES
from investigate_pulses_v3 import OUT


def run():
    if (OUT/"audit_motion.json").exists(): raise FileExistsError("Motion audit exists")
    rows = read_csv(OUT/"audit_windows.csv")
    groups = defaultdict(list)
    for row in rows:
        for key in ["reference_valid", "ppg_valid"]+[g+"_valid" for g in GATES]: row[key] = row[key] == "True"
        for key in ["end_seconds", "new_rate_bpm", "ecg_rate_bpm", "ppg_rate_bpm"]: row[key] = float(row[key])
        groups[row["source_file"]].append(row)
    candidates = {g+("_motion" if veto else ""):dict(gate=g, veto=veto) for g in GATES for veto in [False, True]}
    (OUT/"motion_protocol.json").write_text(json.dumps(dict(candidates=candidates,
        veto="PPG/acceleration power-spectrum cosine >=.8 and current acceleration RMS >=.02g",
        selection="Same validation utility and >=85% within5BPM preference as pulse audit; no tilt or test use"), indent=2))
    for source, selected in groups.items():
        with np.load(ROOT/"data/processed/activity_ppg"/source) as d: t, raw, seg = d["time_seconds"], d["ppg"], d["segment_id"]
        filtered = clean_segments(raw, seg, 128)
        path = ROOT/"data/processed/personalized/recordings/wildppg"/(Path(source).stem+"_motion.npz")
        with np.load(path) as d: mt, acceleration = d["time_seconds"], d["acceleration_g"]
        for row in selected:
            end = row["end_seconds"]
            overlap, rms = motion_overlap(t, filtered, mt, acceleration, end-5, end)
            row.update(motion_overlap=overlap, motion_rms_g=rms)
            for name, settings in candidates.items():
                row[name+"_accepted"] = row[settings["gate"]+"_valid"] and not(settings["veto"] and rms >= .02 and overlap >= .8)
        print("Audited movement ambiguity:", source, flush=True)
    reports = {}
    for name in candidates:
        reports[name] = {}
        for split in ["train", "val"]:
            subset = [r for r in rows if r["selection"] == "uniform" and r["split"] == split and r["reference_valid"]]
            accepted = [r for r in subset if r[name+"_accepted"]]
            errors = np.array([abs(r["new_rate_bpm"]-r["ecg_rate_bpm"]) for r in accepted])
            people = defaultdict(list)
            for r in subset: people[r["participant_key"]].append(r)
            utility = []
            for person_rows in people.values():
                good = sum(r[name+"_accepted"] and abs(r["new_rate_bpm"]-r["ecg_rate_bpm"]) <= 5 for r in person_rows)
                bad = sum(r[name+"_accepted"] and abs(r["new_rate_bpm"]-r["ecg_rate_bpm"]) > 5 for r in person_rows)
                utility.append((good-2*bad)/len(person_rows))
            reports[name][split] = dict(reference_bins=len(subset), retained=len(accepted),
                fraction_within5_bpm=float(np.mean(errors <= 5)) if len(errors) else 0.,
                median_error_bpm=float(np.median(errors)) if len(errors) else None,
                mean_error_bpm=float(errors.mean()) if len(errors) else None,
                utility=float(np.mean(utility)))
    eligible = [n for n in candidates if reports[n]["val"]["fraction_within5_bpm"] >= .85 and reports[n]["val"]["retained"] >= 10]
    selected = max(eligible or list(candidates), key=lambda n: reports[n]["val"]["utility"])
    write_csv(OUT/"audit_motion_windows.csv", list(rows[0]), rows)
    result = dict(complete=True, selected=selected, settings=candidates[selected], reports=reports)
    (OUT/"audit_motion.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__": run()
