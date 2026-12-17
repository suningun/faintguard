"""Causal five-second ECG bins and exact-offset probes; no model fitting."""

from collections import defaultdict
import json

import numpy as np

from create_ppg_samples import ROOT, write_csv
from prepare_personalized import read_csv
from evaluate_tilt import ANALYSIS, choose_ecg_lead


def ecg_bin(values, start, end):
    a, b = max(0, round((start-5)*200)), round(end*200)
    lead, leads = choose_ecg_lead(values[a:b, 1:], 200)
    if lead is None: return float("nan"), False
    beats = values[a+leads[lead].peak_samples, 0]
    mask = (beats[1:] >= start-1e-7) & (beats[1:] < end-1e-7)
    if not mask.any(): return float("nan"), False
    return float(np.median(60/np.diff(beats)[mask])), True


def main():
    out = ROOT/"data/processed/iforest_v2_experiment"
    if (out/"tilt_bins.csv").exists(): raise FileExistsError("Tilt cache exists")
    previous = ROOT/"data/processed/tilt_near_event"
    events = read_csv(previous/"events.csv")
    controls = read_csv(previous/"controls.csv")
    grouped = defaultdict(list)
    for row in events: grouped[row["source_recording"]].append(row)
    regular, probes = [], []
    for number, (source, source_events) in enumerate(sorted(grouped.items()), 1):
        stop = round((max(float(r["candidate_seconds"]) for r in source_events)-5)*200)
        values = np.loadtxt(ANALYSIS/"data/tilt-data"/source, delimiter=",", usecols=(0, 2, 3), max_rows=stop)
        assert np.allclose(values[:, 0], np.arange(stop)/200, atol=1e-6, rtol=0)
        # Continue to the last available five-second tick before the marker.
        grid_end = max(float(r["candidate_seconds"]) for r in source_events)
        # The exact -5s probe may end earlier than the last deployment tick.
        required = max(int(np.ceil(grid_end/5)-1)*5, stop/200)
        if required > stop/200:
            values = np.loadtxt(ANALYSIS/"data/tilt-data"/source, delimiter=",", usecols=(0, 2, 3), max_rows=round(required*200))
        for end in range(5, int(required)+1, 5):
            rate, valid = ecg_bin(values, end-5, end)
            regular.append(dict(source_file=source, end_seconds=end, context="low", rate_bpm=rate, valid=valid))
        for event in source_events:
            marker = float(event["candidate_seconds"])
            for lead in [10, 5]:
                end = marker-lead
                bins = [ecg_bin(values, end-60+5*i, end-55+5*i) for i in range(12)]
                probes.append(dict(source_file=source, sample_file=event["sample_file"],
                    candidate_seconds=marker, candidate_signals=event["candidate_signals"], end_seconds=end, lead_seconds=lead,
                    rates=json.dumps([r for r, _ in bins]), valid_bins=json.dumps([v for _, v in bins])))
        print(f"[{number}/{len(grouped)}] ECG cache: {source}", flush=True)
    write_csv(out/"tilt_bins.csv", list(regular[0]), regular)
    write_csv(out/"tilt_probes.csv", list(probes[0]), probes)
    write_csv(out/"tilt_controls.csv", list(controls[0]), controls)
    (out/"tilt_cache.json").write_text(json.dumps(dict(complete=True,
        regular_bins=len(regular), valid_bins=sum(r["valid"] for r in regular), probes=len(probes),
        context="low assumed", detector="ECG1/2 choice uses only the current five seconds and preceding five seconds"), indent=2))


if __name__ == "__main__": main()
