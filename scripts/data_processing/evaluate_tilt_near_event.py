"""Replay 30-second ECG windows every five seconds; probe 5/10 s before markers."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from create_ppg_samples import ROOT, write_csv
from evaluate_tilt import ANALYSIS, extract_ecg_features, select_targets
from extract_features_and_split import RejectedWindow
from prepare_personalized import CONFIG, PersonalProfile


def schedule(events, fs=200):
    final = max(round(float(row["candidate_seconds"])*fs) for row in events)
    ticks = set(range(30*fs, final, 5*fs))
    probes = defaultdict(list)
    for row in events:
        marker = round(float(row["candidate_seconds"])*fs)
        for lead in [10,5]:
            endpoint = marker-lead*fs
            if endpoint >= 30*fs:
                probes[endpoint].append((row,lead))
    return ticks, probes


def update_once(profile, features, deviations, first=False):
    if first:
        return sum(profile.update(["low"]*6,features[:6],deviations,features[6:]))*5
    if np.max(np.abs(deviations)) > CONFIG["freeze_deviation_limit"]:
        return 0
    # The latest five seconds are new; the first five bins overlap earlier checks.
    return int(profile.update(["low"],features[5:6],deviations[5:6],features[6:])[0])*5


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"data/processed/tilt_near_event")
    args=parser.parse_args(argv)
    output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=False)
    model_file=ROOT/"model/artifacts/isolation_forest.joblib"
    fingerprint=hashlib.sha256(model_file.read_bytes()).hexdigest()
    bundle=joblib.load(model_file)
    if bundle["motion_rules"]["config"] != CONFIG:
        raise ValueError("Profile settings differ from saved model")
    with (ANALYSIS/"data/tilt_data_classes/manifest.csv").open() as handle:
        manifest=list(csv.DictReader(handle))
    positive={ (r["source_recording"],r["candidate_seconds"]):r for r in manifest if r["class"]=="1" }
    grouped=defaultdict(list)
    for row in positive.values():grouped[row["source_recording"]].append(row)
    controls=[r for r in select_targets(manifest) if r["class"]=="0"]
    report=dict(complete=False,window_seconds=30,stride_seconds=5,context_assumption="low",
                threshold=bundle["threshold"],model_sha256=fingerprint,events=len(positive),
                persistence_checks=3,warning_evaluation_seconds=30,
                exact_probes="Retrospective event-aligned window cutoffs; these need not fall on the fixed five-second grid",
                update_policy="Score/reference before update; update initial 30 s once, then new 5 s only; no updates at extra probes",
                limitations=["Markers are provisional waveform-rule candidates, not confirmed faint-onset annotations",
                             "ECG rather than wrist PPG; low wrist motion assumed, not measured",
                             "Five-second deployment stride differs from non-overlapping training replay",
                             "Unchanged model, threshold and feature schema; diagnostic rather than clinical validation"])
    stream=[]; probes_out=[]; vectors=[]
    try:
        for number,(source,events) in enumerate(sorted(grouped.items()),1):
            ticks,probes=schedule(events)
            endpoints=sorted(ticks|set(probes))
            stop=max(endpoints)
            values=np.loadtxt(ANALYSIS/"data/tilt-data"/source,delimiter=",",usecols=(0,2,3),max_rows=stop,ndmin=2)
            if len(values)!=stop or not np.allclose(values[:,0],np.arange(stop)/200,atol=1e-6,rtol=0):
                raise ValueError(f"Unexpected sampling/timing: {source}")
            profile=PersonalProfile(bundle["population_priors"]["contexts"])
            first=True
            for endpoint in endpoints:
                end=endpoint/200;start=end-30
                row=dict(source_recording=source,start_seconds=start,end_seconds=end,scorable=False,
                         selected_lead="",reason="",score="",flagged=False,baseline_bpm="",scale_bpm="",
                         eligible_history_seconds="",updated_seconds=0)
                try:
                    features,lead,_=extract_ecg_features(values,start,end)
                    baseline,scale,seconds,_,_=profile.reference("low")
                    deviation=(features[:6]-baseline)/scale
                    vector=np.r_[features,deviation]
                    index=len(vectors);vectors.append(vector)
                    row.update(scorable=True,selected_lead=lead,baseline_bpm=baseline,scale_bpm=scale,
                               eligible_history_seconds=seconds,vector_index=index)
                except RejectedWindow as error:
                    row["reason"]=str(error)
                    row["vector_index"]=-1
                for event,lead_seconds in probes.get(endpoint,[]):
                    probes_out.append(dict(**row,sample_file=event["sample_file"],
                        candidate_seconds=float(event["candidate_seconds"]),lead_seconds=lead_seconds,
                        candidate_signals=event["candidate_signals"]))
                if endpoint in ticks:
                    if row["scorable"]:
                        row["updated_seconds"]=update_once(profile,features,deviation,first)
                    first=False
                    stream.append(row)
            print(f"[{number}/{len(grouped)}] {source}: {len(ticks)} five-second checks",flush=True)
        X=np.array(vectors).reshape(-1,17)
        scores=-bundle["model"].score_samples(X)
        for row in stream+probes_out:
            if row["scorable"]:
                row["score"]=float(scores[row["vector_index"]])
                row["flagged"]=row["score"]>bundle["threshold"]
        per_source=defaultdict(list)
        for row in stream:per_source[row["source_recording"]].append(row)
        for rows in per_source.values():
            count=0
            for row in rows:
                count=count+1 if row["scorable"] and row["flagged"] else 0
                row["consecutive_flags"]=count
                row["persistent_flag"]=count>=3
        event_results=[]
        for event in positive.values():
            marker=float(event["candidate_seconds"])
            recent=[r for r in per_source[event["source_recording"]] if marker-30<=r["end_seconds"]<marker]
            flagged=[r for r in recent if r["flagged"]]
            persistent=[r for r in recent if r["persistent_flag"]]
            result=dict(sample_file=event["sample_file"],source_recording=event["source_recording"],
                        candidate_seconds=marker,candidate_signals=event["candidate_signals"],
                        recent_checks=len(recent),scorable_recent_checks=sum(r["scorable"] for r in recent),
                        any_flag_last30=bool(flagged),persistent_flag_last30=bool(persistent),
                        first_flag_warning_seconds=marker-flagged[0]["end_seconds"] if flagged else "",
                        first_persistent_warning_seconds=marker-persistent[0]["end_seconds"] if persistent else "")
            for lead in [10,5]:
                selected=[r for r in per_source[event["source_recording"]] if r["end_seconds"]<=marker-lead]
                row=selected[-1]
                result[f"grid_at_least_{lead}s_actual_lead"]=marker-row["end_seconds"]
                result[f"grid_at_least_{lead}s_flagged"]=row["flagged"]
                result[f"grid_at_least_{lead}s_scorable"]=row["scorable"]
            event_results.append(result)
        control_results=[]
        for control in controls:
            candidates=[r for r in per_source[control["source_recording"]] if r["end_seconds"]==float(control["end_seconds_exclusive"])]
            if candidates:control_results.append(dict(**candidates[0],sample_file=control["sample_file"]))
        for name,rows in [("stream.csv",stream),("exact_probes.csv",probes_out),("events.csv",event_results),("controls.csv",control_results)]:
            write_csv(output/name,list(rows[0]),rows)
        np.savez_compressed(output/"features.npz",X=X,feature_names=np.array(bundle["feature_names"]))
        report["exact_probe_results"]={}
        for lead in [10,5]:
            selected=[r for r in probes_out if r["lead_seconds"]==lead]
            valid=[r for r in selected if r["scorable"]]
            report["exact_probe_results"][str(lead)]=dict(total=len(selected),scorable=len(valid),
                flagged=sum(r["flagged"] for r in valid),flag_fraction_all=sum(r["flagged"] for r in valid)/len(selected))
        report["last30s_events_with_any_flag"]=sum(r["any_flag_last30"] for r in event_results)
        report["last30s_events_with_three_consecutive_flags"]=sum(r["persistent_flag_last30"] for r in event_results)
        report["matched_class0_controls"]=dict(total=len(control_results),scorable=sum(r["scorable"] for r in control_results),flagged=sum(r["flagged"] for r in control_results))
        report["checks"]=len(stream)
        report["unscorable_checks"]=sum(not r["scorable"] for r in stream)
        assert hashlib.sha256(model_file.read_bytes()).hexdigest()==fingerprint
        report["complete"]=True
    finally:
        (output/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
