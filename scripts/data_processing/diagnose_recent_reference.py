"""Fixed causal recent-reference score, calibrated only on normal PPG validation."""

from collections import defaultdict
import json

import numpy as np

from create_ppg_samples import write_csv
from prepare_personalized import read_csv
from diagnose_missed_v3 import OUT, V3
from diagnose_missed_v3 import TILT

CONFIG=dict(history_seconds=300,exclude_recent_seconds=30,minimum_valid_bins=12,
            scale_floor_bpm=2.,normal_validation_quantile=.99,
            scope="Low-context falling-rate diagnostic only, not all anomalies or a deployed warning policy")


def reference_score(times,rates,valid,contexts,end,last10,context="low"):
    mask=(times>=end-CONFIG["history_seconds"]) & (times<=end-CONFIG["exclude_recent_seconds"]) & valid & (contexts==context)
    past=rates[mask]
    if len(past)<CONFIG["minimum_valid_bins"]:return None
    center=float(np.median(past))
    scale=max(CONFIG["scale_floor_bpm"],float(1.4826*np.median(abs(past-center))))
    return (center-last10)/scale,center,scale,len(past)


def run():
    if (OUT/"recent_reference.json").exists():raise FileExistsError("Recent-reference diagnostic exists")
    normal={}; details=[]
    for split in ["val","test"]:
        rows=[r for r in read_csv(V3/"splits/ppg_cleaned"/split/"metadata.csv") if r["context"]=="low" and r["scorable"]=="True"]
        grouped=defaultdict(list)
        for r in rows:grouped[r["source_file"]].append(r)
        scores=[]
        for source,meta in grouped.items():
            raw=read_csv(V3/"recordings_clean"/source.split("/")[-2]/(source.split("/")[-1].replace(".npz",".csv")))
            times=np.array([float(r["end_seconds"]) for r in raw])
            rates=np.array([float(r["rate_bpm"]) for r in raw])
            valid=np.array([r["valid"]=="True" for r in raw]);contexts=np.array([r["context"] for r in raw])
            for row in meta:
                end=float(row["end_seconds"])
                current=(times>end-10) & (times<=end)
                assert valid[current].all() and sum(current)==2
                score=reference_score(times,rates,valid,contexts,end,float(np.median(rates[current])))
                if score is not None:
                    scores.append(score[0])
                    details.append(dict(split=split,source_file=source,end_seconds=end,score=score[0],anchor_bpm=score[1],scale_bpm=score[2],history_bins=score[3]))
        normal[split]=dict(attempted_low_scorable=len(rows),sufficient_history=len(scores),scores=scores)
    threshold=float(np.quantile(normal["val"]["scores"],CONFIG["normal_validation_quantile"],method="higher"))
    for v in normal.values():
        v["flagged"]=int(sum(np.array(v.pop("scores"))>threshold))
    rows=read_csv(OUT/"windows.csv")
    histories=defaultdict(list)
    for row in read_csv(TILT/"tilt_bins.csv"): histories[row["source_file"]].append(row)
    history_arrays={source:(np.array([float(r["end_seconds"]) for r in values]),
        np.array([float(r["rate_bpm"]) for r in values]),np.array([r["valid"]=="True" for r in values]),
        np.array([r["context"] for r in values])) for source,values in histories.items()}
    for row in rows:
        if row["scorable"]!="True":continue
        score=reference_score(*history_arrays[row["source_file"]],float(row["end_seconds"]),float(row["last10_bpm"]))
        assert score is not None
        np.testing.assert_allclose(score[0],-float(row["recent_person_deviation"]),atol=1e-10)
    result=dict(complete=True,config=CONFIG,threshold=threshold,normal=normal,partitions={})
    for part in ["development","reserved"]:
        result["partitions"][part]={}
        for label in [0,1]:
            selected=[r for r in rows if r["partition"]==part and r["class"]==str(label) and r["scorable"]=="True"]
            scores=-np.array([float(r["recent_person_deviation"]) for r in selected])
            predicted=scores>threshold
            result["partitions"][part][str(label)]=dict(scorable=len(scores),flagged=int(sum(predicted)),
                flagged_files=[r["sample_file"] for r,p in zip(selected,predicted) if p])
    write_csv(OUT/"recent_reference_normal.csv",list(details[0]),details)
    (OUT/"recent_reference.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=="__main__":run()
