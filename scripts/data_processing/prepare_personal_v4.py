"""Enrich frozen V3 normal features without changing PPG quality or participant splits."""

from collections import defaultdict,Counter
import json

import numpy as np

from create_ppg_samples import ROOT,write_csv
from prepare_personalized import read_csv
from personal_features_v4 import CONFIG,NAMES,arrays_from_rows,current_window,history_features

OUT=ROOT/"data/processed/personal_iforest_v4"
V3=ROOT/"data/processed/pulse_extraction_v3"


def prepare():
    if (OUT/"preparation.json").exists():return json.loads((OUT/"preparation.json").read_text())
    report=dict(complete=False,history_config=CONFIG,splits={})
    for split in ["train","val","test"]:
        original=V3/"splits/ppg_cleaned"/split
        with np.load(original/"features.npz") as d:base=d["X"]
        metadata=read_csv(original/"metadata.csv")
        groups=defaultdict(list)
        for row in metadata:groups[row["source_file"]].append(row)
        enhanced={name:[] for name in NAMES};new_meta=[]
        for source,rows in groups.items():
            path=V3/"recordings_clean"/source.split("/")[-2]/source.split("/")[-1].replace(".npz",".csv")
            bins=read_csv(path);arrays=arrays_from_rows(bins)
            times,_,_,contexts=arrays
            for row in rows:
                result=dict(row,history_ready=False,advanced_index=-1,history_bins=0,history_confidence=0.,
                    anchor_bpm=np.nan,recent_scale_bpm=np.nan,lag60_bpm=np.nan,lag120_bpm=np.nan,
                    history_reason="current_signal_unknown")
                if row["scorable"]=="True":
                    end=float(row["end_seconds"])
                    rates=current_window(arrays,end)
                    if rates is None:raise ValueError(f"V3 current-window disagreement: {source} {end}")
                    actual_context=contexts[np.flatnonzero(times<=end)[-1]]
                    vectors,reference=history_features(*arrays,end,rates,actual_context)
                    result.update(history_bins=reference["history_bins"],history_confidence=reference["history_confidence"],
                        anchor_bpm=reference["anchor_bpm"],recent_scale_bpm=reference["scale_bpm"],
                        lag60_bpm=reference["lag60_bpm"],lag120_bpm=reference["lag120_bpm"],history_reason=reference["reason"])
                    if vectors is not None:
                        result.update(history_ready=True,advanced_index=len(enhanced["personal_full"]))
                        for name,x in vectors.items():enhanced[name].append(x)
                new_meta.append(result)
        folder=OUT/"splits"/split;folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/"features.npz",base=base,
                            **{name:np.array(values).reshape(-1,len(NAMES[name])) for name,values in enhanced.items()})
        write_csv(folder/"metadata.csv",list(new_meta[0]),new_meta)
        report["splits"][split]=dict(attempted=len(new_meta),scorable=len(base),
            advanced_ready=len(enhanced["personal_full"]),
            ready_contexts=dict(Counter(r["context"] for r in new_meta if r["history_ready"])),
            fallback_reasons=dict(Counter(r["history_reason"] for r in new_meta if r["scorable"]=="True" and not r["history_ready"])))
        print("Prepared V4",split,report["splits"][split],flush=True)
    report["complete"]=True
    (OUT/"preparation.json").write_text(json.dumps(report,indent=2))
    return report


if __name__=="__main__":prepare()
