"""Fixed normal-only V4 candidates, HR-positive development selection and V3 comparison."""

from collections import defaultdict,Counter
import hashlib
import json

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from create_ppg_samples import ROOT,write_csv
from prepare_personalized import read_csv
from personal_features_v4 import NAMES,CONFIG,history_features,arrays_from_rows,current_window
from prepare_personal_v4 import OUT,V3,prepare
from experiment_iforest_v2 import balanced_weights,score_rows,tilt_features

TILT=ROOT/"data/processed/iforest_v2_experiment"


def load_split(split):
    with np.load(OUT/"splits"/split/"features.npz") as d:data={k:d[k] for k in d.files}
    rows=read_csv(OUT/"splits"/split/"metadata.csv")
    for r in rows:
        r["scorable"]=r["scorable"]=="True";r["history_ready"]=r["history_ready"]=="True"
        r["vector_index"]=int(r["vector_index"]);r["advanced_index"]=int(r["advanced_index"])
    return data,rows


def fit(name,max_samples,protocol):
    train,tm=load_split("train");val,vm=load_split("val")
    eligible=[r for r in tm if r["history_ready"]]
    calibration=[r for r in vm if r["history_ready"]]
    models={};thresholds={};support={}
    for context in sorted({r["context"] for r in eligible}):
        meta=[r for r in eligible if r["context"]==context]
        cv=[r for r in calibration if r["context"]==context]
        support[context]=dict(train=len(meta),validation=len(cv))
        if len(meta)<protocol["minimum_context_train"] or len(cv)<protocol["minimum_context_validation"]:continue
        X=train[name][[r["advanced_index"] for r in meta]]
        validation=val[name][[r["advanced_index"] for r in cv]]
        forest=IsolationForest(n_estimators=protocol["n_estimators"],max_samples=min(max_samples,len(X)),
                               random_state=protocol["random_state"],n_jobs=-1)
        forest.fit(X,sample_weight=balanced_weights(meta))
        models[context]=forest
        thresholds[context]=float(np.quantile(-forest.score_samples(validation),.99,method="higher"))
    if not models:raise ValueError("No context has sufficient advanced training/calibration data")
    bundle=dict(schema_version=4,family=name,features=list(NAMES[name]),models=models,thresholds=thresholds,
        fallback=joblib.load(V3/"models/ppg_cleaned.joblib"),history_config=CONFIG,
        max_samples=max_samples,window_seconds=30,stride_seconds=5,support=support,
        status="experimental_retrospective_HR_related_screening",protocol=protocol,
        protocol_sha256=hashlib.sha256((OUT/"protocol.json").read_bytes()).hexdigest(),
        baseline_model_sha256=protocol["baseline_model_sha256"],
        data_fingerprints={f"{split}/{file}":hashlib.sha256((OUT/"splits"/split/file).read_bytes()).hexdigest()
                           for split in ["train","val","test"] for file in ["features.npz","metadata.csv"]})
    folder=OUT/"models";folder.mkdir(exist_ok=True)
    joblib.dump(bundle,folder/f"{name}_{max_samples}.joblib")
    return bundle


def route_score(bundle,base,advanced,rows):
    scores=np.full(len(rows),np.nan);thresholds=np.full(len(rows),np.nan)
    flags=np.zeros(len(rows),dtype=bool);routes=np.full(len(rows),"unknown",dtype=object)
    for context in sorted({r["context"] for r in rows if r["scorable"]}):
        ids=[i for i,r in enumerate(rows) if r["scorable"] and r["context"]==context and r["history_ready"] and context in bundle["models"]]
        if ids:
            X=advanced[[rows[i]["advanced_index"] for i in ids]]
            scores[ids]=-bundle["models"][context].score_samples(X)
            thresholds[ids]=bundle["thresholds"][context]
            flags[ids]=scores[ids]>thresholds[ids];routes[ids]="personal_history"
        fallback=[i for i,r in enumerate(rows) if r["scorable"] and r["context"]==context and routes[i]=="unknown"]
        if fallback:
            X=base[[rows[i]["vector_index"] for i in fallback]]
            scores[fallback],flags[fallback]=score_rows(bundle["fallback"],X,[context]*len(fallback))
            thresholds[fallback]=bundle["fallback"]["thresholds"].get(context,bundle["fallback"]["thresholds"]["pooled"])
            routes[fallback]="v3_fallback"
    return scores,flags,routes,thresholds


def normal_metrics(bundle,split):
    data,rows=load_split(split)
    scores,flags,routes,_=route_score(bundle,data["base"],data[bundle["family"]],rows)
    usable=np.isfinite(scores)
    result=dict(attempted=len(rows),scorable=int(sum(usable)),coverage=float(np.mean(usable)),flagged=int(sum(flags)),
        flag_fraction_scorable=float(sum(flags)/sum(usable)),personal_history=int(sum(routes=="personal_history")),
        v3_fallback=int(sum(routes=="v3_fallback")),by_context={})
    for context in sorted({r["context"] for r in rows}):
        ids=np.array([r["context"]==context for r in rows])
        result["by_context"][context]=dict(attempted=int(sum(ids)),scorable=int(sum(usable&ids)),
            flagged=int(sum(flags[ids])),personal_history=int(sum((routes=="personal_history")&ids)))
    previous=None;streak=0;episodes=0
    for i,r in enumerate(rows):
        key=(r["source_file"],float(r["end_seconds"]))
        if previous is None or key[0]!=previous[0] or abs(key[1]-previous[1]-5)>1e-5:streak=0
        streak=streak+1 if flags[i] else 0
        episodes+=int(streak==3);previous=key
    result.update(three_consecutive_flag_episodes=episodes,attempted_hours=len(rows)*5/3600,
                  scorable_hours=int(sum(usable))*5/3600)
    return result


def tilt_data(priors):
    base_stream,base_exact=tilt_features(30,priors)
    base_exact=[r for r in base_exact if "heart rate" in r["candidate_signals"]]
    bins=defaultdict(list)
    for r in read_csv(TILT/"tilt_bins.csv"):bins[r["source_file"]].append(r)
    histories={source:arrays_from_rows(rows) for source,rows in bins.items()}
    probes={(r["source_file"],float(r["end_seconds"])):r for r in read_csv(TILT/"tilt_probes.csv")}
    result=[]
    for exact,rows in [(False,base_stream),(True,base_exact)]:
        metadata=[];base=[];advanced={name:[] for name in NAMES}
        for original in rows:
            r={k:v for k,v in original.items() if k!="vector"}
            r.update(vector_index=-1,advanced_index=-1,history_ready=False,history_bins=0,
                     history_reason="current_signal_unknown",recent_anchor_bpm=np.nan,recent_scale_bpm=np.nan)
            if r["scorable"]:
                r["vector_index"]=len(base);base.append(original["vector"])
                end=float(r["end_seconds"]);arrays=histories[r["source_file"]]
                rates=np.array(json.loads(probes[r["source_file"],end]["rates"]))[-6:] if exact else current_window(arrays,end)
                if rates is None:raise ValueError("Tilt current-window mismatch")
                vectors,reference=history_features(*arrays,end,rates,"low")
                r.update(history_bins=reference["history_bins"],history_reason=reference["reason"],
                         recent_anchor_bpm=reference["anchor_bpm"],recent_scale_bpm=reference["scale_bpm"])
                if vectors is not None:
                    r.update(history_ready=True,advanced_index=len(advanced["personal_full"]))
                    for name,x in vectors.items():advanced[name].append(x)
            metadata.append(r)
        result.append(dict(rows=metadata,base=np.array(base).reshape(-1,11),
                           advanced={name:np.array(x).reshape(-1,len(NAMES[name])) for name,x in advanced.items()}))
    return result


def tilt_metrics(bundle,cached,sources):
    scored=[]
    for data in cached:
        ids=[i for i,r in enumerate(data["rows"]) if r["source_file"] in sources]
        rows=[dict(data["rows"][i]) for i in ids]
        scores,flags,routes,thresholds=route_score(bundle,data["base"],data["advanced"][bundle["family"]],rows)
        for i,r in enumerate(rows):r.update(score=float(scores[i]),flagged=bool(flags[i]),route=routes[i],threshold=float(thresholds[i]))
        scored.append(rows)
    stream,exact=scored
    lookup={(r["source_file"],r["end_seconds"]):r for r in stream}
    negative=[]
    for row in read_csv(ROOT.parent/"faint_alert/data/tilt_data_classes/manifest.csv"):
        if row["class"]!="0" or row["source_recording"] not in sources:continue
        point=lookup.get((row["source_recording"],float(row["end_seconds_exclusive"])))
        if point:negative.append(dict(point,sample_file=row["sample_file"]))
    result=dict(exact={},class0=dict(total=len(negative),scorable=sum(r["scorable"] for r in negative),
        flagged=sum(r["flagged"] for r in negative),personal_history=sum(r["route"]=="personal_history" for r in negative)),
        positive_scope="Class1 candidate_signals includes heart rate; pressure-only positives excluded")
    for lead in [10,5]:
        selected=[r for r in exact if r["lead_seconds"]==lead]
        result["exact"][str(lead)]=dict(total=len(selected),scorable=sum(r["scorable"] for r in selected),
            flagged=sum(r["flagged"] for r in selected),personal_history=sum(r["route"]=="personal_history" for r in selected))
    by_source=defaultdict(list)
    for r in stream:by_source[r["source_file"]].append(r)
    for rows in by_source.values():
        streak=0
        for r in rows:
            streak=streak+1 if r["flagged"] else 0
            r["persistent_flag"]=streak>=3
    result["events_with_any_flag_last30"]=0;result["events_with_3flags_last30"]=0
    for r in exact:
        if r["lead_seconds"]!=5:continue
        recent=[p for p in by_source[r["source_file"]] if r["candidate_seconds"]-30<=p["end_seconds"]<r["candidate_seconds"]]
        result["events_with_any_flag_last30"]+=int(any(p["flagged"] for p in recent))
        result["events_with_3flags_last30"]+=int(any(p["persistent_flag"] for p in recent))
    return result,(stream,exact,negative)


def baseline_tilt(sources):
    exact=[r for r in read_csv(V3/"tilt_exact.csv") if r["source_file"] in sources and "heart rate" in r["candidate_signals"]]
    stream={(r["source_file"],float(r["end_seconds"])):r for r in read_csv(V3/"tilt_stream.csv") if r["source_file"] in sources}
    negative=[]
    for r in read_csv(ROOT.parent/"faint_alert/data/tilt_data_classes/manifest.csv"):
        key=(r["source_recording"],float(r["end_seconds_exclusive"]))
        if r["class"]=="0" and key in stream:negative.append(stream[key])
    return dict(exact={str(lead):dict(total=sum(int(r["lead_seconds"])==lead for r in exact),
        scorable=sum(int(r["lead_seconds"])==lead and r["scorable"]=="True" for r in exact),
        flagged=sum(int(r["lead_seconds"])==lead and r["flagged"]=="True" for r in exact)) for lead in [10,5]},
        class0=dict(total=len(negative),scorable=sum(r["scorable"]=="True" for r in negative),flagged=sum(r["flagged"]=="True" for r in negative)))


def experiment():
    if (OUT/"report.json").exists():raise FileExistsError("V4 experiment exists")
    preparation=prepare();protocol=json.loads((OUT/"protocol.json").read_text())
    baseline=joblib.load(V3/"models/ppg_cleaned.joblib")
    cached=tilt_data(baseline["population_priors"])
    dev=set(protocol["development_sources"]);reserved=set(protocol["final_sources"])
    olddev=baseline_tilt(dev)
    max_controls=olddev["class0"]["flagged"]/olddev["class0"]["total"]
    candidates=[]
    for name in NAMES:
        for samples in protocol["max_samples"]:
            bundle=fit(name,samples,protocol)
            normal=normal_metrics(bundle,"val")
            metrics,_=tilt_metrics(bundle,cached,dev)
            sensitivity=np.mean([v["flagged"]/v["total"] for v in metrics["exact"].values()])
            controls=metrics["class0"]["flagged"]/metrics["class0"]["total"]
            item=dict(family=name,max_samples=samples,normal_validation=normal,development=metrics,
                eligible=normal["flag_fraction_scorable"]<=.01+1e-12 and controls<=max_controls+1e-12,
                utility=float(sensitivity-2*controls),dimensions=len(NAMES[name]))
            candidates.append(item);print(json.dumps(item),flush=True)
    eligible=[c for c in candidates if c["eligible"]]
    selected=max(eligible or candidates,key=lambda c:(c["utility"],-c["development"]["class0"]["flagged"],-c["dimensions"],-c["max_samples"]))
    (OUT/"selection.json").write_text(json.dumps(dict(candidates=candidates,selected=selected,constraints_met=bool(eligible)),indent=2))
    bundle=joblib.load(OUT/"models"/f"{selected['family']}_{selected['max_samples']}.joblib")
    joblib.dump(bundle,OUT/"models/isolation_forest.joblib")
    dest=ROOT/"model/artifacts/v4";dest.mkdir(parents=True,exist_ok=True)
    joblib.dump(bundle,dest/"isolation_forest.joblib")
    result=test_selected(bundle,cached)
    print(json.dumps(dict(selected=selected["family"],max_samples=selected["max_samples"],
                         final=result["reserved"],normal_test=result["normal_test"]),indent=2))


def train_selected():
    """Refit the locked configuration on normal train participants only."""
    protocol=json.loads((OUT/"protocol.json").read_text())
    selected=json.loads((OUT/"selection.json").read_text())["selected"]
    bundle=fit(selected["family"],selected["max_samples"],protocol)
    joblib.dump(bundle,OUT/"models/isolation_forest.joblib")
    dest=ROOT/"model/artifacts/v4";dest.mkdir(parents=True,exist_ok=True)
    joblib.dump(bundle,dest/"isolation_forest.joblib")
    return bundle


def test_selected(bundle=None,cached=None):
    bundle=bundle or joblib.load(OUT/"models/isolation_forest.joblib")
    protocol=json.loads((OUT/"protocol.json").read_text())
    assert hashlib.sha256((V3/"models/ppg_cleaned.joblib").read_bytes()).hexdigest()==protocol["baseline_model_sha256"]
    cached=cached or tilt_data(bundle["fallback"]["population_priors"])
    dev=set(protocol["development_sources"]);reserved=set(protocol["final_sources"])
    report=dict(complete=True,protocol=protocol,preparation=json.loads((OUT/"preparation.json").read_text()),
        selection=json.loads((OUT/"selection.json").read_text()),normal_validation=normal_metrics(bundle,"val"),
        normal_test=normal_metrics(bundle,"test"),baseline_reserved=baseline_tilt(reserved),baseline_development=baseline_tilt(dev))
    for name,sources in [("development",dev),("reserved",reserved),("all_retrospective",dev|reserved)]:
        result,rows=tilt_metrics(bundle,cached,sources);report[name]=result
        if name=="all_retrospective":
            for filename,values in zip(["tilt_stream.csv","tilt_hr_exact.csv","tilt_class0.csv"],rows):
                write_csv(OUT/filename,list(values[0]),values)
    old=json.loads((V3/"report.json").read_text())
    report["baseline_normal_test"]=old["normal_test"]
    report["model_sha256"]=hashlib.sha256((OUT/"models/isolation_forest.joblib").read_bytes()).hexdigest()
    report["limitations"]=["Retrospective previously inspected tilt recordings; no fresh external clinical validation",
        "HR-related candidate labels are waveform rules, not verified syncope onset",
        "Advanced history support remains limited in wrist PPG; V3 fallback preserves current coverage",
        "PPG-trained model is tested on ECG with low motion assumed; no production promotion",
        "Recent reference is a rolling quality-gated median, not a confirmed-healthy baseline; long changes can enter it after 30 seconds"]
    (OUT/"report.json").write_text(json.dumps(report,indent=2))
    return report


if __name__=="__main__":experiment()
