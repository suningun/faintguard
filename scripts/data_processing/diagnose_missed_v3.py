"""Frozen-model error analysis: all missed class1s, controls, history and ablations."""

from collections import Counter, defaultdict, deque
import hashlib
import json

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from create_ppg_samples import ROOT, write_csv
from prepare_personalized import read_csv
from iforest_v2_core import FEATURES, compact_features
from experiment_iforest_v2 import balanced_weights

OUT = ROOT/"data/processed/missed_class1_v3"
V3 = ROOT/"data/processed/pulse_extraction_v3"
TILT = ROOT/"data/processed/iforest_v2_experiment"


def quantiles(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return dict(n=len(values), **dict(zip(["p10", "median", "p90"], np.quantile(values, [.1,.5,.9]).tolist()))) if len(values) else dict(n=0)


def window_summary(rates, baseline, scale):
    x = compact_features(rates, baseline, scale)
    first, last = np.median(rates[:2]), np.median(rates[-2:])
    return dict(**dict(zip(FEATURES, x)), first10_bpm=float(first), last10_bpm=float(last),
        net_change_bpm=float(last-first), largest_adjacent_change_bpm=float(max(abs(np.diff(rates)))),
        bin_range_bpm=float(np.ptp(rates)), downward_steps=int(sum(np.diff(rates)<0)),
        rebound_bpm=float(rates[-1]-min(rates)), median_bpm=float(np.median(rates)))


def load_normal(split):
    folder = V3/"splits/ppg_cleaned"/split
    with np.load(folder/"features.npz") as d: X=d["X"]
    meta = [r for r in read_csv(folder/"metadata.csv") if r["scorable"] == "True"]
    return X, meta


def train_ablation(indices):
    X, meta = load_normal("train")
    val, vm = load_normal("val")
    train_mask = np.array([r["context"] == "low" for r in meta])
    val_mask = np.array([r["context"] == "low" for r in vm])
    model = IsolationForest(n_estimators=128, max_samples=128, random_state=42, n_jobs=-1)
    model.fit(X[train_mask][:,indices], sample_weight=balanced_weights([r for r, yes in zip(meta,train_mask) if yes]))
    threshold = float(np.quantile(-model.score_samples(val[val_mask][:,indices]), .99, method="higher"))
    return model, threshold


def summarize(rows):
    result = {}
    for split in ["development", "reserved"]:
        result[split] = {}
        for group in ["class1_missed", "class1_flagged", "class0_flagged", "class0_unflagged"]:
            selected = [r for r in rows if r["partition"] == split and r["group"] == group and r["scorable"]]
            result[split][group] = dict(windows=len(selected), recordings=len({r["source_file"] for r in selected}),
                signals=dict(Counter(r["candidate_signals"] for r in selected if r["class"]==1)),
                **{k: quantiles([r[k] for r in selected]) for k in list(FEATURES)+[
                    "score", "first10_bpm", "last10_bpm", "net_change_bpm", "largest_adjacent_change_bpm",
                    "baseline_bpm", "scale_bpm", "recent_anchor_bpm", "recent_person_deviation"]})
    return result


def run():
    OUT.mkdir(parents=True, exist_ok=False)
    model_path = V3/"models/ppg_cleaned.joblib"
    fingerprint = hashlib.sha256(model_path.read_bytes()).hexdigest()
    bundle=joblib.load(model_path)
    protocol=json.loads((TILT/"protocol.json").read_text())
    sources=set(protocol["final_sources"])
    (OUT/"protocol.json").write_text(json.dumps(dict(model_sha256=fingerprint,
        target="The 31 reserved class1 probes ending 5s before markers; 27 misses, 4 flagged",
        comparison="All class0 cutoffs covered by prior replay; include flagged and unflagged controls",
        ablations="Fixed normal-only low-context forests on all 11, trend-only 8, level-only 3; same 99% normal-validation rule",
        caveat="Retrospective diagnostic; reserved errors are now being inspected, not an untouched validation set",
        no_promotion=True),indent=2))
    bins=defaultdict(list)
    for r in read_csv(TILT/"tilt_bins.csv"):
        r.update(end_seconds=float(r["end_seconds"]), rate_bpm=float(r["rate_bpm"]), valid=r["valid"]=="True")
        bins[r["source_file"]].append(r)
    raw={}
    for source, values in bins.items():
        history=deque(maxlen=6)
        for row in values:
            history.append(row)
            if len(history)==6 and all(r["valid"] for r in history): raw[source,row["end_seconds"]]=np.array([r["rate_bpm"] for r in history])
    probes={(r["source_file"],float(r["end_seconds"])):r for r in read_csv(TILT/"tilt_probes.csv") if r["lead_seconds"]=="5"}
    manifest=read_csv(ROOT.parent/"faint_alert/data/tilt_data_classes/manifest.csv")
    controls={(r["source_recording"],float(r["end_seconds_exclusive"])):r["sample_file"] for r in manifest if r["class"]=="0"}
    rows=[];vectors=[];rate_vectors=[]
    for label, scored in [(1,read_csv(V3/"tilt_exact.csv")), (0,read_csv(V3/"tilt_stream.csv"))]:
        for r in scored:
            if label==1 and r["lead_seconds"]!="5": continue
            key=(r["source_file"],float(r["end_seconds"]))
            if label==0 and key not in controls: continue
            row=dict(source_file=key[0],end_seconds=key[1],sample_file=r["sample_file"] if label else controls[key],
                **{"class":label}, partition="reserved" if key[0] in sources else "development",
                candidate_seconds=float(r["candidate_seconds"]) if label else "", candidate_signals=r.get("candidate_signals", ""),
                scorable=r["scorable"]=="True",flagged=r["flagged"]=="True",score=float(r["score"]) if r["scorable"]=="True" else np.nan,
                baseline_bpm=float(r["baseline_bpm"]),scale_bpm=float(r["scale_bpm"]),vector_index=-1)
            row["group"]="class1_"+("flagged" if row["flagged"] else "missed") if label else "class0_"+("flagged" if row["flagged"] else "unflagged")
            if row["scorable"]:
                rates=np.array(json.loads(probes[key]["rates"]))[-6:] if label else raw[key]
                row.update(window_summary(rates,row["baseline_bpm"],row["scale_bpm"]))
                row["vector_index"]=len(vectors)
                vectors.append([row[k] for k in FEATURES]);rate_vectors.append(rates)
                past=[v for v in bins[key[0]] if key[1]-300 <= v["end_seconds"] <= key[1]-30 and v["valid"]]
                rates_past=np.array([v["rate_bpm"] for v in past])
                anchor=float(np.median(rates_past)) if len(rates_past) else np.nan
                variability=max(2.,float(1.4826*np.median(abs(rates_past-anchor)))) if len(rates_past) else np.nan
                row.update(recent_anchor_bpm=anchor, recent_scale_bpm=variability,
                           recent_person_deviation=(row["last10_bpm"]-anchor)/variability)
                for seconds in [60,120,300]:
                    earlier=[v["rate_bpm"] for v in bins[key[0]] if key[1]-seconds <= v["end_seconds"] <= key[1]-seconds+10 and v["valid"]]
                    row[f"change_{seconds}s_bpm"]=row["last10_bpm"]-float(np.median(earlier)) if earlier else np.nan
            rows.append(row)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    write_csv(OUT/"windows.csv",fields,rows)
    write_csv(OUT/"missed_27.csv",fields,[r for r in rows if r["partition"]=="reserved" and r["group"]=="class1_missed"])
    X=np.array(vectors);rates=np.array(rate_vectors)
    np.savez_compressed(OUT/"features.npz",X=X,rates=rates,feature_names=np.array(FEATURES))
    valid=[r for r in rows if r["scorable"]]
    scores=-bundle["models"]["low"].score_samples(X)
    np.testing.assert_allclose(scores,[r["score"] for r in valid],atol=1e-12)
    report=dict(complete=True,summary=summarize(rows), threshold=bundle["thresholds"]["low"],
        reserved_control_flag_sources=dict(Counter(r["source_file"] for r in rows if r["partition"]=="reserved" and r["group"]=="class0_flagged")),
        ablations={})
    for name,indices in [("level_only",list(range(3))),("trend_only",list(range(3,11)))]:
        forest,threshold=train_ablation(indices)
        predicted=-forest.score_samples(X[:,indices])>threshold
        report["ablations"][name]=dict(threshold=threshold,features=[FEATURES[i] for i in indices],partitions={})
        for part in ["development","reserved"]:
            counts={}
            for label in [0,1]:
                mask=np.array([r["partition"]==part and r["class"]==label for r in valid])
                counts[str(label)]=dict(scorable=int(sum(mask)),flagged=int(sum(predicted[mask])))
            report["ablations"][name]["partitions"][part]=counts
    # A diagnostic tradeoff curve, never a selected replacement threshold.
    report["threshold_diagnostic"]=[]
    for threshold in [report["threshold"],.65,.60,.55,.50]:
        record=dict(threshold=threshold)
        for label in [0,1]:
            mask=np.array([r["partition"]=="reserved" and r["class"]==label for r in valid])
            record["class"+str(label)]=int(sum(scores[mask]>threshold))
        report["threshold_diagnostic"].append(record)
    assert hashlib.sha256(model_path.read_bytes()).hexdigest()==fingerprint
    (OUT/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(ablations=report["ablations"],threshold_diagnostic=report["threshold_diagnostic"],
                         flag_sources=report["reserved_control_flag_sources"]),indent=2))


if __name__=="__main__":run()
