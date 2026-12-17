"""Independent ECG audit of errors; future outcomes stay separate from predictions."""

from collections import defaultdict
import json
import warnings

import joblib
import neurokit2 as nk
import numpy as np

from create_ppg_samples import ROOT, write_csv
from prepare_personalized import read_csv
from evaluate_tilt import ANALYSIS, choose_ecg_lead
from iforest_v2_core import compact_features
from diagnose_missed_v3 import OUT, V3


def median_rate(beats, start, end):
    inside=(beats[1:] >= start-1e-7) & (beats[1:] < end-1e-7)
    return float(np.median(60/np.diff(beats)[inside])) if inside.any() else np.nan


def inspect_bin(values, start, end):
    a,b=max(0,round((start-5)*200)),round(end*200)
    empty=dict(native_bpm=np.nan,neurokit_bpm=np.nan,pantompkins_bpm=np.nan,
               consensus_bpm=np.nan,independent_agree=False,native_disagrees=False,quality=0.,lead="")
    if b > len(values): return empty
    lead,leads=choose_ecg_lead(values[a:b,2:],200)
    if lead is None: return empty
    time=values[a:b,0]
    raw=values[a:b,2 if lead=="ECG1" else 3]
    native=median_rate(time[leads[lead].peak_samples],start,end)
    estimates=[]
    for method in ["neurokit","pantompkins1985"]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cleaned=nk.ecg_clean(raw,sampling_rate=200,method=method)
                if method=="neurokit" and abs(np.quantile(cleaned,.005))>abs(np.quantile(cleaned,.995)):
                    cleaned=-cleaned
                peaks=nk.ecg_findpeaks(cleaned,sampling_rate=200,method=method)["ECG_R_Peaks"]
            estimates.append(median_rate(time[peaks],start,end))
        except (ValueError,IndexError,ZeroDivisionError): estimates.append(np.nan)
    consensus=float(np.mean(estimates))
    agree=bool(np.isfinite(consensus) and abs(estimates[0]-estimates[1]) <= max(5.,.1*consensus))
    disagrees=bool(agree and np.isfinite(native) and abs(native-consensus)>max(5.,.1*consensus))
    return dict(native_bpm=native,neurokit_bpm=estimates[0],pantompkins_bpm=estimates[1],
        consensus_bpm=consensus if agree else np.nan,independent_agree=agree,
        native_disagrees=disagrees,quality=leads[lead].quality,lead=lead)


def run():
    if (OUT/"ecg_audit.json").exists(): raise FileExistsError("ECG audit exists")
    rows=read_csv(OUT/"windows.csv")
    reserved=[r for r in rows if r["partition"]=="reserved"]
    targets=[r for r in reserved if r["class"]=="1" or r["group"]=="class0_flagged"]
    controls=[r for r in reserved if r["group"]=="class0_unflagged" and r["scorable"]=="True"]
    targets += [controls[i] for i in np.linspace(0,len(controls)-1,34,dtype=int)]
    grouped=defaultdict(list)
    for row in targets:grouped[row["source_file"]].append(row)
    bundle=joblib.load(V3/"models/ppg_cleaned.joblib")
    threshold=bundle["thresholds"]["low"]
    detail=[];windows=[];outcomes=[]
    for number,(source,source_rows) in enumerate(sorted(grouped.items()),1):
        requested=max(max(float(r["end_seconds"]),float(r["candidate_seconds"])+30 if r["candidate_seconds"] else 0) for r in source_rows)
        values=np.loadtxt(ANALYSIS/"data/tilt-data"/source,delimiter=",",max_rows=round(requested*200),ndmin=2)
        for row in source_rows:
            end=float(row["end_seconds"])
            audited=[]
            for i in range(6):
                cutoff=end-25+5*i
                result=inspect_bin(values,cutoff-5,cutoff)
                detail.append(dict(source_file=source,sample_file=row["sample_file"],group=row["group"],
                    prediction_cutoff=end,bin_end_seconds=cutoff,**result))
                audited.append(result)
            agreed=all(r["independent_agree"] for r in audited)
            alternative_score=np.nan
            if agreed:
                rates=[r["consensus_bpm"] for r in audited]
                x=compact_features(rates,float(row["baseline_bpm"]),float(row["scale_bpm"]))
                alternative_score=float(-bundle["models"]["low"].score_samples(x.reshape(1,-1))[0])
            windows.append(dict(source_file=source,sample_file=row["sample_file"],group=row["group"],
                end_seconds=end,original_score=float(row["score"]),original_flag=row["flagged"]=="True",
                independent_all_bins_agree=agreed,disagreeing_bins=sum(r["native_disagrees"] for r in audited),
                diagnostic_current_window_score=alternative_score,
                diagnostic_flag=bool(np.isfinite(alternative_score) and alternative_score>threshold)))
            if row["class"]=="1":
                marker=float(row["candidate_seconds"])
                future=[inspect_bin(values,marker+i*5,marker+(i+1)*5) for i in range(6)]
                rates=[r["consensus_bpm"] if r["independent_agree"] else np.nan for r in future]
                outcomes.append(dict(sample_file=row["sample_file"],source_file=source,group=row["group"],
                    candidate_signals=row["candidate_signals"],candidate_seconds=marker,
                    observed_future_rates_0_30s=json.dumps(rates),
                    last10_before_cutoff_bpm=float(row["last10_bpm"]),
                    minimum_future_bin_bpm=float(np.nanmin(rates)) if np.isfinite(rates).any() else np.nan,
                    future_minus_observed_bpm=float(np.nanmin(rates))-float(row["last10_bpm"]) if np.isfinite(rates).any() else np.nan))
        print(f"[{number}/{len(grouped)}] diagnostic ECG: {source}",flush=True)
    write_csv(OUT/"ecg_bin_audit.csv",list(detail[0]),detail)
    write_csv(OUT/"ecg_window_audit.csv",list(windows[0]),windows)
    write_csv(OUT/"future_outcomes_only.csv",list(outcomes[0]),outcomes)
    summary={}
    for group in sorted({r["group"] for r in windows}):
        selected=[r for r in windows if r["group"]==group]
        summary[group]=dict(windows=len(selected),any_independent_disagreement=sum(r["disagreeing_bins"]>0 for r in selected),
            all_independent_bins_agree=sum(r["independent_all_bins_agree"] for r in selected),
            diagnostic_flags=sum(r["diagnostic_flag"] for r in selected),
            original_flags=sum(r["original_flag"] for r in selected))
    report=dict(complete=True,summary=summary,
        interpretation="Detector disagreement is evidence for review, not manual proof of artifact",
        counterfactual="Only current-window rates replaced. Historical V3 reference stays fixed. This is NOT an end-to-end corrected ECG evaluation or a new model",
        outcomes="Future samples are descriptive outcomes only, never inputs to either original or counterfactual predictions")
    (OUT/"ecg_audit.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":run()
