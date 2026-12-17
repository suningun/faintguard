"""Causal recent-personal references and 60/120-second changes for normal-only IF."""

import numpy as np

from iforest_v2_core import FEATURES as V3_FEATURES, compact_features

CONFIG=dict(history_seconds=300,exclude_current_seconds=30,minimum_history_bins=12,
            scale_floor_bpm=2.,lag_reference_seconds=10,lag_minimum_bins=2,lags=[60,120],
            confidence_is_metadata_only=True,
            missing_history="Use frozen V3 forest; never invent a normal pulse rate")

EXTRA=("change_60s_personal_z","change_120s_personal_z","relative_drop_60s","relative_drop_120s")
NAMES={
    "personal_full":tuple("recent_"+name for name in V3_FEATURES)+EXTRA,
    "personal_dynamics":("recent_current_level_z",)+tuple("recent_"+name for name in V3_FEATURES[3:])+EXTRA,
    "personal_compact":("recent_current_level_z","recent_net_change_z","recent_sustained_drop_z",
                        "recent_relative_drop_30s")+EXTRA,
}


def history_features(times,values,valid,contexts,end,current_rates,current_context):
    """History is grid-aligned; exact event probes can have <5s lag phase offset."""
    times=np.asarray(times,dtype=float);values=np.asarray(values,dtype=float)
    valid=np.asarray(valid,dtype=bool);contexts=np.asarray(contexts)
    current_rates=np.asarray(current_rates,dtype=float)
    if current_rates.shape!=(6,) or not np.isfinite(current_rates).all():
        raise ValueError("A complete, finite six-bin current window is required")
    same=valid & (contexts==current_context)
    mask=(times>=end-CONFIG["history_seconds"]) & (times<=end-CONFIG["exclude_current_seconds"]) & same
    past=values[mask]
    reference=dict(history_bins=int(len(past)),history_confidence=min(1.,len(past)/54.),
                   anchor_bpm=np.nan,scale_bpm=np.nan,lag60_bins=0,lag120_bins=0,
                   lag60_bpm=np.nan,lag120_bpm=np.nan,reason="insufficient_personal_history")
    if len(past)<CONFIG["minimum_history_bins"]:return None,reference
    anchor=float(np.median(past))
    scale=max(CONFIG["scale_floor_bpm"],float(1.4826*np.median(abs(past-anchor))))
    reference.update(anchor_bpm=anchor,scale_bpm=scale)
    lag_values=[]
    for lag in CONFIG["lags"]:
        # A past ten-second interval ending lag seconds before the current cutoff.
        lag_mask=(times>end-lag-CONFIG["lag_reference_seconds"]) & (times<=end-lag) & same
        found=values[lag_mask]
        reference[f"lag{lag}_bins"]=int(len(found))
        if len(found)<CONFIG["lag_minimum_bins"]:
            reference["reason"]=f"insufficient_{lag}s_context"
            return None,reference
        previous=float(np.median(found))
        reference[f"lag{lag}_bpm"]=previous
        lag_values.append(previous)
    last=float(np.median(current_rates[-2:]))
    personal=compact_features(current_rates,anchor,scale)
    extra=np.array([(last-lag_values[0])/scale,(last-lag_values[1])/scale,
                    max(0.,(lag_values[0]-last)/max(lag_values[0],1.)),
                    max(0.,(lag_values[1]-last)/max(lag_values[1],1.))])
    vectors=dict(personal_full=np.r_[personal,extra],
                 personal_dynamics=np.r_[personal[0],personal[3:],extra],
                 personal_compact=np.r_[personal[[0,3,6,5]],extra])
    assert all(len(vector)==len(NAMES[name]) and np.isfinite(vector).all() for name,vector in vectors.items())
    reference["reason"]=""
    return vectors,reference


def arrays_from_rows(rows):
    return (np.array([float(r["end_seconds"]) for r in rows]),
            np.array([float(r["rate_bpm"]) for r in rows]),
            np.array([r["valid"] is True or r["valid"]=="True" for r in rows]),
            np.array([r["context"] for r in rows]))


def current_window(arrays,end):
    times,values,valid,contexts=arrays
    mask=(times>end-30) & (times<=end)
    if sum(mask)!=6 or not valid[mask].all():return None
    return values[mask]
