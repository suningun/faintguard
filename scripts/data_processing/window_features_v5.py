"""Observed-only 30s summaries; one missing earlier bin, latest 10s required."""

from collections import deque
import numpy as np

from iforest_v2_core import DelayedProfile
from personal_features_v4 import CONFIG

POLICY=dict(minimum_valid_bins=5,required_recent_bins=2,window_seconds=30,stride_seconds=5,
            interpolation=False,features_include_missingness=False)


def acceptable(rates, valid):
    return bool(len(rates)==6 and sum(valid)>=POLICY['minimum_valid_bins'] and all(valid[-2:]) and np.isfinite(np.asarray(rates)[valid]).all())


def compact_observed(rates, valid, baseline, scale):
    rates=np.asarray(rates,float);valid=np.asarray(valid,bool)
    if not acceptable(rates,valid):raise ValueError('Insufficient observed current pulse evidence')
    x=rates[valid];positions=np.flatnonzero(valid)
    first=float(np.median(rates[:2][valid[:2]]));last=float(np.median(rates[-2:]))
    changes=np.diff(x)
    downward=np.maximum(-changes,0).sum()/(abs(changes).sum()+1e-9)
    slope=np.polyfit(positions/5.,x,1)[0]
    # Standardize jumps spanning a missing bin to a five-second interval.
    per_bin_changes=changes/np.diff(positions)
    return np.array([(last-baseline)/scale,(x.min()-baseline)/scale,(x.max()-baseline)/scale,
        (last-first)/scale,slope/scale,max(0,first-last)/max(first,1),
        max(0,first-last)/scale*downward,np.std(per_bin_changes)/scale,np.ptp(x)/scale,
        (x.max()-last)/scale,changes[-1]/scale])


def personal_observed(arrays,end,rates,valid,context):
    times,values,quality,contexts=arrays
    same=quality & (contexts==context)
    mask=(times>=end-CONFIG['history_seconds']) & (times<=end-CONFIG['exclude_current_seconds']) & same
    past=values[mask]
    ref=dict(history_bins=len(past),anchor_bpm=np.nan,scale_bpm=np.nan,reason='insufficient_personal_history')
    if len(past)<CONFIG['minimum_history_bins']:return None,ref
    center=float(np.median(past));scale=max(CONFIG['scale_floor_bpm'],float(1.4826*np.median(abs(past-center))))
    ref.update(anchor_bpm=center,scale_bpm=scale)
    previous=[]
    for lag in CONFIG['lags']:
        m=(times>end-lag-CONFIG['lag_reference_seconds']) & (times<=end-lag) & same
        if sum(m)<CONFIG['lag_minimum_bins']:
            ref['reason']=f'insufficient_{lag}s_context';return None,ref
        previous.append(float(np.median(values[m])))
    vector=compact_observed(rates,valid,center,scale)
    last=float(np.median(rates[-2:]))
    extra=[(last-previous[0])/scale,(last-previous[1])/scale,
           max(0,(previous[0]-last)/max(previous[0],1)),max(0,(previous[1]-last)/max(previous[1],1))]
    ref['reason']=''
    return np.r_[vector[[0,3,6,5]],extra],ref


def stream_observed(rows,priors):
    profile=DelayedProfile(priors);history=deque(maxlen=6);previous=None
    for row in rows:
        end=float(row['end_seconds'])
        if previous is not None and abs(end-previous-5)>1e-5:history.clear()
        previous=end;history.append(row)
        reference=profile.reference(row['context'],end)
        context=row['context'];vector=None;rates=None;valid=None
        if len(history)==6:
            context=context if len({r['context'] for r in history})==1 else 'transition'
            rates=np.array([r['rate_bpm'] for r in history],float);valid=np.array([r['valid'] for r in history],bool)
            if acceptable(rates,valid):vector=compact_observed(rates,valid,reference[0],reference[1])
        yield row,vector,context,reference,rates,valid
        if row['valid']:profile.observe(row['context'],float(row['rate_bpm']),end)
