"""Causal delayed, score-guarded, slew-limited personal reference state."""

from collections import Counter, deque
import math

import numpy as np

from personal_features_v4 import NAMES

FEATURES=NAMES['personal_compact']
CONFIG=dict(delay_seconds=120.,resume_stable_seconds=30.,minimum_initial_bins=12,
    maximum_pending_age_seconds=300.,scale_floor_bpm=2.,time_constant_seconds=1800.,
    maximum_center_step_bpm_per_5s=.05,maximum_scale_step_bpm_per_5s=.02,
    maximum_innovation_sigmas=3.,stride_seconds=5.,
    admission='All real bins in a currently qualified safe 30s window, deduplicated by context and timestamp; quarantine measured from source-bin time',
    freeze_quantile=.95,alert_quantile=.99,
    missing_current='Unknown signal stays unknown; no baseline update',
    missing_reference='Use frozen V4 prediction',
    guardian='Frozen V4 scores under the original V4 feature policy; no circular fit/replay feedback')


class TrustedReference:
    """Call once per regular 5s bin; reference snapshots never observe probes."""
    def __init__(self,config=None):
        self.config=dict(CONFIG if config is None else config)
        self.pending=deque();self.states={};self.initial={};self.stats=Counter()
        self.measurements=deque(maxlen=6);self.last_queued={}
        self.previous=None;self.context=None;self.quiet_since=None

    def reference(self,context):
        state=self.states.get(context)
        if state is None:return dict(ready=False,center_bpm=np.nan,scale_bpm=np.nan,accepted_bins=0)
        return dict(ready=True,center_bpm=state['center_bpm'],scale_bpm=state['scale_bpm'],accepted_bins=state['accepted_bins'])

    def _accept(self,context,value):
        cfg=self.config;self.stats['accepted_bins']+=1
        if context not in self.states:
            initial=self.initial.setdefault(context,[]);initial.append(value)
            if len(initial)<cfg['minimum_initial_bins']:return
            center=float(np.median(initial));scale=max(cfg['scale_floor_bpm'],float(1.4826*np.median(abs(np.array(initial)-center))))
            self.states[context]=dict(center_bpm=center,scale_bpm=scale,accepted_bins=len(initial))
            self.stats['initialized_contexts']+=1
            return
        state=self.states[context];center=state['center_bpm'];scale=state['scale_bpm']
        # Accepted source bins represent 5s each; do not accelerate after a gap.
        alpha=-math.expm1(-cfg['stride_seconds']/cfg['time_constant_seconds'])
        innovation=float(np.clip(value-center,-cfg['maximum_innovation_sigmas']*scale,cfg['maximum_innovation_sigmas']*scale))
        center_delta=float(np.clip(alpha*innovation,-cfg['maximum_center_step_bpm_per_5s'],cfg['maximum_center_step_bpm_per_5s']))
        proposed=math.sqrt((1-alpha)*scale*scale+alpha*innovation*innovation)
        scale_delta=float(np.clip(proposed-scale,-cfg['maximum_scale_step_bpm_per_5s'],cfg['maximum_scale_step_bpm_per_5s']))
        state.update(center_bpm=center+center_delta,scale_bpm=max(cfg['scale_floor_bpm'],scale+scale_delta),accepted_bins=state['accepted_bins']+1)

    def step(self,end,context,rate,quality_valid,guard_score,freeze_threshold,stable_context):
        cfg=self.config;end=float(end)
        if self.previous is not None and end<=self.previous:raise ValueError('Regular observations must be strictly chronological')
        gap=self.previous is not None and abs(end-self.previous-cfg['stride_seconds'])>1e-5
        changed=self.context is not None and context!=self.context
        if gap:
            self.stats['discarded_on_gap']+=len(self.pending);self.pending.clear();self.quiet_since=None;self.measurements.clear()
        if changed:self.quiet_since=None
        self.previous=end;self.context=context
        self.measurements.append((end,context,float(rate),bool(quality_valid)))
        while self.pending and self.pending[0][0]<end-cfg['maximum_pending_age_seconds']:
            self.pending.popleft();self.stats['expired_bins']+=1
        known=bool(np.isfinite(guard_score) and np.isfinite(freeze_threshold))
        suspicious=known and guard_score>=freeze_threshold
        if suspicious:
            # Quarantine has not entered the baseline, so discard it before promotion.
            self.stats['discarded_suspicious_bins']+=len(self.pending);self.pending.clear()
            self.quiet_since=None;self.stats['suspicious_checks']+=1
            return dict(self.reference(context),update_status='frozen_suspicious',pending_bins=0)
        suitable=bool(quality_valid and np.isfinite(rate) and stable_context and context!='transition' and known)
        if not suitable:
            self.quiet_since=None;self.stats['unsuitable_checks']+=1
            return dict(self.reference(context),update_status='frozen_quality_context_or_unknown_guard',pending_bins=len(self.pending))
        if self.quiet_since is None:self.quiet_since=end
        resumed=end-self.quiet_since>=cfg['resume_stable_seconds']-1e-7
        if resumed:
            previous_state=dict(self.states[context]) if context in self.states else None
            remaining=deque()
            for observed,old_context,value in self.pending:
                if observed<=end-cfg['delay_seconds']+1e-7 and old_context==context:
                    self._accept(old_context,value)
                else:remaining.append((observed,old_context,value))
            self.pending=remaining
            if previous_state is not None:
                state=self.states[context]
                for name,budget in [('center_bpm',cfg['maximum_center_step_bpm_per_5s']),('scale_bpm',cfg['maximum_scale_step_bpm_per_5s'])]:
                    state[name]=float(np.clip(state[name],previous_state[name]-budget,previous_state[name]+budget))
            for observed,old_context,value,good in self.measurements:
                if good and old_context==context and observed>self.last_queued.get(context,-math.inf):
                    self.pending.append((observed,context,value));self.last_queued[context]=observed;self.stats['queued_bins']+=1
            # Backfilled safe-window bins must remain chronological across contexts.
            self.pending=deque(sorted(self.pending,key=lambda item:item[0]))
        return dict(self.reference(context),update_status='eligible' if resumed else 'waiting_stable_period',pending_bins=len(self.pending))


def renormalize_v4(vector,old_center,old_scale,trusted_center,trusted_scale):
    """Same eight definitions; change only center and spread in five columns."""
    vector=np.asarray(vector,float)
    if vector.shape!=(8,) or not np.isfinite(vector).all() or not all(np.isfinite(x) for x in [old_center,old_scale,trusted_center,trusted_scale]) or min(old_scale,trusted_scale)<=0:
        raise ValueError('Finite eight-feature vector and positive reference scales required')
    result=vector.copy()
    last10=vector[0]*old_scale+old_center
    result[0]=(last10-trusted_center)/trusted_scale
    result[[1,2,4,5]]*=old_scale/trusted_scale
    # Columns 3,6,7 are observed fractional changes; never freeze raw rate history.
    return result
