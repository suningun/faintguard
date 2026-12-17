"""Frozen fallback reference policy and causal stream windows."""

from collections import deque
import numpy as np
from .features import compact_features

CONFIG = dict(bin_seconds=5, recovery_seconds=120, recovery_phase_seconds=[30, 60],
              minimum_motion_coverage=0.9, motion_quantiles=[0.4, 0.8],
              prior_seconds=900, mature_seconds=300, adaptation_tau_seconds=3600,
              scale_floor_bpm=5, initial_scale_floor_bpm=10,
              update_deviation_limit=2.5, freeze_deviation_limit=3,
              update_delta_limit_bpm=10, baseline_bound_prior_scales=2,
              note="Experimental engineering defaults; not clinical thresholds")


class PersonalProfile:
    """Profiles are updated after the window is emitted, never using future bins."""
    def __init__(self, priors):
        self.priors = priors
        self.state = {c: dict(mean=p["mean_bpm"], variance=p["scale_bpm"]**2, seconds=0.0)
                      for c, p in priors.items()}

    def reference(self, context):
        prior, state = self.priors[context], self.state[context]
        confidence = min(.95, state["seconds"]/(state["seconds"]+CONFIG["prior_seconds"]))
        center = (1-confidence)*prior["mean_bpm"] + confidence*state["mean"]
        variance = ((1-confidence)*prior["scale_bpm"]**2 + confidence*state["variance"]
                    + (1-confidence)*prior["scale_bpm"]**2)
        scale = max(CONFIG["scale_floor_bpm"], float(np.sqrt(variance)))
        phase = "population" if state["seconds"] == 0 else "personalizing" if state["seconds"] < CONFIG["mature_seconds"] else "established"
        return center, scale, state["seconds"], confidence, phase

    def update(self, contexts, rates, deviations, deltas):
        if np.max(np.abs(deviations)) > CONFIG["freeze_deviation_limit"]:
            return [False]*6
        if np.max(np.abs(deltas)) > CONFIG["update_delta_limit_bpm"] or len(set(contexts)) != 1:
            return [False]*6
        updated = []
        alpha = 1-np.exp(-5/CONFIG["adaptation_tau_seconds"])
        for context, rate, deviation in zip(contexts, rates, deviations):
            allow = abs(deviation) <= CONFIG["update_deviation_limit"]
            updated.append(bool(allow))
            if not allow:
                continue
            state, prior = self.state[context], self.priors[context]
            error = float(np.clip(rate-state["mean"], -2*prior["scale_bpm"], 2*prior["scale_bpm"]))
            state["mean"] += alpha*error
            bound = CONFIG["baseline_bound_prior_scales"]*prior["scale_bpm"]
            state["mean"] = float(np.clip(state["mean"], prior["mean_bpm"]-bound, prior["mean_bpm"]+bound))
            state["variance"] = (1-alpha)*state["variance"] + alpha*error**2
            state["seconds"] += 5
        return updated


PROFILE_DELAY_SECONDS = 120


class DelayedProfile:
    """Only observations at least 120 seconds old can enter the existing updater."""
    def __init__(self, priors):
        self.profile = PersonalProfile(priors)
        self.pending = deque()

    def reference(self, context, end):
        while self.pending and self.pending[0][0] <= end-PROFILE_DELAY_SECONDS:
            _, old_context, rate = self.pending.popleft()
            baseline, scale, *_ = self.profile.reference(old_context)
            self.profile.update([old_context], [rate], [(rate-baseline)/scale], [0.])
        return self.profile.reference(context)

    def observe(self, context, rate, end):
        self.pending.append((end, context, rate))


def stream_features(rows, priors, seconds):
    """One row per five seconds; invalid bins break windows, never become zero rates."""
    bins = seconds//5
    profile = DelayedProfile(priors)
    history = deque(maxlen=bins)
    previous = None
    for row in rows:
        end = float(row["end_seconds"])
        if previous is not None and abs(end-previous-5) > 1e-5:
            history.clear()
        previous = end
        reference = profile.reference(row["context"], end)
        valid = bool(row["valid"])
        history.append(row)
        vector = None
        # A separate context forest sees windows wholly within that context.
        # Transitions are assigned to a pooled forest, not to the destination context.
        context = row["context"]
        if len(history) == bins:
            context = context if len({r["context"] for r in history}) == 1 else "transition"
            if all(r["valid"] for r in history):
                rates = np.array([r["rate_bpm"] for r in history])
                vector = compact_features(rates, reference[0], reference[1])
        yield row, vector, context, reference
        if valid:
            profile.observe(row["context"], float(row["rate_bpm"]), end)
