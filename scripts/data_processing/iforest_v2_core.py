"""Shared causal feature/profile definitions for PPG training and ECG diagnostics."""

from collections import deque

import numpy as np

from extract_features_and_split import detect_pulses, RejectedWindow
from prepare_personalized import PersonalProfile, CONTEXTS

FEATURES = ("current_level_z", "minimum_level_z", "maximum_level_z", "net_change_z",
            "linear_trend_z", "relative_drop", "sustained_drop_z", "bin_change_std_z",
            "range_z", "peak_to_current_z", "last_change_z")
QUALITY = dict(minimum_period_correlation=.5, period_tolerance=.15,
               minimum_bin_samples_fraction=.9,
               scope="PPG-only periodicity heuristic, not a validated signal-quality classifier")
PROFILE_DELAY_SECONDS = 120


def ppg_bin(time, filtered, start, end, fs):
    a, b = np.searchsorted(time, [max(time[0], start-5), end])
    peaks = detect_pulses(filtered[a:b], fs)+a
    intervals = np.diff(time[peaks])
    ends = time[peaks[1:]]
    inside = (ends >= start) & (ends < end)
    if not inside.any():
        raise RejectedWindow("no_pulse_intervals")
    rate = float(np.median(60/intervals[inside]))
    lo, hi = np.searchsorted(time, [start, end])
    signal = filtered[lo:hi]
    if len(signal) < QUALITY["minimum_bin_samples_fraction"]*fs*5 or not np.isfinite(signal).all():
        raise RejectedWindow("insufficient_signal")
    lag = 60/rate*fs
    tolerance = QUALITY["period_tolerance"]
    lags = range(max(1, round(lag*(1-tolerance))), min(len(signal)//2, round(lag*(1+tolerance)))+1)
    correlations = []
    for shift in lags:
        x, y = signal[shift:], signal[:-shift]
        x, y = x-x.mean(), y-y.mean()
        norm = np.linalg.norm(x)*np.linalg.norm(y)
        correlations.append(float(x@y/norm) if norm > 0 else -1)
    quality = max(correlations, default=-1)
    return rate, quality


def compact_features(rates, baseline, scale):
    rates = np.asarray(rates, dtype=float)
    if rates.ndim != 1 or len(rates) < 3 or not np.isfinite(rates).all() or scale <= 0:
        raise ValueError("Finite rates, at least three bins and positive scale required")
    edge = min(2, len(rates)//3)
    first, last = np.median(rates[:edge]), np.median(rates[-edge:])
    changes = np.diff(rates)
    slope = np.polyfit(np.linspace(0, 1, len(rates)), rates, 1)[0]
    downward_fraction = np.maximum(-changes, 0).sum()/(np.abs(changes).sum()+1e-9)
    return np.array([(last-baseline)/scale, (rates.min()-baseline)/scale,
                     (rates.max()-baseline)/scale, (last-first)/scale, slope/scale,
                     max(0, first-last)/max(first, 1),
                     max(0, first-last)/scale*downward_fraction,
                     np.std(changes)/scale, np.ptp(rates)/scale,
                     (rates.max()-last)/scale, changes[-1]/scale])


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
