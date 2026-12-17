"""Movement context from calibrated acceleration in g."""

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
from .reference import CONFIG

def dynamic_motion(time, acceleration, valid, rate):
    result = np.full(len(time), np.nan)
    new = np.r_[True, (~valid[:-1]) | (~valid[1:]) | (np.diff(time) > 2.5 / rate)]
    edges = np.r_[np.flatnonzero(new), len(time)]
    sos = butter(1, 0.25, fs=rate, btype="lowpass", output="sos")
    for a, b in zip(edges[:-1], edges[1:]):
        if not valid[a]:
            continue
        gravity = np.column_stack([sosfilt(sos, acceleration[a:b, axis],
                                  zi=sosfilt_zi(sos)*acceleration[a, axis])[0] for axis in range(3)])
        result[a:b] = np.linalg.norm(acceleration[a:b] - gravity, axis=1)
    return result


def bin_motion(time, intensity, rate, start):
    values = []
    for i in range(6):
        lo, hi = start + 5*i, start + 5*(i+1)
        a, b = np.searchsorted(time, [lo, hi])
        if (b-a < CONFIG["minimum_motion_coverage"]*rate*5 or b <= a
                or not np.isfinite(intensity[a:b]).all()
                or time[a] - lo > 2.5/rate or hi-time[b-1] > 2.5/rate
                or (np.diff(time[a:b]) > 2.5/rate).any()):
            return None
        values.append(float(np.sqrt(np.mean(intensity[a:b]**2))))
    return values


class MotionContext:
    def __init__(self):
        self.last_active = -np.inf
        self.previous_end = None

    def select(self, time, intensity, rules):
        if self.previous_end is not None and time-self.previous_end > 5:
            self.last_active = -np.inf
        self.previous_end = time+5
        if intensity > rules["high_threshold_g"]:
            self.last_active = time+5
            return "high"
        if intensity > rules["low_threshold_g"]:
            self.last_active = time+5
            return "moderate"
        elapsed = time-self.last_active
        if 0 <= elapsed < CONFIG["recovery_seconds"]:
            return "recovery_early" if elapsed < 30 else "recovery_mid" if elapsed < 60 else "recovery_late"
        return "low"
