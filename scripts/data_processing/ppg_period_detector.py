"""Period-guided PPG peak spacing; all inputs end at the current cutoff."""

import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import uniform_filter1d

from extract_features_and_split import RejectedWindow

CONFIG = dict(name="period_guided_peaks_v1", minimum_period_correlation=.5,
              status="rejected_experiment_not_used_by_v2",
              period_search_seconds=[.28, 2.5], near_best_correlation_tolerance=.08,
              minimum_peak_spacing_period_fraction=.65, maximum_rate_period_error_fraction=.25,
              note="Experimental waveform periodicity, not normal-rate or trend gating")


def period_correlation(signal, shifts):
    signal = np.asarray(signal, dtype=float)
    # FFT products and prefix sums give the centered Pearson correlation at each lag.
    signal = signal-signal.mean()
    n = len(signal)
    size = 1 << (2*n-1).bit_length()
    products = np.fft.irfft(np.abs(np.fft.rfft(signal, size))**2, size)[shifts]
    cs = np.r_[0., np.cumsum(signal)]
    squares = np.r_[0., np.cumsum(signal**2)]
    count = n-shifts
    sx, sy = cs[n]-cs[shifts], cs[n-shifts]
    xx, yy = squares[n]-squares[shifts], squares[n-shifts]
    denom = np.sqrt(np.maximum(0, xx-sx*sx/count)*np.maximum(0, yy-sy*sy/count))
    return np.divide(products-sx*sy/count, denom, out=np.full(len(shifts), -1.), where=denom > 1e-15)


def ppg_period_bin(time, filtered, start, end, fs):
    lo, hi = np.searchsorted(time, [start, end])
    signal = filtered[lo:hi]
    if len(signal) < .9*fs*5 or not np.isfinite(signal).all():
        raise RejectedWindow("insufficient_signal")
    lower, upper = max(1, int(.28*fs)), min(len(signal)//2, int(2.5*fs))
    shifts = np.arange(lower, upper+1)
    correlation = period_correlation(signal, shifts)
    maxima, _ = find_peaks(correlation, prominence=.05)
    usable = maxima[correlation[maxima] >= CONFIG["minimum_period_correlation"]]
    if not len(usable): raise RejectedWindow("no_supported_pulse_period")
    best = np.max(correlation[usable])
    near_best = usable[correlation[usable] >= best-CONFIG["near_best_correlation_tolerance"]]
    chosen = near_best[0]
    period = shifts[chosen]/fs
    a, b = np.searchsorted(time, [max(time[0], start-5), end])
    values = filtered[a:b]
    rms = np.sqrt(np.maximum(0., uniform_filter1d(values**2, max(1, round(2*fs)), mode="nearest")))
    peaks, _ = find_peaks(values, distance=max(1, round(.65*period*fs)), prominence=.4*rms,
                          wlen=max(3, round(2*fs)))
    ends = time[a+peaks[1:]]
    mask = (ends >= start) & (ends < end)
    if not mask.any(): raise RejectedWindow("no_pulse_intervals")
    rate = float(np.median(60/np.diff(time[a+peaks])[mask]))
    if abs(rate/(60/period)-1) > CONFIG["maximum_rate_period_error_fraction"]:
        raise RejectedWindow("peak_period_disagreement")
    return rate, float(correlation[chosen])
