"""PPG-only pulse extraction with independent detectors and waveform evidence.

Multiscale comparisons follow MSPTDfast (Charlton et al., 2025), with NumPy
comparisons and refinement at the original sampling rate. Elgendi detection
uses NeuroKit2. No ECG input, expected rate, rate-change gate or beat insertion.
"""

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, detrend, find_peaks
from neurokit2 import ppg_findpeaks

from extract_features_and_split import RejectedWindow
from ppg_period_detector import period_correlation

CONFIG = dict(name="dual_detector_waveform_v3", band_hz=[.5, 4.], filter_order=2,
              context_seconds=5, detector_window_seconds=6, target_detector_hz=20,
              minimum_supported_period_bpm=30, match_tolerance_seconds=.15,
              note="Heuristic quality, not an artifact-free or medical guarantee")
GATES = {
    "loose": dict(agreement=.6, template=.7, period=.3, spectral=.35),
    "balanced": dict(agreement=.7, template=.8, period=.45, spectral=.45),
    "strict": dict(agreement=.8, template=.9, period=.6, spectral=.6),
}


def clean_segments(raw, segments, fs):
    result = np.full(len(raw), np.nan)
    edges = np.r_[0, np.flatnonzero(np.diff(segments) != 0)+1, len(raw)]
    sos = butter(CONFIG["filter_order"], CONFIG["band_hz"], btype="bandpass", fs=fs, output="sos")
    for a, b in zip(edges[:-1], edges[1:]):
        if segments[a] < 0: continue
        values = raw[a:b]
        result[a:b] = sosfilt(sos, values, zi=sosfilt_zi(sos)*values[0])[0]
    return result


def multiscale_peaks(signal, fs):
    width = round(CONFIG["detector_window_seconds"]*fs)
    if len(signal) <= width:
        starts = [0]
    else:
        starts = list(range(0, len(signal)-width+1, max(1, round(width*.8))))
        if starts[-1] != len(signal)-width: starts.append(len(signal)-width)
    factor = max(1, int(fs//CONFIG["target_detector_hz"]))
    peaks = []
    for start in starts:
        win = signal[start:start+width]
        x = detrend(win[::factor])
        n = len(x)
        minimum_hz = CONFIG["minimum_supported_period_bpm"]/60
        max_scale = min(int(np.ceil(n/2)-1), int((n/2-1)/((n/(fs/factor))*minimum_hz)))
        if max_scale < 1: continue
        k = np.arange(1, max_scale+1)[:, None]
        i = np.arange(n)[None, :]
        mask = (i >= k) & (i < n-k)
        extrema = mask & (x[i] > x[np.maximum(0, i-k)]) & (x[i] > x[np.minimum(n-1, i+k)])
        scale = int(np.argmax(extrema.sum(axis=1)))
        detected = np.flatnonzero(extrema[:scale+1].all(axis=0))*factor
        radius = max(1, round(.15*fs))
        for p in detected:
            a, b = max(0, p-radius), min(len(win), p+radius+1)
            peaks.append(start+a+int(np.argmax(win[a:b])))
    return np.unique(peaks).astype(int)


def rate_from_peaks(time, peaks, start, end):
    beats = time[peaks]
    inside = (beats[1:] >= start) & (beats[1:] < end)
    if not inside.any(): raise RejectedWindow("no_current_intervals")
    return float(np.median(60/np.diff(beats)[inside]))


def metrics(time, signal, start, end, fs):
    if len(time) != len(signal) or len(time) < 2*fs or not np.isfinite(signal).all():
        raise RejectedWindow("insufficient_signal")
    primary = multiscale_peaks(signal, fs)
    secondary = np.asarray(ppg_findpeaks(signal, sampling_rate=fs, method="elgendi")["PPG_Peaks"], dtype=int)
    rate = rate_from_peaks(time, primary, start, end)
    other_rate = rate_from_peaks(time, secondary, start, end)
    a = primary[(time[primary] >= start) & (time[primary] < end)]
    b = secondary[(time[secondary] >= start) & (time[secondary] < end)]
    if len(a) < 2 or len(b) < 2: raise RejectedWindow("insufficient_current_pulses")
    # One-to-one matching avoids giving duplicated peaks perfect agreement.
    remaining = list(b)
    matched = 0
    for peak in a:
        if not remaining: break
        distances = np.abs(np.array(remaining)-peak)
        nearest = int(np.argmin(distances))
        if distances[nearest] <= CONFIG["match_tolerance_seconds"]*fs:
            matched += 1
            remaining.pop(nearest)
    agreement = 2*matched/(len(a)+len(b))
    agreement *= min(1., max(5., .1*rate)/(abs(rate-other_rate)+1e-9))
    cycles = []
    for left, right in zip(primary[:-1], primary[1:]):
        if not start <= time[right] < end or right-left < 4: continue
        cycle = np.interp(np.linspace(left, right, 32), np.arange(left, right+1), signal[left:right+1])
        cycle -= cycle.mean()
        norm = np.linalg.norm(cycle)
        if norm > 1e-12: cycles.append(cycle/norm)
    template = 0.
    if len(cycles) >= 2:
        middle = np.median(cycles, axis=0)
        if np.linalg.norm(middle) > 0:
            template = float(np.median(np.array(cycles)@(middle/np.linalg.norm(middle))))
    lo, hi = np.searchsorted(time, [start, end])
    current = detrend(signal[lo:hi])
    if len(current) < .9*fs*5: raise RejectedWindow("incomplete_current_bin")
    lags = np.arange(max(1, round(.25*fs)), min(len(current)//2, round(2.5*fs))+1)
    correlation = period_correlation(current, lags)
    maxima, _ = find_peaks(correlation, prominence=.1)
    period = 60/rate*fs
    near = maxima[np.abs(lags[maxima]/period-1) <= .2]
    periodicity = float(max(correlation[near], default=-1))
    power = abs(np.fft.rfft(current*np.hanning(len(current))))**2
    frequency = np.fft.rfftfreq(len(current), 1/fs)
    total = power[(frequency >= .1) & (frequency <= 5)].sum()
    supported = (abs(frequency-rate/60) <= .25) | (abs(frequency-2*rate/60) <= .25)
    spectral = float(power[supported].sum()/total) if total > 0 else 0.
    return dict(rate_bpm=rate, agreement=float(agreement), template=template,
                period=periodicity, spectral=spectral, secondary_rate_bpm=other_rate,
                primary_count=len(a), secondary_count=len(b))


def passes(values, gate):
    return all(values[key] >= value for key, value in GATES[gate].items())


def motion_overlap(time, signal, motion_time, acceleration, start, end):
    """Ambiguous cadence can mimic a pulse; this is a veto, not ECG correction."""
    lo, hi = np.searchsorted(time, [start, end])
    current = detrend(signal[lo:hi])
    t = time[lo:hi]
    a, b = np.searchsorted(motion_time, [start, end])
    if b-a < 10 or not np.isfinite(acceleration[a:b]).all(): return 1., float("inf")
    axes = np.column_stack([np.interp(t, motion_time[a:b], acceleration[a:b, k]) for k in range(3)])
    axes -= axes.mean(axis=0)
    rms = float(np.sqrt(np.mean(np.sum(axes**2, axis=1))))
    frequencies = np.fft.rfftfreq(len(current), np.median(np.diff(t)))
    band = (frequencies >= .4) & (frequencies <= 4)
    ppg_power = abs(np.fft.rfft(current*np.hanning(len(current))))**2
    p = ppg_power[band]
    similarities = []
    for k in range(3):
        q = (abs(np.fft.rfft(axes[:, k]*np.hanning(len(current))))**2)[band]
        denominator = np.linalg.norm(p)*np.linalg.norm(q)
        similarities.append(float(p@q/denominator) if denominator > 0 else 0.)
    return max(similarities), rms


def accepts(values, gate, overlap=0., motion_rms=0., veto=False):
    return passes(values, gate) and not (veto and motion_rms >= .02 and overlap >= .8)
