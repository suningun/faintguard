"""Causal, waveform-supported rescue of rejected V3 PPG; no ECG or expected HR."""

import numpy as np
from scipy.signal import detrend, find_peaks
from neurokit2 import ppg_findpeaks

from pulse_cleaning_v3 import metrics as v3_metrics, accepts as v3_accepts
from ppg_period_detector import period_correlation
from extract_features_and_split import RejectedWindow

VARIANTS = {
    'v3': (),
    'long_consensus': ('long',),
    'dual_polarity': ('inverse',),
    'supported_secondary': ('secondary',),
    'combined': ('long', 'inverse', 'secondary'),
}


def periodic_evidence(signal, fs, rate):
    signal = detrend(signal)
    lag = 60/rate*fs
    shifts = np.arange(max(1, round(.25*fs)), min(len(signal)//2, round(2.5*fs))+1)
    correlation = period_correlation(signal, shifts)
    peaks, _ = find_peaks(correlation, prominence=.05)
    near = peaks[abs(shifts[peaks]/lag-1) <= .2]
    peak = float(max(correlation[near], default=-1))
    exact = float(np.interp(lag, shifts, correlation, left=-1, right=-1))
    return peak, exact


def secondary_evidence(time, signal, start, end, fs):
    peaks = np.asarray(ppg_findpeaks(signal, sampling_rate=fs, method='elgendi')['PPG_Peaks'], int)
    times = time[peaks]
    inside = (times[1:] >= start) & (times[1:] < end)
    rr = np.diff(times)[inside]
    if len(rr) < 3: raise RejectedWindow('insufficient_secondary_intervals')
    rate = float(np.median(60/rr))
    cycles = []
    for left, right in zip(peaks[:-1][inside], peaks[1:][inside]):
        if right-left < 4: continue
        cycle = np.interp(np.linspace(left, right, 32), np.arange(left, right+1), signal[left:right+1])
        cycle -= cycle.mean()
        norm = np.linalg.norm(cycle)
        if norm > 1e-12: cycles.append(cycle/norm)
    if len(cycles) < 2: raise RejectedWindow('insufficient_secondary_cycles')
    template = np.median(cycles, axis=0)
    template_score = float(np.median(np.array(cycles)@(template/max(np.linalg.norm(template), 1e-12))))
    lo, hi = np.searchsorted(time, [start, end])
    current = detrend(signal[lo:hi])
    if len(current) < .9*fs*5: raise RejectedWindow('incomplete_current_bin')
    power = abs(np.fft.rfft(current*np.hanning(len(current))))**2
    freq = np.fft.rfftfreq(len(current), 1/fs)
    total = power[(freq >= .1) & (freq <= 5)].sum()
    fundamental = abs(freq-rate/60) <= .25
    harmonic = abs(freq-2*rate/60) <= .25
    period, _ = periodic_evidence(current, fs, rate)
    long_period, _ = periodic_evidence(signal, fs, rate)
    return dict(rate_bpm=rate, template=template_score,
        interval_cv=float(np.std(rr)/np.mean(rr)), period=period, long_period=long_period,
        spectral=float(power[fundamental|harmonic].sum()/max(total, 1e-30)),
        fundamental=float(power[fundamental].sum()/max(total, 1e-30)))


def evidence(time, filtered, start, end, fs, original, overlap, rms):
    """Return every predeclared rescue, preserving V3 accepted pulse estimates."""
    base_valid = original['valid'] is True or original['valid'] == 'True'
    result = dict(base_rate=float(original['rate_bpm']), base_valid=base_valid,
                  motion_veto=bool(rms >= .02 and overlap >= .8), rescues=[])
    if base_valid or result['motion_veto']: return result
    if not np.isfinite(filtered).all() or len(filtered) < .9*fs*5: return result
    for polarity in [1, -1]:
        signal = filtered*polarity
        try:
            values = v3_metrics(time, signal, start, end, fs)
            rate = values['rate_bpm']
            long_period, _ = periodic_evidence(signal, fs, rate)
            lo, hi = np.searchsorted(time, [start, end])
            _, current_exact = periodic_evidence(signal[lo:hi], fs, rate)
            if polarity == -1 and v3_accepts(values, 'balanced'):
                result['rescues'].append(dict(kind='inverse', rate=rate, quality=values['template']+values['period']))
            if values['agreement'] >= .8 and values['template'] >= .9 and values['spectral'] >= .5 and long_period >= .6 and current_exact >= .2:
                result['rescues'].append(dict(kind='long', rate=rate, quality=values['template']+long_period))
        except (RejectedWindow, ValueError, IndexError, ZeroDivisionError): pass
        try:
            values = secondary_evidence(time, signal, start, end, fs)
            if values['template'] >= .9 and values['interval_cv'] <= .12 and values['period'] >= .6 and values['long_period'] >= .6 and values['spectral'] >= .6 and values['fundamental'] >= .15:
                result['rescues'].append(dict(kind='secondary', rate=values['rate_bpm'], quality=values['template']+values['period']))
        except (RejectedWindow, ValueError, IndexError, ZeroDivisionError): pass
    return result


def choose(evidence, variant):
    if evidence['base_valid']: return evidence['base_rate'], True, 'v3_retained'
    supported = [r for r in evidence['rescues'] if r['kind'] in VARIANTS[variant]]
    if not supported: return np.nan, False, 'waveform_or_motion_quality'
    rates = [r['rate'] for r in supported]
    if max(rates)-min(rates) > max(5., .1*np.median(rates)):
        return np.nan, False, 'ambiguous_rescue_rates'
    best = max(supported, key=lambda r:r['quality'])
    return float(best['rate']), True, best['kind']
