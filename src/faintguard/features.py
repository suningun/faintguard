"""The fixed eight personal features and eleven inputs used by the bundled fallback."""

import numpy as np

FEATURES = ('recent_current_level_z', 'recent_net_change_z', 'recent_sustained_drop_z',
            'recent_relative_drop_30s', 'change_60s_personal_z', 'change_120s_personal_z',
            'relative_drop_60s', 'relative_drop_120s')
BASE_FEATURES = ('current_level_z', 'minimum_level_z', 'maximum_level_z', 'net_change_z',
    'linear_trend_z', 'relative_drop', 'sustained_drop_z', 'bin_change_std_z',
    'range_z', 'peak_to_current_z', 'last_change_z')
HISTORY = dict(history_seconds=300, exclude_current_seconds=30, minimum_history_bins=12,
               scale_floor_bpm=2., lag_reference_seconds=10, lag_minimum_bins=2, lags=[60, 120])


def compact_features(rates, baseline, scale):
    rates = np.asarray(rates, dtype=float)
    if rates.ndim != 1 or len(rates) < 3 or not np.isfinite(rates).all() or scale <= 0:
        raise ValueError('Finite rates, at least three bins and positive scale required')
    edge = min(2, len(rates)//3)
    first, last = np.median(rates[:edge]), np.median(rates[-edge:])
    changes = np.diff(rates)
    slope = np.polyfit(np.linspace(0, 1, len(rates)), rates, 1)[0]
    downward_fraction = np.maximum(-changes, 0).sum()/(np.abs(changes).sum()+1e-9)
    return np.array([(last-baseline)/scale, (rates.min()-baseline)/scale,
        (rates.max()-baseline)/scale, (last-first)/scale, slope/scale,
        max(0, first-last)/max(first, 1), max(0, first-last)/scale*downward_fraction,
        np.std(changes)/scale, np.ptp(rates)/scale, (rates.max()-last)/scale, changes[-1]/scale])


def history_features(times, values, valid, contexts, end, current_rates, current_context):
    times = np.asarray(times, float); values = np.asarray(values, float)
    valid = np.asarray(valid, bool); contexts = np.asarray(contexts)
    current_rates = np.asarray(current_rates, float)
    if current_rates.shape != (6,) or not np.isfinite(current_rates).all():
        raise ValueError('A complete finite six-bin current window is required')
    same = valid & (contexts == current_context)
    mask = (times >= end-HISTORY['history_seconds']) & (times <= end-HISTORY['exclude_current_seconds']) & same
    past = values[mask]
    ref = dict(history_bins=int(len(past)), history_confidence=min(1., len(past)/54.),
        anchor_bpm=np.nan, scale_bpm=np.nan, lag60_bins=0, lag120_bins=0,
        lag60_bpm=np.nan, lag120_bpm=np.nan, reason='insufficient_personal_history')
    if len(past) < HISTORY['minimum_history_bins']:
        return None, ref
    anchor = float(np.median(past))
    scale = max(HISTORY['scale_floor_bpm'], float(1.4826*np.median(abs(past-anchor))))
    ref.update(anchor_bpm=anchor, scale_bpm=scale)
    lag_values = []
    for lag in HISTORY['lags']:
        found = values[(times > end-lag-HISTORY['lag_reference_seconds']) & (times <= end-lag) & same]
        ref[f'lag{lag}_bins'] = int(len(found))
        if len(found) < HISTORY['lag_minimum_bins']:
            ref['reason'] = f'insufficient_{lag}s_context'
            return None, ref
        previous = float(np.median(found)); ref[f'lag{lag}_bpm'] = previous; lag_values.append(previous)
    last = float(np.median(current_rates[-2:]))
    base = compact_features(current_rates, anchor, scale)
    extra = np.array([(last-lag_values[0])/scale, (last-lag_values[1])/scale,
        max(0., (lag_values[0]-last)/max(lag_values[0], 1.)),
        max(0., (lag_values[1]-last)/max(lag_values[1], 1.))])
    vector = np.r_[base[[0, 3, 6, 5]], extra]
    assert vector.shape == (8,) and np.isfinite(vector).all()
    ref['reason'] = ''
    return vector, ref


def arrays_from_rows(rows):
    return (np.array([float(r['end_seconds']) for r in rows]),
            np.array([float(r['rate_bpm']) for r in rows]),
            np.array([r['valid'] is True or r['valid'] == 'True' for r in rows]),
            np.array([r['context'] for r in rows]))


def current_window(arrays, end):
    times, values, valid, _ = arrays
    mask = (times > end-30) & (times <= end)
    if sum(mask) != 6 or not valid[mask].all():
        return None
    return values[mask]
