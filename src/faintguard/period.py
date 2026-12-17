"""Local waveform periodicity evidence."""

import numpy as np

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
