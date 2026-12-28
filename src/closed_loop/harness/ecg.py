"""Reference beats from chest ECG: a simple Pan-Tompkins-style R-peak detector.

This is the developers' reference for T1 and T2 when a dataset gives raw ECG
but no beat annotations (WESAD). It is a plain implementation of the method in
Pan and Tompkins 1985, not a validated tool; where a dataset ships checked
beat annotations, use those instead. Team 3 to review.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt


def r_peaks(ecg: np.ndarray, fs: float) -> np.ndarray:
    """R-peak times in seconds."""
    x = np.asarray(ecg, dtype=float).ravel()
    if len(x) < int(2 * fs):
        return np.array([])
    b, a = butter(2, [5.0 / (fs / 2), 20.0 / (fs / 2)], btype="band")
    f = filtfilt(b, a, x)
    d = np.diff(f, prepend=f[0]) ** 2
    n = max(int(0.15 * fs), 1)
    integ = np.convolve(d, np.ones(n) / n, mode="same")
    refractory = int(0.25 * fs)
    seg = int(2 * fs)
    peaks = []
    for s in range(0, len(integ), seg):
        chunk = integ[s:s + seg]
        if len(chunk) == 0:
            continue
        thr = 0.3 * np.percentile(chunk, 99)
        above = np.where(chunk > thr)[0]
        i = 0
        while i < len(above):
            j = i
            while j + 1 < len(above) and above[j + 1] == above[j] + 1:
                j += 1
            lo, hi = s + above[i], s + above[j] + 1
            # refine to the largest absolute filtered ECG value near the energy bump
            w0, w1 = max(lo - int(0.05 * fs), 0), min(hi + int(0.05 * fs), len(f))
            k = w0 + int(np.argmax(np.abs(f[w0:w1])))
            if not peaks or k - peaks[-1] > refractory:
                peaks.append(k)
            elif abs(f[k]) > abs(f[peaks[-1]]):
                peaks[-1] = k
            i = j + 1
    return np.asarray(peaks, dtype=float) / fs
