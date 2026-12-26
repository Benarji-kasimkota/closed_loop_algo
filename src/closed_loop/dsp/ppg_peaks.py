"""PPG systolic peak detection after Elgendi et al. 2013 (PLoS ONE 8(10):e76585).

Team 3 section 3 calls this the Pan-Tompkins analogue for PPG. Caveat from
Team 3: it was validated on fingertip PPG at 367 Hz, not wrist PPG.

Steps: bandpass 0.5-8 Hz (done by the caller), keep positive samples and
square them, two moving averages (peak ~111 ms, beat ~667 ms), mark blocks
where the peak average exceeds the beat average plus an offset, drop blocks
narrower than the peak window, take the maximum of each block.
"""

from __future__ import annotations

import numpy as np

from ..config import SignalConfig
from .filters import moving_average


def detect_peaks(filtered_ppg: np.ndarray, fs: float, cfg: SignalConfig) -> np.ndarray:
    """Return sample indices of systolic peaks in an already-bandpassed PPG."""
    x = np.asarray(filtered_ppg, dtype=float)
    if len(x) < int(cfg.elgendi_w2_s * fs) + 2:
        return np.array([], dtype=int)
    y = np.where(x > 0, x, 0.0) ** 2
    w1 = max(int(round(cfg.elgendi_w1_s * fs)), 1)
    w2 = max(int(round(cfg.elgendi_w2_s * fs)), 1)
    ma_peak = moving_average(y, w1)
    ma_beat = moving_average(y, w2)
    alpha = cfg.elgendi_beta * np.mean(y)
    blocks = ma_peak > (ma_beat + alpha)

    peaks = []
    i = 0
    n = len(blocks)
    while i < n:
        if blocks[i]:
            j = i
            while j < n and blocks[j]:
                j += 1
            if (j - i) >= w1:
                seg = x[i:j]
                peaks.append(i + int(np.argmax(seg)))
            i = j
        else:
            i += 1
    return np.asarray(peaks, dtype=int)


def peak_times(x: np.ndarray, peaks: np.ndarray, fs: float) -> np.ndarray:
    """Peak times in seconds, refined by parabolic interpolation.

    Team 3 section 7: 64 Hz gives 15.6 ms steps, coarse for RMSSD; interpolation
    is one of the two fixes it names (the other is sampling at 128 Hz or more).
    """
    t = peaks.astype(float)
    for k, p in enumerate(peaks):
        if 0 < p < len(x) - 1:
            a, b, c = x[p - 1], x[p], x[p + 1]
            denom = a - 2 * b + c
            if denom != 0:
                t[k] = p + 0.5 * (a - c) / denom
    return t / fs
