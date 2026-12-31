"""PPG systolic peak detection after Elgendi et al. 2013 (PLoS ONE 8(10):e76585).

Team 3 section 3 calls this the Pan-Tompkins analogue for PPG. Caveat from
Team 3: it was validated on fingertip PPG at 367 Hz, not wrist PPG.

Steps: bandpass 0.5-8 Hz (done by the caller), keep positive samples and
square them, two moving averages (peak ~111 ms, beat ~667 ms), mark blocks
where the peak average exceeds the beat average plus an offset, drop blocks
narrower than the peak window, take the maximum of each block.

Pan-Tompkins ideas for PPG (Team 2 sensing doc section 15, Dec 31; placeholders):
  * ``refine_peaks``: a lockout after each beat (273 ms by default) keeps the taller of
    two peaks that close, and a small hump soon after a beat (the second, dicrotic hump)
    is dropped. Safety reads the raw peaks, so these rules can never hide a fast rhythm.
  * ``second_look``: where a gap is much longer than usual, look again for a smaller
    peak (Pan-Tompkins' searchback). The caller uses it only on a still wrist, and
    recovered beats go into heart rate, never HRV.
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


def refine_peaks(x: np.ndarray, peaks: np.ndarray, fs: float, cfg: SignalConfig) -> np.ndarray:
    """Lockout and second-hump rejection (Team 2 section 15)."""
    peaks = np.asarray(peaks, dtype=int)
    if len(peaks) < 2:
        return peaks
    lock = cfg.beat_lockout_ms / 1000.0 * fs
    kept: list[int] = []
    for p in peaks:
        if kept and p - kept[-1] < lock:
            if x[p] > x[kept[-1]]:
                kept[-1] = int(p)
            continue
        kept.append(int(p))
    if cfg.second_hump_reject and len(kept) >= 3:
        # the usual gap from tall peaks only, so humps as many as beats cannot halve it
        k = np.asarray(kept)
        amps = x[k]
        tall = k[amps >= cfg.second_hump_amp_frac * float(np.median(np.sort(amps)[len(amps) // 2:]))]
        med = float(np.median(np.diff(tall))) if len(tall) >= 2 else float(np.median(np.diff(k)))
        window = min(cfg.second_hump_window_ms / 1000.0 * fs, cfg.second_hump_max_gap_frac * med)
        out = [kept[0]]
        for p in kept[1:]:
            if p - out[-1] < window and x[p] < cfg.second_hump_amp_frac * x[out[-1]]:
                continue  # a small hump soon after the beat: the dicrotic wave, not a beat
            out.append(p)
        kept = out
    return np.asarray(kept, dtype=int)


def second_look(x: np.ndarray, peaks: np.ndarray, fs: float, cfg: SignalConfig) -> np.ndarray:
    """Beats recovered from gaps much longer than usual (Pan-Tompkins searchback, Team 2 section 15).

    Returns only the recovered peak indices. Each must clear the lockout from both
    neighbours and reach second_look_amp_frac of the median peak height."""
    peaks = np.asarray(peaks, dtype=int)
    if len(peaks) < 4:
        return np.array([], dtype=int)
    gaps = np.diff(peaks)
    med = float(np.median(gaps))
    amp = float(np.median(x[peaks]))
    lock = int(round(cfg.beat_lockout_ms / 1000.0 * fs))
    found = []
    for a, b in zip(peaks[:-1], peaks[1:]):
        if b - a <= cfg.second_look_gap_frac * med:
            continue
        lo, hi = a + lock, b - lock
        if hi - lo < 3:
            continue
        seg = x[lo:hi]
        k = lo + int(np.argmax(seg))
        if 0 < k < len(x) - 1 and x[k] >= x[k - 1] and x[k] >= x[k + 1] and x[k] >= cfg.second_look_amp_frac * amp:
            found.append(k)
    return np.asarray(found, dtype=int)
