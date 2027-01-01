"""Heart rate for the safety layer only.

Day 2 review (Team 1, confirmed by Team 3): the beat-quality rules drop beats
that differ from their neighbours by more than 20%. A fast irregular rhythm
fails that rule on many beats, so a heart rate built only from accepted beats,
and only on windows where 80% of beats pass, can switch off the 150 bpm
ceiling exactly when it matters. Team 1 suggested "a beat count per minute or
the spectral rate". This module gives both and returns the higher one, so the
safety rules lean towards warning (a developer choice for the researchers to
review).

Nothing here uses the template, the neighbour rule or the 80% window rule.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch

SPECTRAL_BAND_HZ = (0.5, 4.0)  # 30 to 240 bpm (Team 2 17.1 item 9, Jan 1: 0.7 Hz missed rates under 42 bpm)


def count_rate(peaks: np.ndarray, fs: float) -> float | None:
    if len(peaks) < 2:
        return None
    span = (peaks[-1] - peaks[0]) / fs
    return None if span <= 0 else float(60.0 * (len(peaks) - 1) / span)


def spectral_rate(x: np.ndarray, fs: float) -> float | None:
    if len(x) < int(8 * fs):
        return None
    f, p = welch(x - np.mean(x), fs=fs, nperseg=min(len(x), int(16 * fs)))
    band = (f >= SPECTRAL_BAND_HZ[0]) & (f <= SPECTRAL_BAND_HZ[1])
    if not np.any(band) or np.max(p[band]) <= 0:
        return None
    return float(60.0 * f[band][np.argmax(p[band])])


def safety_rate(x: np.ndarray, peaks: np.ndarray, fs: float, min_beats: int) -> float | None:
    """Higher of the pulse-count rate and the spectral rate; None if too few pulses (likely off-skin)."""
    if len(peaks) < min_beats:
        return None
    rates = [r for r in (count_rate(peaks, fs), spectral_rate(x, fs)) if r is not None]
    return max(rates) if rates else None
