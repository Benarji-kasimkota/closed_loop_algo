"""Breathing rate estimated from PPG beats.

Why it is here: Team 1 Day 1 found that HF HRV can rise, not fall, in people
who panic (Seier 1997) and that over-breathing cuts vagal tone (George 1989),
so HRV should be read alongside breathing rate. Meuret 2011 saw the clearest
pre-attack changes in breathing.

How: breathing modulates both beat timing (respiratory sinus arrhythmia, RSA)
and beat amplitude (respiratory-induced intensity variation, RIIV). We resample
both beat series to 4 Hz and take the strongest shared spectral peak in
0.1-0.5 Hz (6-30 breaths per minute).

Caution (Team 3 failure #16, Charlton et al. 2017): PPG breathing estimates are
promising but not widely validated and motion corrupts them. Use only at rest,
only as an extra feature, never alone.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch

RESAMPLE_HZ = 4.0
BAND_HZ = (0.1, 0.5)


def _resample(times: np.ndarray, values: np.ndarray, fs: float) -> np.ndarray:
    grid = np.arange(times[0], times[-1], 1.0 / fs)
    return np.interp(grid, times, values)


def breathing_rate(beat_times_s: np.ndarray, beat_amplitudes: np.ndarray, accepted: np.ndarray) -> float | None:
    """Breaths per minute, or None when there are too few clean beats (< ~30 s)."""
    t = np.asarray(beat_times_s, dtype=float)
    if len(t) < 20 or (t[-1] - t[0]) < 30:
        return None
    ibi = np.diff(t)
    tm = t[1:]
    amp = np.asarray(beat_amplitudes, dtype=float)[1:]
    ok = np.asarray(accepted, dtype=bool)
    if ok.sum() < 15:
        return None
    tm, ibi, amp = tm[ok], ibi[ok], amp[ok]

    spectra = []
    for series in (ibi, amp):
        y = _resample(tm, series, RESAMPLE_HZ)
        y = y - np.mean(y)
        if np.std(y) == 0 or len(y) < 32:
            continue
        f, p = welch(y, fs=RESAMPLE_HZ, nperseg=min(len(y), 128))
        band = (f >= BAND_HZ[0]) & (f <= BAND_HZ[1])
        if not np.any(band) or p[band].sum() == 0:
            continue
        spectra.append((f[band], p[band] / p[band].sum()))
    if not spectra:
        return None
    f = spectra[0][0]
    total = np.sum([np.interp(f, fs_, ps) for fs_, ps in spectra], axis=0)
    return float(f[int(np.argmax(total))] * 60.0)
