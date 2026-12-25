"""Motion gate (Team 3 6.1) and rhythmic-motion check (Team 3 section 7).

The accelerometer is used to refuse to judge stress when the wrist moves too
much. Per 5 s epoch we take the SD of acceleration magnitude; the window takes
the class of its worst epoch, so one burst of movement is enough to gate it.
"""

from __future__ import annotations

import numpy as np

from ..config import SignalConfig
from ..records import MotionClass


def magnitude(acc: np.ndarray) -> np.ndarray:
    acc = np.asarray(acc, dtype=float)
    if acc.ndim == 1:
        return np.abs(acc)
    return np.sqrt(np.sum(acc**2, axis=1))


def epoch_sds(acc: np.ndarray, fs: float, epoch_s: float) -> np.ndarray:
    mag = magnitude(acc)
    n = max(int(round(epoch_s * fs)), 1)
    k = len(mag) // n
    if k == 0:
        return np.array([float(np.std(mag))]) if len(mag) else np.array([0.0])
    return np.std(mag[: k * n].reshape(k, n), axis=1)


def classify(acc: np.ndarray, cfg: SignalConfig) -> tuple[MotionClass, float]:
    sds = epoch_sds(acc, cfg.acc_fs, cfg.motion_epoch_s)
    worst = float(np.max(sds))
    if worst >= cfg.motion_active_sd_g:
        return MotionClass.ACTIVE, worst
    if worst >= cfg.motion_still_sd_g:
        return MotionClass.LIGHT, worst
    return MotionClass.STILL, worst


def is_rhythmic(acc: np.ndarray, cfg: SignalConfig) -> bool:
    """True when acceleration repeats at a stride-like rate (walking, running, cycling arm swing).

    A cheap stand-in for Team 3's 'stride atoms firing at 2.5 Hz'. Non-rhythmic
    gestures (reaching for a cup) return False and need an activity classifier.
    """
    mag = magnitude(acc)
    mag = mag - np.mean(mag)
    if np.std(mag) < cfg.motion_still_sd_g:
        return False
    ac = np.correlate(mag, mag, mode="full")[len(mag) - 1 :]
    if ac[0] <= 0:
        return False
    ac = ac / ac[0]
    lo = int(cfg.acc_fs / cfg.rhythmic_band_hz[1])
    hi = int(cfg.acc_fs / cfg.rhythmic_band_hz[0])
    hi = min(hi, len(ac) - 1)
    if hi <= lo:
        return False
    return bool(np.max(ac[lo : hi + 1]) >= cfg.rhythmic_min_autocorr)
