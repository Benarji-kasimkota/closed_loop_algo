"""Zero-phase filters (Team 3 6.1: bandpass applied zero-phase on each buffered window)."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt


def bandpass(x: np.ndarray, fs: float, low_hz: float, high_hz: float, order: int = 2) -> np.ndarray:
    """Butterworth bandpass, run forwards and backwards so peaks do not shift in time."""
    nyq = fs / 2.0
    high = min(high_hz, 0.99 * nyq)
    sos = butter(order, [low_hz / nyq, high / nyq], btype="band", output="sos")
    padlen = min(len(x) - 1, 3 * (2 * len(sos) + 1))
    return sosfiltfilt(sos, np.asarray(x, dtype=float), padlen=padlen)


def lowpass(x: np.ndarray, fs: float, cutoff_hz: float, order: int = 2) -> np.ndarray:
    nyq = fs / 2.0
    sos = butter(order, min(cutoff_hz / nyq, 0.99), btype="low", output="sos")
    padlen = min(len(x) - 1, 3 * (2 * len(sos) + 1))
    return sosfiltfilt(sos, np.asarray(x, dtype=float), padlen=padlen)


def moving_average(x: np.ndarray, n: int) -> np.ndarray:
    """Centred moving average of n samples (n >= 1)."""
    n = max(int(n), 1)
    kernel = np.ones(n) / n
    return np.convolve(x, kernel, mode="same")
