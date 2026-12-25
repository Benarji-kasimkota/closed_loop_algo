"""Skin conductance (EDA) features.

Team 2: EDA is the practical version of the PI's "conductors around the wrist".
Skin conductance rises within seconds as sweat fills the ducts, which captures
sweat-gland arousal cheaply and in real time, though it cannot tell sodium from
potassium. The best WESAD results needed EDA as well as HR (Vos 2023, via
Team 3). Limits: the wrist is a weak EDA site (about 29% of the forehead
signal, Khan 2024), heat, exercise and excitement also raise it, and wrist
electrodes may need about 30 minutes to settle (Tronstad 2022).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from .filters import lowpass


def features(eda_us: np.ndarray, fs: float, scr_min_us: float) -> tuple[float, float]:
    """Return (tonic level in uS, skin conductance responses per minute)."""
    x = np.asarray(eda_us, dtype=float)
    if len(x) < int(4 * fs):
        return float(np.median(x)) if len(x) else float("nan"), 0.0
    smooth = lowpass(x, fs, cutoff_hz=min(1.0, 0.45 * fs))
    tonic = float(np.median(smooth))
    peaks, _ = find_peaks(smooth, prominence=scr_min_us, distance=max(int(fs), 1))
    minutes = len(x) / fs / 60.0
    return tonic, float(len(peaks) / minutes) if minutes > 0 else 0.0
