"""Scoring for the public-data tests (Team 3 12.2)."""

from __future__ import annotations

import numpy as np


def align_delay(ref_t: np.ndarray, test_t: np.ndarray, min_delay_s: float = 0.0, max_delay_s: float = 0.6) -> float:
    """The pulse peak reaches the wrist after the R peak. Delay = most common lag in [min, max] (10 ms bins)."""
    ref_t, test_t = np.asarray(ref_t, float), np.asarray(test_t, float)
    if len(ref_t) == 0 or len(test_t) == 0:
        return 0.0
    lags = []
    for x in test_t:
        lo, hi = np.searchsorted(ref_t, [x - max_delay_s, x - min_delay_s])
        lags.extend((x - ref_t[lo:hi]).tolist())
    if not lags:
        return 0.0
    hist, edges = np.histogram(lags, bins=np.arange(min_delay_s, max_delay_s + 0.01, 0.01))
    k = int(np.argmax(hist))
    sel = [v for v in lags if edges[k] - 0.01 <= v <= edges[k + 1] + 0.01]
    return float(np.median(sel))


def match_beats(ref_t: np.ndarray, test_t: np.ndarray, tol_s: float = 0.15, delay_s: float | None = None) -> dict:
    """Greedy one-to-one matching within tol_s after removing the per-person delay."""
    ref_t, test_t = np.sort(np.asarray(ref_t, float)), np.sort(np.asarray(test_t, float))
    d = align_delay(ref_t, test_t) if delay_s is None else delay_s
    shifted = test_t - d
    i = j = tp = 0
    pairs = []
    while i < len(ref_t) and j < len(shifted):
        dt = shifted[j] - ref_t[i]
        if abs(dt) <= tol_s:
            pairs.append((i, j))
            tp += 1
            i += 1
            j += 1
        elif dt < 0:
            j += 1
        else:
            i += 1
    fp, fn = len(test_t) - tp, len(ref_t) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    ibi_err = None
    if len(pairs) > 2:
        pi = np.array(pairs)
        consecutive = np.where((np.diff(pi[:, 0]) == 1) & (np.diff(pi[:, 1]) == 1))[0]
        if len(consecutive):
            r = np.diff(ref_t[pi[:, 0]])[consecutive]
            t = np.diff(shifted[pi[:, 1]])[consecutive]
            ibi_err = float(np.mean(np.abs(r - t)) * 1000.0)
    return {"tp": tp, "fp": fp, "fn": fn, "f1": 100.0 * f1, "ibi_mae_ms": ibi_err, "delay_s": d,
            "n_ref": int(len(ref_t)), "n_test": int(len(test_t))}


def rmssd_ms(beat_t: np.ndarray) -> float | None:
    ibi = np.diff(np.asarray(beat_t, float)) * 1000.0
    ibi = ibi[(ibi >= 270) & (ibi <= 2000)]
    if len(ibi) < 10:
        return None
    return float(np.sqrt(np.mean(np.diff(ibi) ** 2)))


def hr_series(beat_t: np.ndarray, t_ends: np.ndarray, window_s: float = 60.0) -> np.ndarray:
    """Reference HR per window end from beat times (beats in window / duration covered)."""
    beat_t = np.asarray(beat_t, float)
    out = np.full(len(t_ends), np.nan)
    for k, t in enumerate(t_ends):
        b = beat_t[(beat_t > t - window_s) & (beat_t <= t)]
        if len(b) >= 5:
            ibi = np.diff(b)
            ibi = ibi[(ibi >= 0.27) & (ibi <= 2.0)]
            if len(ibi) >= 4:
                out[k] = 60.0 / float(np.median(ibi))
    return out


def rule_of_three(events: int, hours: float) -> float | None:
    """With zero events in N hours, the 95% upper bound on the rate is about 3/N per hour."""
    if hours <= 0:
        return None
    return 3.0 / hours if events == 0 else None


def poisson_upper_95(events: int, hours: float) -> float | None:
    """Exact one-sided 95% upper bound on an event rate per hour (Poisson). Zero events gives about 3/N."""
    if hours <= 0:
        return None
    from scipy.stats import chi2
    return float(chi2.ppf(0.95, 2 * (events + 1)) / 2.0 / hours)
