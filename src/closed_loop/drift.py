"""Weekly baseline drift check, after the kernel landmarks test of Karahan,
Riaz and Brockmeier (2021, NeurIPS DistShift workshop).

Idea (as Team 3 6.2 reads the abstract and poster): take each pooled window in
turn as a landmark, map both samples to their kernel similarity with that
landmark (a 1-D projection), measure how differently the two 1-D samples sit
(we use the 1-D Wasserstein distance, as in a sliced kernel Wasserstein test),
and keep the largest gap over landmarks. Sorting dominates, so the cost is
O(n log n) per landmark. The winning landmark points to the kind of window
that changed.

This is our reconstruction, not the authors' code. Things we chose ourselves
because the material we read does not say:
  * the p-value comes from a permutation test,
  * the kernel is Gaussian with the median-distance bandwidth on z-scored data,
  * landmarks are subsampled to at most `max_landmarks`.

Team 3: the test was tried only on image data, its authors call the results
preliminary, and it must be checked on PPG-DaLiA or Hongn 2025 data before
the lab relies on it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import wasserstein_distance


@dataclass
class DriftResult:
    statistic: float
    p_value: float
    landmark_index: int  # row index into np.vstack([X, Y])


def _standardise(Z: np.ndarray) -> np.ndarray:
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    return (Z - Z.mean(axis=0)) / sd


def _statistic(Z: np.ndarray, n_x: int, landmarks: np.ndarray, gamma: float) -> tuple[float, int]:
    best, best_i = -1.0, 0
    for i in landmarks:
        k = np.exp(-gamma * np.sum((Z - Z[i]) ** 2, axis=1))
        d = wasserstein_distance(k[:n_x], k[n_x:])
        if d > best:
            best, best_i = d, int(i)
    return best, best_i


def kernel_landmarks_test(
    X: np.ndarray,
    Y: np.ndarray,
    n_permutations: int = 200,
    max_landmarks: int = 64,
    seed: int = 0,
) -> DriftResult:
    rng = np.random.default_rng(seed)
    X = np.atleast_2d(np.asarray(X, dtype=float))
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    Z = _standardise(np.vstack([X, Y]))
    n, n_x = len(Z), len(X)
    sq = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=2) if n <= 600 else None
    med = np.median(sq[np.triu_indices(n, 1)]) if sq is not None else float(Z.shape[1]) * 2.0
    gamma = 1.0 / max(med, 1e-6)
    landmarks = rng.choice(n, size=min(n, max_landmarks), replace=False)

    stat, idx = _statistic(Z, n_x, landmarks, gamma)
    count = 0
    for _ in range(n_permutations):
        perm = rng.permutation(n)
        s, _ = _statistic(Z[perm], n_x, landmarks, gamma)
        if s >= stat:
            count += 1
    p = (count + 1) / (n_permutations + 1)
    return DriftResult(stat, p, idx)
