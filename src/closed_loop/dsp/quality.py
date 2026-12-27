"""Beat and window quality rules (Team 3 6.1) and the irregular-beat count (Team 3 6.7).

A beat is accepted when
  1. its interval is 300-2000 ms,
  2. it differs from the median of its neighbours by under 20%,
  3. its pulse shape correlates with the wearer's template at 0.9 or more
     (only when a template exists).
Rejected intervals are dropped, not interpolated, for RMSSD.

Team 3 6.7: on a still, clean wrist, beats that fail only rule 2 (timing) while
their shape is fine may be an irregular rhythm rather than motion, so they are
counted separately instead of being silently discarded.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import QualityConfig


@dataclass
class BeatQuality:
    ibis_ms: np.ndarray  # all intervals
    accepted: np.ndarray  # bool per interval
    timing_only_reject: np.ndarray  # bool: failed neighbour rule only

    @property
    def accepted_frac(self) -> float:
        return float(np.mean(self.accepted)) if len(self.accepted) else 0.0

    @property
    def irregular_frac(self) -> float:
        return float(np.mean(self.timing_only_reject)) if len(self.timing_only_reject) else 0.0

    def clean_ibis(self) -> np.ndarray:
        return self.ibis_ms[self.accepted]

    def successive_pairs(self) -> np.ndarray:
        """Successive differences only between two accepted, adjacent intervals."""
        ok = self.accepted[:-1] & self.accepted[1:]
        d = np.diff(self.ibis_ms)
        return d[ok]


def assess(beat_times_s: np.ndarray, cfg: QualityConfig, shape_corr: np.ndarray | None = None) -> BeatQuality:
    ibis = np.diff(np.asarray(beat_times_s, dtype=float)) * 1000.0
    n = len(ibis)
    if n == 0:
        e = np.array([], dtype=bool)
        return BeatQuality(ibis, e, e)
    in_range = (ibis >= cfg.ibi_min_ms) & (ibis <= cfg.ibi_max_ms)

    half = cfg.neighbour_count // 2 + 1
    neighbour_ok = np.ones(n, dtype=bool)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        neigh = np.concatenate([ibis[lo:i], ibis[i + 1 : hi]])
        neigh = neigh[(neigh >= cfg.ibi_min_ms) & (neigh <= cfg.ibi_max_ms)]
        if len(neigh) >= 2:
            med = np.median(neigh)
            neighbour_ok[i] = abs(ibis[i] - med) <= cfg.neighbour_max_dev * med

    if shape_corr is not None and len(shape_corr) == n:
        shape_ok = np.asarray(shape_corr) >= cfg.template_min_corr
    else:
        shape_ok = np.ones(n, dtype=bool)

    accepted = in_range & neighbour_ok & shape_ok
    timing_only = in_range & shape_ok & ~neighbour_ok
    return BeatQuality(ibis, accepted, timing_only)
