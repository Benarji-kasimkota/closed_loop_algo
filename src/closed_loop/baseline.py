"""The wearer's own baseline (Team 3 6.2).

* Learn for about a month (the PI's central idea), but allow alerts after the
  first 7 days once each time-of-day bin has enough calm windows.
* Four 6-hour time-of-day bins, plus a separate sleep baseline.
* Robust statistics: median and MAD per feature and bin, so a few bad windows
  do not move the baseline. z = (value - median) / (1.4826 * MAD), signed so
  that higher always means more aroused.
* Only calm windows feed it: still, clean, no alert running, no "stressed"
  answer. A stressful month must not become the new normal (Team 3 failure #14).
* Weekly refresh, gated by a drift check (drift.py). A drifted week is held
  out and the wearer is asked one question; safety rules keep running.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .config import BaselineConfig
from .records import Features, MotionClass

# +1: higher value = more aroused. -1: lower value = more aroused.
SIGNED_FEATURES: dict[str, int] = {
    "hr": +1,
    "ln_rmssd": -1,
    "breathing_rate": +1,
    "eda_tonic": +1,
    "eda_scr_per_min": +1,
    "skin_temp_c": +1,  # context only (heat), not part of the stress score
}
DRIFT_FEATURES = ("hr", "ln_rmssd", "eda_tonic")
SLEEP_BIN = "sleep"


def bin_of(f: Features, cfg: BaselineConfig):
    if f.asleep and cfg.separate_sleep:
        return SLEEP_BIN
    width = 24.0 / cfg.n_time_of_day_bins
    return int((f.hour_of_day % 24.0) // width)


def is_calm_candidate(f: Features) -> bool:
    return f.motion == MotionClass.STILL and f.hr_ok and f.hrv_ok


@dataclass
class Stat:
    median: float
    mad: float
    n: int


@dataclass
class Baseline:
    cfg: BaselineConfig
    started_at: float | None = None
    rows: dict = field(default_factory=lambda: defaultdict(list))  # bin -> list[(t, dict)]
    pending: dict = field(default_factory=lambda: defaultdict(list))  # since last weekly update
    stats: dict = field(default_factory=dict)  # bin -> feature -> Stat
    last_update: float | None = None
    frozen: bool = False  # True after setup: new windows go to `pending` until the weekly check

    # ---- collection -------------------------------------------------------
    def add_calm(self, f: Features) -> bool:
        if not is_calm_candidate(f):
            return False
        if self.started_at is None:
            self.started_at = f.t_end
        row = {k: getattr(f, k) for k in SIGNED_FEATURES if getattr(f, k) is not None}
        b = bin_of(f, self.cfg)
        (self.pending if self.frozen else self.rows)[b].append((f.t_end, row))
        if not self.frozen:
            self._refit_bin(b)
        return True

    def _refit_bin(self, b) -> None:
        cols = defaultdict(list)
        for _, row in self.rows[b]:
            for k, v in row.items():
                cols[k].append(v)
        self.stats[b] = {}
        for k, vals in cols.items():
            arr = np.asarray(vals, dtype=float)
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med)))
            self.stats[b][k] = Stat(med, mad, len(arr))

    # ---- readiness --------------------------------------------------------
    def days_collected(self, now: float) -> float:
        return 0.0 if self.started_at is None else (now - self.started_at) / 86400.0

    def bin_ready(self, b) -> bool:
        st = self.stats.get(b, {})
        return "hr" in st and st["hr"].n >= self.cfg.min_windows_per_bin

    def ready(self, now: float, f: Features) -> bool:
        return self.days_collected(now) >= self.cfg.min_days_before_alerts and self.bin_ready(bin_of(f, self.cfg))

    def setup_complete(self, now: float) -> bool:
        return self.days_collected(now) >= self.cfg.target_days

    # ---- scoring ----------------------------------------------------------
    def stat(self, feature: str, f: Features) -> Stat | None:
        return self.stats.get(bin_of(f, self.cfg), {}).get(feature)

    def z(self, feature: str, value: float | None, f: Features) -> float | None:
        if value is None or feature not in SIGNED_FEATURES:
            return None
        st = self.stat(feature, f)
        if st is None or st.n < self.cfg.min_windows_per_bin:
            return None
        # floor the spread so a very steady feature cannot give huge z values
        scale = max(self.cfg.mad_to_sd * st.mad, 0.01 * abs(st.median), 1e-3)
        return SIGNED_FEATURES[feature] * (value - st.median) / scale

    def median(self, feature: str, f: Features) -> float | None:
        st = self.stat(feature, f)
        return None if st is None else st.median

    # ---- weekly update ----------------------------------------------------
    def freeze(self, now: float) -> None:
        self.frozen = True
        self.last_update = now

    def due_for_update(self, now: float) -> bool:
        return self.frozen and self.last_update is not None and (now - self.last_update) >= self.cfg.update_every_days * 86400.0

    def weekly_update(self, now: float, drift_test) -> dict:
        """Merge last week's calm windows unless they drifted. Returns a report per bin."""
        report = {}
        for b, new_rows in list(self.pending.items()):
            old_rows = self.rows.get(b, [])
            drifted, p = False, None
            if len(old_rows) >= 10 and len(new_rows) >= 10:
                X = _matrix(old_rows)
                Y = _matrix(new_rows)
                if X is not None and Y is not None:
                    res = drift_test(X, Y)
                    p = res.p_value
                    drifted = p < self.cfg.drift_alpha
            report[b] = {"drifted": drifted, "p_value": p, "n_new": len(new_rows)}
            if not drifted:
                keep_after = now - self.cfg.target_days * 86400.0
                self.rows[b] = [r for r in old_rows if r[0] >= keep_after] + new_rows
                self._refit_bin(b)
        self.pending = defaultdict(list)
        self.last_update = now
        return report

    def rebaseline(self, now: float) -> None:
        """Wearer confirmed a lasting change (new medicine, job, season...): start a short fresh baseline."""
        self.rows = defaultdict(list)
        self.pending = defaultdict(list)
        self.stats = {}
        self.frozen = False
        self.started_at = now - (self.cfg.min_days_before_alerts - self.cfg.rebaseline_days) * 86400.0


def _matrix(rows) -> np.ndarray | None:
    data = [[row.get(k) for k in DRIFT_FEATURES] for _, row in rows]
    arr = np.asarray(data, dtype=float)
    keep = ~np.all(np.isnan(arr), axis=0)
    arr = arr[:, keep]
    arr = arr[~np.any(np.isnan(arr), axis=1)]
    return arr if arr.shape[0] >= 10 and arr.shape[1] >= 1 else None
