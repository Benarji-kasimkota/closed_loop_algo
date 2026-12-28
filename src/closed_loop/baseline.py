"""The wearer's own baseline (Team 3 6.2).

* Learn for about a month (the PI's central idea), but allow alerts after the
  first 7 days once each time-of-day bin has enough calm windows.
* Four 6-hour time-of-day bins, plus a separate sleep baseline.
* Robust statistics: median and MAD per feature and bin, so a few bad windows
  do not move the baseline. z = (value - median) / (1.4826 * MAD), signed so
  that higher always means more aroused.
* Only calm windows feed it: still, clean, no alert running, no "stressed"
  answer. A stressful month must not become the new normal (Team 3 failure #14).
* v0.2 (Team 3 11.2 and 12.3): after the first month the baseline is a
  rolling 28-day window refreshed each night. Once a week the last 7 days are
  drift-checked (drift.py) against the rest. A drifted week is held out, the
  wearer is asked one question, gentle offers pause, and the baseline is
  relearned from the next 7 days. Safety rules keep running throughout.
* Alerts need 7 days of usable data; gentle offers also need 7 usable nights
  (Alavi 2022: a median baseline matched the 3-month value after 7 nights in
  over 80% of people).
* Only windows whose signal grade is not poor can be calm (Team 2: a poor
  window is unknown, never calm).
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
    return f.motion == MotionClass.STILL and f.hr_ok and f.hrv_ok and f.signal_grade != "poor"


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
    frozen: bool = False  # True after setup: new windows go to `pending` until the nightly refresh
    days_seen: set = field(default_factory=set)  # day numbers with calm daytime data
    nights_seen: set = field(default_factory=set)  # day numbers with calm sleep data
    week_rows: dict = field(default_factory=lambda: defaultdict(list))  # merged since the last drift check
    last_drift_check: float | None = None
    pause_until: float = float("-inf")  # gentle offers paused while relearning after drift
    relearn: dict | None = None  # bin -> rows collected while relearning

    # ---- collection -------------------------------------------------------
    def add_calm(self, f: Features) -> bool:
        if not is_calm_candidate(f):
            return False
        if self.started_at is None:
            self.started_at = f.t_end
        row = {k: getattr(f, k) for k in SIGNED_FEATURES if getattr(f, k) is not None}
        b = bin_of(f, self.cfg)
        day = int(f.t_end // 86400.0)
        (self.nights_seen if b == SLEEP_BIN else self.days_seen).add(day)
        if self.relearn is not None:
            self.relearn.setdefault(b, []).append((f.t_end, row))
            return True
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

    def offers_allowed(self, now: float) -> bool:
        """Gentle offers (Level 1) need 7 usable days and 7 usable nights, and stop while relearning."""
        return (len(self.days_seen) >= self.cfg.min_days_before_alerts and len(self.nights_seen) >= self.cfg.min_nights_before_alerts
                and now >= self.pause_until)

    def drop_rows_after(self, t0: float) -> int:
        """Remove calm rows newer than t0 (they preceded a flagged episode). Returns how many."""
        n = 0
        for store in (self.rows, self.pending, self.week_rows) + ((self.relearn,) if self.relearn is not None else ()):
            for b in list(store):
                keep = [r for r in store[b] if r[0] < t0]
                n += len(store[b]) - len(keep)
                store[b] = keep
        for b in list(self.rows):
            self._refit_bin(b)
        return n

    def drop_day(self, day: int) -> None:
        """The wearer marked a day as ill: its rows leave the baseline."""
        lo, hi = day * 86400.0, (day + 1) * 86400.0
        for store in (self.rows, self.pending, self.week_rows) + ((self.relearn,) if self.relearn is not None else ()):
            for b in list(store):
                store[b] = [r for r in store[b] if not (lo <= r[0] < hi)]
        for b in list(self.rows):
            self._refit_bin(b)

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

    # ---- nightly refresh and weekly drift check ----------------------------
    def add_drift_sample(self, f: Features) -> bool:
        """A still, clean window that the detector rated as raised (Level 1), not an episode.

        It never enters the baseline itself. It goes to the weekly drift check, so that a
        lasting change (which keeps every window raised) can still be seen, and while
        relearning it counts toward the new baseline. Developer choice, needs Team 3 review:
        without it a lasting shift keeps Level 1 on and the baseline never sees new data.
        """
        if not self.frozen or not is_calm_candidate(f):
            return False
        row = {k: getattr(f, k) for k in SIGNED_FEATURES if getattr(f, k) is not None}
        b = bin_of(f, self.cfg)
        if self.relearn is not None:
            self.relearn.setdefault(b, []).append((f.t_end, row))
        else:
            self.week_rows[b].append((f.t_end, row))
        return True

    def freeze(self, now: float) -> None:
        self.frozen = True
        self.last_update = now
        self.last_drift_check = now

    def due_for_update(self, now: float) -> bool:
        return self.frozen and self.last_update is not None and (now - self.last_update) >= self.cfg.refresh_every_days * 86400.0 - 1e-6

    def refresh(self, now: float, drift_test) -> dict:
        """Nightly: merge new calm windows into the rolling 28 days. Weekly: drift check.

        Returns a report per bin; report[b]["drifted"] is True when that bin's last week
        was held out.
        """
        report: dict = {}
        keep_after = now - self.cfg.target_days * 86400.0
        if self.relearn is not None:
            if now >= self.pause_until:
                # Relearn: the new 7 days become the baseline (Team 3 12.3).
                for b, r in self.relearn.items():
                    if len(r) >= self.cfg.min_windows_per_bin:
                        self.rows[b] = list(r)  # bins with too little new data keep their old rows
                self.relearn = None
                self.week_rows = defaultdict(list)
                self.last_drift_check = now
                for b in list(self.rows):
                    self._refit_bin(b)
                report["relearned"] = True
            self.last_update = now
            self.pending = defaultdict(list)
            return report
        for b, new_rows in self.pending.items():
            self.rows[b] = [r for r in self.rows.get(b, []) if r[0] >= keep_after] + new_rows
            self.week_rows[b] += new_rows
            self._refit_bin(b)
        self.pending = defaultdict(list)
        self.last_update = now
        if self.last_drift_check is not None and now - self.last_drift_check >= self.cfg.update_every_days * 86400.0 - 1e-6:
            any_drift = False
            for b, week in self.week_rows.items():
                week_t = {r[0] for r in week}
                older = [r for r in self.rows.get(b, []) if r[0] not in week_t]
                drifted, p = False, None
                if len(older) >= 10 and len(week) >= 10:
                    X, Y = _matrix(older), _matrix(week)
                    if X is not None and Y is not None:
                        p = drift_test(X, Y).p_value
                        drifted = p < self.cfg.drift_alpha
                report[b] = {"drifted": drifted, "p_value": p, "n_new": len(week)}
                if drifted:
                    any_drift = True
                    self.rows[b] = older
                    self._refit_bin(b)
            self.week_rows = defaultdict(list)
            self.last_drift_check = now
            if any_drift:
                self.pause_until = now + self.cfg.drift_pause_days * 86400.0
                self.relearn = {}
        return report

    # v0.1 name, kept for callers
    def weekly_update(self, now: float, drift_test) -> dict:
        return self.refresh(now, drift_test)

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
