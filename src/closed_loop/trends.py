"""Slow, long-term trends: weekly notes, never alerts (Team 3 12.3).

* Resting heart rate: compare the current 28-day median of still, awake rest
  windows with a fixed reference from the first month. A rise of 3 bpm or
  more held for 2 weekly checks gives a weekly note, not an alert. (Alavi
  2022: with a daily 3 bpm rule healthy people still got about 1.1-1.3 alert
  days per 3 weeks, so 3 bpm is used only for the weekly note.)
* HRV: lnRMSSD as a 7-day rolling average of nightly values, valid only with
  at least 3 good nights in 7, compared with a 60-day typical value. A change
  counts only beyond 0.5 x the person's own 60-day coefficient of variation
  (Australian Institute of Sport guide, citing Plews et al.). Reported as a
  change in either direction (Team 1 Phase B day 2: no fixed HRV direction).

None of these studies looked at people with panic disorder (Team 3 gap).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .config import BaselineConfig
from .records import Features, MotionClass

DAY = 86400.0


@dataclass
class Trends:
    cfg: BaselineConfig
    started_at: float | None = None
    rest_hr: list = field(default_factory=list)  # (t, hr) still, awake, calm
    night_lnrmssd: dict = field(default_factory=lambda: defaultdict(list))  # day -> values
    reference_hr: float | None = None
    rise_weeks: int = 0
    last_week: int = -1

    def add(self, f: Features) -> None:
        if f.motion != MotionClass.STILL or not f.hr_ok or f.hr is None:
            return
        if self.started_at is None:
            self.started_at = f.t_end
        if f.asleep:
            if f.ln_rmssd is not None and f.hrv_ok:
                self.night_lnrmssd[int(f.t_end // DAY)].append(f.ln_rmssd)
        else:
            self.rest_hr.append((f.t_end, f.hr))
        horizon = f.t_end - max(self.cfg.target_days, self.cfg.hrv_typical_days) * DAY
        if self.rest_hr and self.rest_hr[0][0] < horizon and self.reference_hr is not None:
            self.rest_hr = [r for r in self.rest_hr if r[0] >= horizon]
        for d in [d for d in self.night_lnrmssd if d * DAY < f.t_end - self.cfg.hrv_typical_days * DAY]:
            del self.night_lnrmssd[d]

    def weekly(self, now: float) -> list[str]:
        """Return note ids due this week ("slow_hr_rise", "hrv_change")."""
        if self.started_at is None:
            return []
        week = int((now - self.started_at) // (7 * DAY))
        if week <= self.last_week:
            return []
        self.last_week = week
        notes: list[str] = []
        c = self.cfg
        if self.reference_hr is None and now - self.started_at >= c.reference_days * DAY:
            vals = [h for t, h in self.rest_hr if t < self.started_at + c.reference_days * DAY]
            if vals:
                self.reference_hr = float(np.median(vals))
        if self.reference_hr is not None:
            cur = [h for t, h in self.rest_hr if t >= now - c.target_days * DAY]
            if cur and float(np.median(cur)) - self.reference_hr >= c.slow_rise_bpm:
                self.rise_weeks += 1
            else:
                self.rise_weeks = 0
            if self.rise_weeks == c.slow_rise_weeks:
                notes.append("slow_hr_rise")
        nightly = {d: float(np.mean(v)) for d, v in self.night_lnrmssd.items() if v}
        today = int(now // DAY)
        last7 = [v for d, v in nightly.items() if today - c.hrv_avg_days < d <= today]
        typical = [v for d, v in nightly.items() if today - c.hrv_typical_days < d <= today]
        if len(last7) >= c.hrv_min_good_nights and len(typical) >= 2 * c.hrv_avg_days:
            mean60 = float(np.mean(typical))
            cv = float(np.std(typical) / mean60) if mean60 else 0.0
            if abs(float(np.mean(last7)) - mean60) > c.hrv_change_cv_mult * cv * abs(mean60):
                notes.append("hrv_change")
        return notes
