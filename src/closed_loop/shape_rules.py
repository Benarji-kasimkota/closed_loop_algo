"""Team 3's rise-slope and two-signal rules (Team 3 doc sections 14, 14.2, 14.3; Dec 31; starting values).

Both rules run only after the gate has opened and the two checks have passed. They can
only hold back a gentle offer (Level 1); the safety rules never see them.

**Rise-slope (section 14.2, which replaced the pass/fail rule of section 14).** Team 1 found
that about 18% of people with panic disorder report attacks that build slowly, so the
slope no longer blocks an offer by itself:

* Pre-level: the median heart rate of the good minutes in a 10-min stretch that ends 40 min
  before the held window (Team 3 14.2 fix, Dec 31; it was 15 min, which read ramps longer than
  about 15 min as fast). The gap must be at least the 40-min per-person cap. With fewer than
  6 good minutes the slope cannot be judged, and the moment takes the slow-rise path.
* Rise: the held window's median minus the pre-level. Rise time: from the first minute at
  20% of the rise to the first minute at 70%.
* Drift guard: if the 2 h that end where the pre-level starts sit more than 6 bpm above
  resting, the moment goes to the evening list, not a live offer. The window never contains
  the ramp. With fewer than 60 good minutes in it, the guard has no vote and does not block.
  With the 10-min held window, the whole look-back is about 3 h.
* Fast (rise time <= 10 min): the gate's normal rules.
* Late jump: if the last 3 min alone rise by half the total rise or more, it counts as fast.
* Slow (> 10 min): a live offer only if every good minute of the held window clears the
  gate's bpm floor by 5 bpm more; otherwise the evening list.
* Per person: after 3 days with a confirmed episode, the fast limit becomes 1.5 times the
  rise time of the slowest confirmed episode, capped at 40 min.
* Pilot logging: the rise time of every confirmed episode and near-miss is recorded, so the
  catch rate can be reported by onset type (fast, slow, no rise).

Team 3 section 14.5: the wearer's "built up within 10 minutes" answer is never used to
judge the slope; only heart rate is.

**Two-signal rule (section 14).**

* Part A (required when on): beat-interval and spectral heart rate agree (the shared test in
  dsp/pulse_quality.py) in at least 80% of the held minutes; otherwise the window is unknown
  and no offer goes out. A minute agrees when 5 of its 6 ten-second parts pass (section 14.3).
* Part B (EDA), a setting off / veto / require. Veto blocks an offer only when EDA is good
  and clearly flat; require blocks unless EDA is good and rising. Missing EDA never blocks.

Every number is in ``config.ShapeConfig``; both rules are off by default until the
public-data round (R1-R6, tools/run_lab_round.py) has been run.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import ShapeConfig

LIVE, EVENING, UNKNOWN = "live", "evening", "unknown"
FAST, SLOW, NO_RISE, NOT_JUDGED = "fast", "slow", "no_rise", "not_judged"


@dataclass
class Minute:
    t: float
    hr: float | None  # None when the minute's heart rate was not good
    agrees: bool | None = None
    eda: float | None = None
    scr: float | None = None


class MinuteLog:
    """One reading a minute, kept for about 3 hours."""

    def __init__(self, keep_s: float = 10800.0):
        self.keep_s = keep_s
        self.rows: deque = deque()
        self._last_min: int | None = None

    def push(self, f) -> bool:
        m = int(f.t_end // 60.0)
        if self._last_min == m:
            return False
        self._last_min = m
        good = f.hr_ok and f.hr is not None and f.signal_grade != "poor"
        self.rows.append(Minute(float(f.t_end), float(f.hr) if good else None, f.minute_agrees,
                                f.eda_tonic, f.eda_scr_per_min))
        while self.rows and self.rows[0].t < f.t_end - self.keep_s:
            self.rows.popleft()
        return True

    def add(self, t: float, hr: float | None, agrees: bool | None = None, eda: float | None = None,
            scr: float | None = None) -> None:
        self.rows.append(Minute(float(t), hr, agrees, eda, scr))


def _between(rows, t0: float, t1: float) -> list:
    return [r for r in rows if t0 < r.t <= t1]


@dataclass
class Slope:
    onset: str  # fast, slow, no_rise, not_judged
    action: str  # live or evening
    reason: str
    pre_level: float | None = None
    held_level: float | None = None
    rise_bpm: float | None = None
    rise_s: float | None = None
    late_jump: bool = False
    limit_s: float | None = None

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def _clears_margin(rows, held_t0: float, held_t1: float, resting_hr: float | None, gate_floor_bpm: float,
                   cfg: ShapeConfig) -> bool:
    """Every minute of the held window is good and clears the gate's bpm floor by slow_extra_bpm more."""
    if resting_hr is None:
        return False
    floor = resting_hr + gate_floor_bpm + cfg.slow_extra_bpm
    held_all = _between(rows, held_t0, held_t1)
    return bool(held_all) and all(r.hr is not None and r.hr >= floor for r in held_all)


def check_config(cfg: ShapeConfig) -> None:
    """Team 3 14.2: the pre-level gap must be at least the per-person cap, or a slow rise that the
    per-person limit still calls fast would start before the pre-level ends."""
    if cfg.rise_slope and cfg.pre_gap_s < cfg.personal_cap_s:
        raise ValueError(f"shape.pre_gap_s ({cfg.pre_gap_s:g} s) must be at least shape.personal_cap_s "
                         f"({cfg.personal_cap_s:g} s)")
    if cfg.no_pre_level not in ("slow_path", "evening", "allow"):
        raise ValueError(f"unknown shape.no_pre_level: {cfg.no_pre_level}")


def rise_slope(rows, held_t0: float, held_t1: float, resting_hr: float | None, gate_floor_bpm: float,
               cfg: ShapeConfig, limit_s: float | None = None) -> Slope:
    """The rise-slope rule on one-minute rows (Minute objects), for the held window (held_t0, held_t1]."""
    limit = cfg.fast_rise_s if limit_s is None else limit_s
    pre_t1 = held_t0 - cfg.pre_gap_s
    pre_t0 = pre_t1 - cfg.pre_len_s
    pre = [r.hr for r in _between(rows, pre_t0, pre_t1) if r.hr is not None]
    if resting_hr is not None:
        # Team 3 14.2 fix: the drift window ends where the pre-level starts, so it never holds the ramp
        drift_t1 = pre_t0 if cfg.drift_ends_at_pre_level else held_t0
        drift = [r.hr for r in _between(rows, drift_t1 - cfg.drift_s, drift_t1) if r.hr is not None]
        if len(drift) >= cfg.drift_min_good_minutes and float(np.mean(drift)) - resting_hr > cfg.drift_max_above_rest_bpm:
            return Slope(NOT_JUDGED, EVENING, f"drift guard: the 2 h before the pre-level sat {np.mean(drift) - resting_hr:.1f} "
                         f"bpm above resting (limit {cfg.drift_max_above_rest_bpm:g})", limit_s=limit)
    if len(pre) < cfg.pre_min_good_minutes:
        why = f"pre-level has {len(pre)} good minutes ({cfg.pre_min_good_minutes} needed)"
        if cfg.no_pre_level == "slow_path":
            ok = _clears_margin(rows, held_t0, held_t1, resting_hr, gate_floor_bpm, cfg)
            return Slope(NOT_JUDGED, LIVE if ok else EVENING,
                         why + (": clears the gate by the extra margin" if ok else ": slow-rise path, evening list"),
                         limit_s=limit)
        act = EVENING if cfg.no_pre_level == "evening" else LIVE
        return Slope(NOT_JUDGED, act, why, limit_s=limit)
    pre_level = float(np.median(pre))
    held = [r for r in _between(rows, held_t0, held_t1) if r.hr is not None]
    if not held:
        return Slope(NOT_JUDGED, EVENING, "no good minutes in the held window", pre_level=pre_level, limit_s=limit)
    held_level = float(np.median([r.hr for r in held]))
    rise = held_level - pre_level
    if rise <= 0:
        return Slope(NO_RISE, LIVE, "no rise over the pre-level: the gate's normal rules apply", pre_level, held_level,
                     rise, limit_s=limit)
    path = [r for r in _between(rows, pre_t1, held_t1) if r.hr is not None]
    lo, hi = pre_level + cfg.low_frac * rise, pre_level + cfg.high_frac * rise
    t_lo = next((r.t for r in path if r.hr >= lo), None)
    t_hi = None if t_lo is None else next((r.t for r in path if r.t >= t_lo and r.hr >= hi), None)
    rise_s = None if t_lo is None else (held_t1 - t_lo if t_hi is None else t_hi - t_lo)
    # late jump: the last few minutes alone carry half the rise or more
    last = held[-1].hr
    before = [r.hr for r in path if r.t <= held_t1 - cfg.late_jump_s]
    late = bool(before) and last - before[-1] >= cfg.late_jump_frac * rise - 1e-6  # tolerance: exactly half counts
    common = dict(pre_level=pre_level, held_level=held_level, rise_bpm=rise, rise_s=rise_s, late_jump=late, limit_s=limit)
    if late or (rise_s is not None and rise_s <= limit):
        why = "late jump: counted as fast" if late and not (rise_s is not None and rise_s <= limit) else \
              f"fast rise ({rise_s / 60.0:.0f} min, limit {limit / 60.0:.0f})"
        return Slope(FAST, LIVE, why, **common)
    if _clears_margin(rows, held_t0, held_t1, resting_hr, gate_floor_bpm, cfg):
        return Slope(SLOW, LIVE, f"slow rise, clears the gate by {cfg.slow_extra_bpm:g} bpm more for the whole window",
                     **common)
    return Slope(SLOW, EVENING, "slow rise without the extra margin: listed for the evening check", **common)


def part_a(rows, held_t0: float, held_t1: float, cfg: ShapeConfig) -> tuple[bool, float | None]:
    """(passed, share of held minutes that agree)."""
    held = _between(rows, held_t0, held_t1)
    if not held:
        return False, None
    share = sum(1 for r in held if r.agrees is True) / len(held)
    return share >= cfg.min_agree_share, share


def part_b(rows, held_t0: float, held_t1: float, cfg: ShapeConfig) -> tuple[bool, str]:
    """(blocks, why). Missing or poor EDA never blocks."""
    if cfg.eda_mode == "off":
        return False, "EDA rule off"
    held = _between(rows, held_t0, held_t1)
    have = [r for r in held if r.eda is not None]
    if not held or len(have) / len(held) < cfg.eda_min_good_share or len(have) < 2:
        return False, "EDA missing or poor: never blocks"
    change = have[-1].eda - have[0].eda
    scr = [r.scr for r in have if r.scr is not None]
    rate = float(np.mean(scr)) if scr else 0.0
    flat = abs(change) < cfg.eda_flat_tonic_us and rate < cfg.eda_flat_scr_per_min
    rising = change >= cfg.eda_rise_tonic_us or rate >= cfg.eda_rise_scr_per_min
    if cfg.eda_mode == "veto":
        return (True, "EDA good and clearly flat") if flat else (False, "EDA not flat")
    if cfg.eda_mode == "require":
        return (False, "EDA good and rising") if rising else (True, "EDA good but not rising")
    raise ValueError(f"unknown shape.eda_mode: {cfg.eda_mode}")


@dataclass
class ShapeRules:
    cfg: ShapeConfig
    log: MinuteLog = field(default_factory=MinuteLog)
    confirmed: list = field(default_factory=list)  # (day, rise_s) of confirmed episodes
    research_log: list = field(default_factory=list)  # pilot logging: every check, episode and near-miss

    def __post_init__(self):
        check_config(self.cfg)
        self.log.keep_s = self.cfg.keep_s

    @property
    def active(self) -> bool:
        c = self.cfg
        return c.rise_slope or c.two_signal or c.eda_mode != "off"

    def limit_s(self) -> float:
        c = self.cfg
        days = {d for d, _ in self.confirmed}
        known = [r for _, r in self.confirmed if r is not None]
        if len(days) < c.personal_after_days or not known:
            return c.fast_rise_s
        return float(min(c.personal_cap_s, c.personal_factor * max(known)))

    def profile(self, t1: float, held_s: float, resting_hr: float | None, gate_floor_bpm: float = 0.0) -> Slope:
        return rise_slope(self.log.rows, t1 - held_s, t1, resting_hr, gate_floor_bpm, self.cfg, self.limit_s())

    def note(self, kind: str, t: float, held_s: float, resting_hr: float | None, day: int | None = None) -> Slope:
        """Pilot logging: the rise time of a confirmed episode ("episode") or a near-miss ("near_miss")."""
        s = self.profile(t, held_s, resting_hr)
        self.research_log.append({"kind": kind, "t": t, **s.as_dict()})
        if kind == "episode" and day is not None:
            self.confirmed.append((day, s.rise_s))
        return s

    def check(self, now: float, held_s: float, resting_hr: float | None, gate_floor_bpm: float) -> dict:
        """After the gate opened and the two checks passed: live offer, evening list or unknown."""
        c = self.cfg
        t0 = now - held_s
        out: dict = {"action": LIVE, "reasons": []}
        if c.two_signal:
            ok, share = part_a(self.log.rows, t0, now, c)
            out["part_a_share"] = share
            if not ok:
                out["action"] = UNKNOWN
                out["reasons"].append("two-signal Part A: heart-rate estimates agree in "
                                      f"{0 if share is None else share:.0%} of held minutes ({c.min_agree_share:.0%} needed)")
        s = rise_slope(self.log.rows, t0, now, resting_hr, gate_floor_bpm, c, self.limit_s())
        out["slope"] = s.as_dict()
        if c.rise_slope and s.action == EVENING and out["action"] == LIVE:
            out["action"] = EVENING
            out["reasons"].append("rise-slope: " + s.reason)
        blocks, why = part_b(self.log.rows, t0, now, c)
        out["part_b"] = why
        if blocks and out["action"] == LIVE:
            out["action"] = EVENING
            out["reasons"].append("two-signal Part B: " + why)
        self.research_log.append({"kind": "check", "t": now, "action": out["action"], **s.as_dict()})
        return out


def inject_rise(quiet: list[float], t_start: float, ramp_min: int, amp_bpm: float, held_min: int,
                late_jump_min: int = 0) -> list[Minute]:
    """Team 3's R5: real quiet minutes with an injected rise. quiet is one heart rate a minute
    (None for a poor minute); the ramp ends where the held window starts, and the held window
    stays at the full rise. With late_jump_min > 0 the ramp reaches only half the rise, and the
    other half comes in the last late_jump_min minutes."""
    n = len(quiet)
    out = []
    ramp_end = n - held_min
    ramp_start = ramp_end - ramp_min
    for i, hr in enumerate(quiet):
        if hr is None:
            out.append(Minute(t_start + 60.0 * (i + 1), None, True))
            continue
        if i < ramp_start:
            add = 0.0
        elif late_jump_min and i >= n - late_jump_min:
            add = amp_bpm
        elif late_jump_min:
            add = 0.5 * amp_bpm * min(1.0, (i - ramp_start + 1) / max(1, ramp_min))
        else:
            add = amp_bpm * min(1.0, (i - ramp_start + 1) / max(1, ramp_min))
        out.append(Minute(t_start + 60.0 * (i + 1), hr + add, True))
    return out
