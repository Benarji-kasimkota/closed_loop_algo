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
* Rise: the held window's median minus the pre-level. Rise time: from the last minute at or
  below 20% of the rise (before the 70% minute) to the first minute at 70% (Team 3 15.1 M1,
  Jan 1: the first minute above 20% let one noisy early minute make a fast rise read slow).
  If no minute reaches 70% before the held window ends, the rise is slow.
* Plateau (Team 3 15.2, Jan 1): a rise under 5 bpm takes the slow-rise path and is logged as
  "plateau". Heart rate that stepped up 1 to 2.5 h earlier and stayed up leaves the pre-level
  already high, so the rise reads near 0; before this it got a live offer.
* Drift guard: if the median of the 2 h that end where the pre-level starts sits more than
  6 bpm above resting (the median, so one burst cannot trip it; Team 3 M2), the moment goes to the evening list, not a live offer. The window never contains
  the ramp. With fewer than 60 good minutes in it, the guard has no vote and does not block.
  With the 10-min held window, the whole look-back is about 3 h.
* Fast (rise time <= 10 min): the gate's normal rules.
* Late jump: if the median of the last 2 min is at least half the total rise above the median
  of the 2 min ending 3 min earlier, it counts as fast (Team 3 M5: one minute against one
  minute let a single noisy minute turn a slow rise into a live offer).
* Slow (> 10 min): a live offer only if every good minute of the held window clears the
  gate's bpm floor by 5 bpm more; otherwise the evening list.
* Per person: after confirmed episodes on 3 different days, the fast limit becomes 1.5 times
  the rise time of the slowest confirmed episode, capped at 40 min. It only widens: it is never
  below the default 10 min (Team 3 15.2). An episode the drift guard held is "confirmed, onset
  unclear": logged, but it never widens the limit (Team 3 15.5).
* Pilot logging: the rise time of every confirmed episode and near-miss is recorded, so the
  catch rate can be reported by onset type (fast, slow, no rise).

Team 3 section 14.5: the wearer's "built up within 10 minutes" answer is never used to
judge the slope; only heart rate is.

**Two-signal rule (section 14).**

* Part A (required when on): beat-interval and spectral heart rate agree (the shared test in
  dsp/pulse_quality.py) in at least 80% of the held window's minutes (8 of 10); a missing
  minute counts as not agreeing (Team 3 M3); otherwise the window is unknown and no offer
  goes out. A minute agrees when 5 of its 6 ten-second parts pass (section 14.3).
* Part B (EDA), a setting off / veto / require, comparing the held window H with the
  pre-level stretch P (Team 3 M4, Jan 1, following section 14). Veto blocks an offer only
  when EDA is good in both and, over H, the level is not above P (a change of 0 or less, so a
  falling level vetoes too) and there are no skin-conductance responses. Require blocks unless
  EDA is good and the level is up at least 10% on P or the response rate is above P's. Good
  EDA means a level above 0.05 uS, no flat or clipped stretch, and still minutes. Missing or
  poor EDA never blocks.

Every number is in ``config.ShapeConfig``; both rules are off by default until the
public-data round (R1-R6, tools/run_lab_round.py) has been run.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import ShapeConfig

LIVE, EVENING, UNKNOWN = "live", "evening", "unknown"
FAST, SLOW, NO_RISE, NOT_JUDGED, PLATEAU = "fast", "slow", "no_rise", "not_judged", "plateau"


@dataclass
class Minute:
    t: float
    hr: float | None  # None when the minute's heart rate was not good
    agrees: bool | None = None
    eda: float | None = None
    scr: float | None = None
    still: bool | None = None  # no movement this minute (Part B quality, Team 3 M4)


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
                                f.eda_tonic, f.eda_scr_per_min, getattr(f.motion, "value", f.motion) == "still"))
        while self.rows and self.rows[0].t < f.t_end - self.keep_s:
            self.rows.popleft()
        return True

    def add(self, t: float, hr: float | None, agrees: bool | None = None, eda: float | None = None,
            scr: float | None = None, still: bool | None = True) -> None:
        self.rows.append(Minute(float(t), hr, agrees, eda, scr, still))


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
    drift_held: bool = False  # Team 3 15.5: an episode held here is "confirmed, onset unclear"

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


def _running_median(rows, span_s: float) -> list[tuple[float, float]]:
    """(t, median of the good minutes within span_s centred on t) for each good minute."""
    half = span_s / 2.0
    ts = np.array([r.t for r in rows], dtype=float)
    hs = np.array([r.hr for r in rows], dtype=float)
    out = []
    for i, t in enumerate(ts):
        m = (ts >= t - half) & (ts <= t + half)
        out.append((float(t), float(np.median(hs[m]))))
    return out


def check_config(cfg: ShapeConfig) -> None:
    """Team 3 14.2: the pre-level gap must be at least the per-person cap, or a slow rise that the
    per-person limit still calls fast would start before the pre-level ends."""
    if cfg.rise_slope and cfg.pre_gap_s < cfg.personal_cap_s:
        raise ValueError(f"shape.pre_gap_s ({cfg.pre_gap_s:g} s) must be at least shape.personal_cap_s "
                         f"({cfg.personal_cap_s:g} s)")
    if cfg.t20_rule not in ("median", "last_below", "first_above"):
        raise ValueError(f"unknown shape.t20_rule: {cfg.t20_rule}")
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
        level = 0.0 if not drift else float(np.median(drift) if cfg.drift_stat == "median" else np.mean(drift))
        if len(drift) >= cfg.drift_min_good_minutes and level - resting_hr > cfg.drift_max_above_rest_bpm:
            return Slope(NOT_JUDGED, EVENING, f"drift guard: the 2 h before the pre-level sat {level - resting_hr:.1f} "
                         f"bpm above resting (limit {cfg.drift_max_above_rest_bpm:g})", limit_s=limit, drift_held=True)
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
    if rise < cfg.plateau_rise_bpm:
        # Team 3 15.2: a plateau takes the slow-rise path (extra margin or evening list)
        ok = _clears_margin(rows, held_t0, held_t1, resting_hr, gate_floor_bpm, cfg)
        return Slope(PLATEAU, LIVE if ok else EVENING,
                     f"plateau: rise {rise:.1f} bpm over the pre-level (under {cfg.plateau_rise_bpm:g})"
                     + (", clears the gate by the extra margin" if ok else ", evening list"),
                     pre_level, held_level, rise, limit_s=limit)
    lo, hi = pre_level + cfg.low_frac * rise, pre_level + cfg.high_frac * rise
    if cfg.t20_rule == "median":
        # Team 3 16.2 N1 (Jan 2): one noisy minute poking above 70% made a slow rise read fast.
        # Read both crossings on a running median; the 20% minute is the last at or below 20%
        # before the held window starts, searching from the start of the pre-level stretch; the
        # 70% minute is the first at or above 70% after it.
        sm = _running_median([r for r in _between(rows, pre_t0, held_t1) if r.hr is not None],
                             cfg.crossing_median_s)
        below = [t for t, h in sm if t <= held_t0 and h <= lo]
        t_lo = below[-1] if below else pre_t0  # above 20% since the pre-level began: the rise began earlier
        t_hi = next((t for t, h in sm if t > t_lo and h >= hi), None)
        path = []
    else:
        path = [r for r in _between(rows, pre_t1, held_t1) if r.hr is not None]
        t_hi = next((r.t for r in path if r.hr >= hi), None)
    end = held_t1 if t_hi is None else t_hi
    if cfg.t20_rule == "median":
        pass
    elif cfg.t20_rule == "last_below":
        # Team 3 M1: the last minute at or below 20% before the 70% minute (or before the end)
        below = [r.t for r in path if r.t < end and r.hr <= lo]
        t_lo = below[-1] if below else pre_t1  # above 20% since the gap: the rise began earlier
    else:  # "first_above" (PR 8)
        t_lo = next((r.t for r in path if r.hr >= lo), None)
        if t_lo is not None and t_hi is not None and t_hi < t_lo:
            t_hi = next((r.t for r in path if r.t >= t_lo and r.hr >= hi), None)
    rise_s = None if t_lo is None else (held_t1 - t_lo if t_hi is None else t_hi - t_lo)
    if t_hi is None and rise_s is not None:
        rise_s = max(rise_s, limit + 1.0)  # 15.2: 70% never reached before the end of H = slow
    # late jump: the last minutes alone carry half the rise or more (Team 3 M5: medians of 2 min)
    m = cfg.late_jump_median_s
    last2 = [r.hr for r in _between(rows, held_t1 - m, held_t1) if r.hr is not None]
    prev2 = [r.hr for r in _between(rows, held_t1 - cfg.late_jump_s - m, held_t1 - cfg.late_jump_s) if r.hr is not None]
    late = bool(last2) and bool(prev2) and \
        float(np.median(last2)) - float(np.median(prev2)) >= cfg.late_jump_frac * rise - 1e-6  # exactly half counts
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
    n = max(1, int(round((held_t1 - held_t0) / 60.0)))  # Team 3 M3: the window's length, not the rows present
    if not held:
        return False, 0.0
    share = min(1.0, sum(1 for r in held if r.agrees is True) / n)
    return share >= cfg.min_agree_share - 1e-9, share


def _eda_good(rs, cfg: ShapeConfig) -> list:
    """Good EDA minutes (Team 3 M4): a reading above the minimum level on a still minute, with no
    clipped reading; an empty list if the stretch has a flat (stuck) run."""
    good = [r for r in rs if r.eda is not None and r.still is not False and cfg.eda_min_level_us < r.eda < cfg.eda_clip_us]
    run, prev = 1, None
    for r in good:
        run = run + 1 if prev is not None and abs(r.eda - prev) < 1e-9 else 1
        prev = r.eda
        if run >= cfg.eda_flat_run_minutes:
            return []
    return good


def part_b(rows, held_t0: float, held_t1: float, cfg: ShapeConfig, pre_t0: float | None = None,
           pre_t1: float | None = None) -> tuple[bool, str]:
    """(blocks, why). Missing or poor EDA never blocks. H is the held window, P the pre-level stretch."""
    if cfg.eda_mode == "off":
        return False, "EDA rule off"
    if cfg.eda_mode not in ("veto", "require"):
        raise ValueError(f"unknown shape.eda_mode: {cfg.eda_mode}")
    if pre_t1 is None:
        pre_t1 = held_t0 - cfg.pre_gap_s
        pre_t0 = pre_t1 - cfg.pre_len_s
    held, pre = _between(rows, held_t0, held_t1), _between(rows, pre_t0, pre_t1)
    gh, gp = _eda_good(held, cfg), _eda_good(pre, cfg)
    n_h = max(1, int(round((held_t1 - held_t0) / 60.0)))
    n_p = max(1, int(round((pre_t1 - pre_t0) / 60.0)))
    if len(gh) / n_h < cfg.eda_min_good_share or len(gp) / n_p < cfg.eda_min_good_share or len(gh) < 2 or len(gp) < 2:
        return False, "EDA missing or poor: never blocks"
    lh, lp = float(np.median([r.eda for r in gh])), float(np.median([r.eda for r in gp]))
    rh = float(np.mean([r.scr or 0.0 for r in gh]))
    rp = float(np.mean([r.scr or 0.0 for r in gp]))
    if cfg.eda_mode == "veto":
        flat = lh - lp <= 0.0 and rh <= 0.0
        return (True, "EDA good, level not above the pre-level and no responses") if flat else (False, "EDA not flat")
    rising = lh >= lp * (1.0 + cfg.eda_rise_frac) or rh > rp
    return (False, "EDA good and rising") if rising else (True, "EDA good but not rising")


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
        return float(max(c.fast_rise_s, min(c.personal_cap_s, c.personal_factor * max(known))))

    def profile(self, t1: float, held_s: float, resting_hr: float | None, gate_floor_bpm: float = 0.0) -> Slope:
        return rise_slope(self.log.rows, t1 - held_s, t1, resting_hr, gate_floor_bpm, self.cfg, self.limit_s())

    def note(self, kind: str, t: float, held_s: float, resting_hr: float | None, day: int | None = None) -> Slope:
        """Pilot logging: the rise time of a confirmed episode ("episode") or a near-miss ("near_miss")."""
        s = self.profile(t, held_s, resting_hr)
        self.research_log.append({"kind": kind, "t": t, **s.as_dict()})
        if kind == "episode" and day is not None and not s.drift_held:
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
        blocks, why = part_b(self.log.rows, t0, now, c)  # P = the pre-level stretch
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
