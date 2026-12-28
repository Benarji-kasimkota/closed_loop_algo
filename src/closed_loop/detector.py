"""Three-level detector with hysteresis (Team 3 6.3, 6.4), adjusted after Team 1 Day 1.

Levels
  0 NORMAL  - nothing happens.
  1 RISING  - S >= threshold in 2 of the last 3 judged windows, still or light.
              One gentle tap and an offer to breathe (or silent logging).
  2 HIGH    - fast, sustained heart-rate rise at rest that movement does not
              explain, with at least one corroborating signal.
              Start the haptic pacer at once and check in on the phone.

Change from Team 3's draft (flag for Day 2 cross-review): Team 3 required
z(ln RMSSD) >= 3 for Level 2. Team 1 Day 1 found HF HRV can *rise* in people
who panic (Seier 1997) and wrote "Don't require an HF or RMSSD drop to flag
panic. Combine HR rise without movement, breathing rate change and skin
conductance." So Level 2 here needs the HR rise plus ANY ONE of: RMSSD drop,
breathing rate up, skin conductance up, with that signal's median z over the
sustained window >= l2_corroborate_z (one noisy window is not enough).

Stress score S = mean of the available signed z values of
  movement-corrected HR, ln RMSSD (lower = higher z), breathing rate, EDA level.
Equal weights (Team 3 default).

Gates, in order (Team 3 6.4): active motion -> not judged and starts the
post-exercise lockout; lockout until HR is back within 1 z of baseline or 10
minutes pass; poor quality -> not judged. HIGH also needs a still wrist.

v0.2 (Team 1 Phase B day 2, Team 2 section 12):
  * HRV enters only as deviation from the person's own baseline, in either
    direction (detector.hrv_direction_free); no direction is a panic sign.
  * "Surge in calm context": the score is weighted up at rest (still, awake)
    and in the first third of the night (Nakamura 2013), by a placeholder
    weight. The detector still judges only still or light windows.
  * A trembling window cannot start Level 2 on its own: the sustained run must
    last a further minute when it contains trembling (Team 2: tremor pushed
    some peaks up by over 30 bpm).
  * A poor-grade window is unknown and is never scored (Team 2).
  * Output is "unexplained arousal" with a 0-1 confidence, never "panic"
    (Team 1, failure 15). The confidence is a developer mapping of the score,
    not a probability.
  * A minute-level change-point check (CUSUM on movement-corrected HR) is
    reported with each decision but does not change the level in v0.2; the
    public-data tests will show how often it fires on look-alikes first.

The detector never decides anything about medical safety. safety.py runs
alongside it on every window and can override its message.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import DetectorConfig
from .records import Features, Level, MotionClass

SCORE_FEATURES = ("hr", "ln_rmssd", "breathing_rate", "eda_tonic")
CORROBORATING = ("ln_rmssd", "breathing_rate", "eda_tonic")


@dataclass
class WindowRecord:
    t: float
    scored: bool
    still: bool
    score: float | None
    hr_elevation: float | None  # bpm above movement-expected HR
    support_z: dict = field(default_factory=dict)  # corroborating z values this window
    trembling: bool = False


@dataclass
class DetectorState:
    level: Level = Level.NORMAL
    level_since: float | None = None
    l1_threshold: float = 2.0
    cooldown_until: float = -np.inf
    last_active_t: float = -np.inf
    last_scored_t: float = -np.inf
    history: deque = field(default_factory=lambda: deque(maxlen=120))
    fine_answers: deque = field(default_factory=lambda: deque(maxlen=50))  # times


@dataclass
class StepResult:
    level: Level
    previous: Level
    score: float | None
    scored: bool
    reasons: list[str]
    confidence: float | None = None
    calm_context: str | None = None


class ChangePoint:
    """One-sided CUSUM on minute means of the movement-corrected HR z (Meuret 2011: minute level)."""

    def __init__(self, minute_s: float, drift: float, threshold: float):
        self.minute_s, self.k, self.h = minute_s, drift, threshold
        self.bucket: list = []
        self.bucket_start: float | None = None
        self.s = 0.0
        self.run_start: float | None = None
        self.last_alarm: float | None = None

    def push(self, t: float, z: float | None) -> float | None:
        """Returns the estimated onset time when the CUSUM crosses its threshold."""
        if self.bucket_start is None:
            self.bucket_start = t
        if z is not None:
            self.bucket.append(z)
        if t - self.bucket_start < self.minute_s:
            return None
        m = float(np.mean(self.bucket)) if self.bucket else None
        start = self.bucket_start
        self.bucket, self.bucket_start = [], t
        if m is None:
            return None
        prev = self.s
        self.s = max(0.0, self.s + m - self.k)
        if prev == 0.0 and self.s > 0.0:
            self.run_start = start
        if self.s == 0.0:
            self.run_start = None
        if self.s >= self.h:
            self.s = 0.0
            self.last_alarm = self.run_start
            self.run_start = None
            return self.last_alarm
        return None


class Detector:
    def __init__(self, cfg: DetectorConfig, hop_s: float):
        self.cfg = cfg
        self.hop_s = hop_s
        self.state = DetectorState(l1_threshold=cfg.l1_enter_score)

    # ------------------------------------------------------------------
    def step(self, f: Features, z: dict[str, float | None], hr_elevation: float | None, heat_context: bool) -> StepResult:
        c, st = self.cfg, self.state
        now = f.t_end
        prev = st.level
        reasons: list[str] = []

        if f.motion == MotionClass.ACTIVE:
            st.last_active_t = now
            reasons.append("active motion: not judged")
            return self._unscored(f, prev, reasons)

        in_lockout = (now - st.last_active_t) < c.post_exercise_lockout_s
        hr_z = z.get("hr")
        if in_lockout and (hr_z is None or hr_z > c.post_exercise_return_z):
            reasons.append("post-exercise lockout")
            return self._unscored(f, prev, reasons)

        if not f.hr_ok or f.signal_grade == "poor":
            reasons.append("signal quality too low: unknown")
            return self._unscored(f, prev, reasons)

        vals = [z[k] for k in SCORE_FEATURES if z.get(k) is not None]
        if not vals:
            reasons.append("no baseline for this time of day yet")
            return self._unscored(f, prev, reasons)
        score = float(np.mean(vals))
        still = f.motion == MotionClass.STILL
        context = None
        if still and f.asleep and f.night_fraction is not None and f.night_fraction <= c.early_night_share:
            context = "early_sleep"
        elif still and not f.asleep:
            context = "rest"
        if context is not None and score > 0:
            score *= c.calm_context_weight
        st.history.append(WindowRecord(now, True, still, score, hr_elevation,
                                        {k: z[k] for k in CORROBORATING if z.get(k) is not None}, f.trembling))
        st.last_scored_t = now

        # ---- escalation ----
        if self._high_criteria(f, z, reasons):
            self._set(Level.HIGH, now)
        elif st.level < Level.RISING and self._rising_criteria(now):
            if heat_context and c.heat_context_suppresses_level1:
                reasons.append("rise matches heat context (sweating, warm skin, still): logged only")
            else:
                self._set(Level.RISING, now)
                reasons.append(f"stress score >= {st.l1_threshold:.2f} in {c.l1_enter_k} of last {c.l1_enter_n} windows")

        # ---- hysteresis exit ----
        if st.level == Level.HIGH and self._below(c.l2_exit_score, c.l2_exit_n) and not self._high_criteria(f, z, []):
            self._set(Level.NORMAL, now)
            reasons.append("settled")
        elif st.level == Level.RISING and self._below(c.l1_exit_score, c.l1_exit_n):
            self._set(Level.NORMAL, now)
            reasons.append("settled")

        conf = float(1.0 / (1.0 + np.exp(-c.confidence_slope * (score - st.l1_threshold))))
        if f.signal_grade == "fair":
            conf *= 0.8  # a fair grade lowers confidence, never the level (developer choice)
        return StepResult(st.level, prev, score, True, reasons, conf, context)

    # ------------------------------------------------------------------
    def _unscored(self, f: Features, prev: Level, reasons: list[str]) -> StepResult:
        st = self.state
        st.history.append(WindowRecord(f.t_end, False, f.motion == MotionClass.STILL, None, None))
        if st.level != Level.NORMAL and (f.t_end - st.last_scored_t) >= self.cfg.unscored_reset_s:
            self._set(Level.NORMAL, f.t_end)
            reasons.append("no judgeable window for a while: level reset")
        return StepResult(st.level, prev, None, False, reasons)

    def _set(self, level: Level, now: float) -> None:
        if level != self.state.level:
            self.state.level = level
            self.state.level_since = now

    def _scored(self, n: int) -> list[WindowRecord]:
        return [r for r in self.state.history if r.scored][-n:]

    def _rising_criteria(self, now: float) -> bool:
        c, st = self.cfg, self.state
        if now < st.cooldown_until:
            return False
        last = self._scored(c.l1_enter_n)
        if len(last) < c.l1_enter_n:
            return False
        return sum(r.score >= st.l1_threshold for r in last) >= c.l1_enter_k

    def _below(self, thr: float, n: int) -> bool:
        last = self._scored(n)
        return len(last) >= n and all(r.score < thr for r in last)

    def _high_criteria(self, f: Features, z: dict, reasons: list[str]) -> bool:
        c = self.cfg
        if f.motion != MotionClass.STILL:
            return False
        need = int(np.ceil(c.l2_sustain_s / self.hop_s))
        if c.trembling_peak_needs_next_minute and any(r.trembling for r in list(self.state.history)[-need:]):
            need += int(np.ceil(60.0 / self.hop_s))
        recent = [r for r in self.state.history][-need:]
        if len(recent) < need or not all(r.scored and r.still and r.hr_elevation is not None and r.hr_elevation >= c.l2_hr_rise_bpm for r in recent):
            return False
        # fast onset: the run of elevated windows began within l2_onset_s of a near-baseline window
        hist = list(self.state.history)
        i = len(hist) - 1
        while i >= 0 and hist[i].scored and hist[i].hr_elevation is not None and hist[i].hr_elevation >= c.l2_hr_rise_bpm:
            i -= 1
        run_start_t = hist[i + 1].t
        fast = any(
            r.scored and r.hr_elevation is not None and r.hr_elevation <= 0.5 * c.l2_hr_rise_bpm and run_start_t - c.l2_onset_s <= r.t < run_start_t
            for r in hist[: i + 1]
        )
        if not fast:
            return False
        # A corroborating signal must hold across the sustained window, not in one lucky window:
        # its median z over the last `need` windows must reach l2_corroborate_z.
        support = []
        for k in CORROBORATING:
            vals = [r.support_z[k] for r in recent if k in r.support_z]
            if len(vals) >= max(1, need // 2) and float(np.median(vals)) >= c.l2_corroborate_z:
                support.append(k)
        if c.hrv_direction_free and not c.l2_hrv_alone_corroborates and support == ["ln_rmssd"]:
            # Team 1 Phase B day 2: HRV is the weakest separator and its direction is disputed,
            # so a change in HRV alone does not confirm a fast surge.
            support = []
        if not support:
            return False
        reasons.append(
            f"heart rate {c.l2_hr_rise_bpm:.0f}+ bpm above what movement explains, fast onset, still, sustained; "
            f"supported by {', '.join(support)}"
        )
        return True

    # ---- learning from answers (Team 3 6.4) -----------------------------
    def on_answer(self, answer: str, now: float) -> None:
        c, st = self.cfg, self.state
        if answer == "fine":
            st.cooldown_until = now + c.cooldown_after_dismiss_s
            st.fine_answers.append(now)
            week = [t for t in st.fine_answers if now - t <= 7 * 86400]
            if len(week) >= c.fine_answers_per_week:
                st.l1_threshold = min(st.l1_threshold + c.l1_threshold_step, c.l1_threshold_max)
                st.fine_answers.clear()
            if st.level == Level.RISING:
                self._set(Level.NORMAL, now)
        elif answer == "stressed":
            st.l1_threshold = max(st.l1_threshold - c.l1_threshold_step, c.l1_threshold_min)
        elif answer == "exercising":
            st.last_active_t = now
            if st.level != Level.NORMAL:
                self._set(Level.NORMAL, now)
