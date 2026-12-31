"""Heart-first safety layer (Team 3 6.7, Team 1 confounds).

Runs on every window, before and independent of the detector, and in setup
mode too (the baseline is not needed for any rule here). It can only add
messages; nothing the model or the wearer's answers decide can silence it.

Why: within 6 hours of a heart attack, adrenaline, noradrenaline, cortisol,
lactate and glucose are raised (Little 1986); 17-35% of emergency chest-pain
patients meet panic disorder criteria (Tunnell 2024); no single symptom or
test reliably separates panic from heart attack, PE, arrhythmia or stroke
(Fieraru 2026). So the device must never label an episode as "just panic".

Rules. EVERY NUMBER IS A PLACEHOLDER marked needs-review in config.py
(v0.2 follows the Feasibility Report's safety table, Dec 27):
  1. Hard ceiling: resting HR >= 150 bpm while still -> get medical help.
     It reads its own heart rate (dsp/safety_rate.py), never the
     quality-filtered one, so an irregular rhythm cannot silence it.
     A trembling window counts as still (Team 3 6.1), but its peak rate must
     be confirmed by a reading a minute later (Team 2 Phase B day 2: tremor
     pushed some peaks up by over 30 bpm).
  2. Sustained line: >= 120 bpm while still for 10 min -> calm advice to get
     checked. An advice step, not an emergency step (Team 1 Day 4).
  3. Sudden jump: a step of 40+ bpm within a minute to a high, very steady
     rate (fits PSVT, which is often first called panic) -> advice to get it
     checked, plus the red-flag questions. A cardiologist sets these numbers.
  4. Red flags first: on entering HIGH, ask about chest pain, trouble
     breathing and fainting, one question at a time, then separately whether
     this is a first-ever episode (Team 1 Day 2). Any symptom yes -> get
     medical help. First episode alone -> config.first_episode_alone.
     Known heart disease (recorded at setup) -> always the help message at HIGH.
  5. Not settling: HIGH still holding 10 min after the pacer started -> gentle
     advice; still holding at about 30 min -> firmer advice (Marshall-Berenz
     2011: under 5% of typical attacks last 30-60 min).
  6. Irregular readings for at least 30 min at rest, outside pacer sessions
     (slow breathing widens beat swings by itself, You 2021) -> suggest a
     check. Replaces v0.1's unsourced 10% over 2 min (Lubitz 2022: a validated
     watch method needed at least 30 min of repeated readings). The watch
     never says a rhythm is normal.
  7. Weak pulse: a sudden fall in accepted beats on a still wrist is logged and
     never treated as normal (Team 3 6.1).
  8. Month-long load: flagged-arousal time high for 4 weeks -> gentle
     suggestion to mention it to a doctor (Faresjo 2020 is group-level only).
"""

from __future__ import annotations

from collections import deque

import numpy as np
from dataclasses import dataclass, field

from .config import SafetyConfig, SignalConfig
from .records import Features, Level, MotionClass, SafetyFlag, UserProfile


@dataclass
class SafetyState:
    episode_started: float | None = None
    pacer_started: float | None = None
    red_flag_asked: bool = False
    not_settling_sent: bool = False
    last_rhythm_flag: float = float("-inf")
    last_ceiling_flag: float = float("-inf")
    last_sustained_flag: float = float("-inf")
    last_jump_flag: float = float("-inf")
    not_settling_firm_sent: bool = False
    windows: deque = field(default_factory=lambda: deque(maxlen=200))  # 33 min at a 10 s hop
    pacer_windows: deque = field(default_factory=lambda: deque(maxlen=200))
    weekly_load: deque = field(default_factory=lambda: deque(maxlen=12))
    load_flag_sent_week: int = -1


class SafetyLayer:
    MIN_BEATS_FOR_RHYTHM = 30
    REPEAT_S = 3600.0

    def __init__(self, cfg: SafetyConfig, signal: SignalConfig, profile: UserProfile):
        self.cfg = cfg
        self.signal = signal
        self.profile = profile
        self.state = SafetyState()

    # rules 1, 2, 3, 6 and 7: every window
    def per_window(self, f: Features, pacer_running: bool = False) -> list[SafetyFlag]:
        c, st = self.cfg, self.state
        out: list[SafetyFlag] = []
        now = f.t_end
        prev = st.windows[-1] if st.windows else None
        st.windows.append(f)
        if pacer_running:
            st.pacer_windows.append(now)

        # Rule 1 reads the safety heart rate, which no beat-quality rule can switch off
        # (Day 2 review). The quality-filtered rate is used only if no safety rate exists.
        rate = _rate(f)
        still = f.motion == MotionClass.STILL
        if still and rate is not None and rate >= c.hr_ceiling_still_bpm:
            confirmed = not f.trembling or any(
                _rate(w) is not None and _rate(w) >= c.hr_ceiling_still_bpm and w.motion == MotionClass.STILL
                and now - w.t_end >= c.trembling_confirm_s - 1e-9 for w in st.windows
                if now - w.t_end <= c.trembling_confirm_s + self.signal.window_s
            )
            if confirmed and now - st.last_ceiling_flag >= self.signal.window_s:
                out.append(SafetyFlag("hr_ceiling", "hr_ceiling", urgent=True))
                st.last_ceiling_flag = now
            elif not confirmed:
                out.append(SafetyFlag("hr_ceiling_pending_tremor", "log_only", urgent=False))

        out += self._sustained(now)
        out += self._sudden_jump(f, now)
        out += self._irregular(now)

        # Rule 7: weak pulse while still
        if (prev is not None and still and prev.motion == MotionClass.STILL
                and prev.accepted_frac - f.accepted_frac >= c.weak_pulse_drop and f.accepted_frac < c.weak_pulse_floor):
            out.append(SafetyFlag("weak_pulse", "log_only", urgent=False))
        return out

    def _sustained(self, now: float) -> list[SafetyFlag]:
        c, st = self.cfg, self.state
        if now - st.last_sustained_flag < 24 * 3600.0:
            return []
        span = [w for w in st.windows if w.t_end > now - c.sustained_hr_s + self.signal.window_s - 1e-9]
        if not span or span[0].t_end - (now - c.sustained_hr_s + self.signal.window_s) > self.signal.hop_s + 1e-9:
            return []  # not 10 minutes of history yet
        expected = int(round((c.sustained_hr_s - self.signal.window_s) / self.signal.hop_s)) + 1
        if any(w.motion == MotionClass.ACTIVE or w.motion == MotionClass.LIGHT for w in span):
            return []
        rated = [w for w in span if _rate(w) is not None]
        if len(rated) < c.sustained_min_cover * expected:
            return []
        if np.mean([_rate(w) >= c.sustained_hr_bpm for w in rated]) >= c.sustained_share_above:
            st.last_sustained_flag = now
            return [SafetyFlag("sustained_fast_rate", "sustained_fast_rate", urgent=False)]
        return []

    def _sudden_jump(self, f: Features, now: float) -> list[SafetyFlag]:
        c, st = self.cfg, self.state
        r = _rate(f)
        if r is None or f.motion != MotionClass.STILL or f.trembling or r < c.jump_min_bpm:
            return []
        if f.ibi_cv is None or f.ibi_cv > c.jump_max_ibi_cv or now - st.last_jump_flag < 3600.0:
            return []
        before = [w for w in st.windows if abs((now - w.t_end) - max(c.jump_within_s, self.signal.window_s)) <= self.signal.hop_s / 2]
        if not before or _rate(before[-1]) is None or before[-1].motion != MotionClass.STILL:
            return []
        if r - _rate(before[-1]) >= c.jump_bpm:
            st.last_jump_flag = now
            return [SafetyFlag("sudden_steady_jump", "sudden_jump_check", urgent=False),
                    SafetyFlag("red_flag_question", "red_flag_chest_pain", urgent=False)]
        return []

    def _irregular(self, now: float) -> list[SafetyFlag]:
        """Readings are 60 s windows that do not overlap, taken at rest and outside pacer sessions."""
        c, st = self.cfg, self.state
        if now - st.last_rhythm_flag < 24 * 3600.0:
            return []
        lo = now - c.irregular_window_s
        cand = [w for w in st.windows if w.t_end > lo + self.signal.window_s - 1e-9]
        if not cand or cand[0].t_end - (lo + self.signal.window_s) > self.signal.hop_s + 1e-9:
            return []
        if any(w.motion != MotionClass.STILL for w in cand):
            return []  # "at rest" for the whole span
        readings, last_t = [], -np.inf
        for w in cand:
            in_pacer = any(abs(w.t_end - t) < self.signal.window_s for t in st.pacer_windows)
            if w.t_end - last_t >= self.signal.window_s - 1e-9 and not in_pacer and w.n_beats >= self.MIN_BEATS_FOR_RHYTHM:
                frac = w.rr_irregular_frac if c.irregular_measure == "rr_band" else w.irregular_frac
                readings.append(frac > c.irregular_beat_frac)
                last_t = w.t_end
        if len(readings) >= c.irregular_min_readings and np.mean(readings) >= c.irregular_reading_share:
            st.last_rhythm_flag = now
            return [SafetyFlag("irregular_beats", "rhythm_check", urgent=False)]
        return []

    # rules 2 and 3: follow the detector's level
    def on_level(self, level: Level, previous: Level, now: float) -> list[SafetyFlag]:
        c, st = self.cfg, self.state
        out: list[SafetyFlag] = []
        if level == Level.HIGH and previous != Level.HIGH:
            st.episode_started = now
            st.not_settling_sent = False
            st.not_settling_firm_sent = False
            if self.profile.known_heart_disease:
                out.append(SafetyFlag("known_heart_disease", "known_heart_condition", urgent=True))
            out.append(SafetyFlag("red_flag_question", "red_flag_chest_pain", urgent=False))
            st.red_flag_asked = True
        if level == Level.HIGH and st.pacer_started is not None:
            if not st.not_settling_sent and now - st.pacer_started >= c.not_settling_s:
                out.append(SafetyFlag("not_settling", "not_settling", urgent=False))
                st.not_settling_sent = True
            if not st.not_settling_firm_sent and now - st.pacer_started >= c.not_settling_firm_s:
                out.append(SafetyFlag("not_settling_firm", "not_settling_firm", urgent=True))
                st.not_settling_firm_sent = True
        if level != Level.HIGH and previous == Level.HIGH:
            st.episode_started = None
            st.pacer_started = None
        return out

    def pacer_started(self, now: float) -> None:
        if self.state.pacer_started is None:
            self.state.pacer_started = now

    SYMPTOMS = ("chest_pain", "breathing_trouble", "fainting")

    def answer_red_flags(self, answers: dict[str, bool]) -> list[SafetyFlag]:
        """Answers to the separate questions in messages.RED_FLAG_QUESTIONS.

        Any symptom yes -> get medical help now. A first-ever episode with no
        symptom -> config.first_episode_alone (clinician to decide; default is
        still the emergency message). Unknown keys are refused so that a joined
        question cannot slip back in.
        """
        unknown = set(answers) - set(self.SYMPTOMS) - {"first_time"}
        if unknown:
            raise ValueError(f"unknown red-flag answers: {sorted(unknown)}")
        if any(answers.get(k) for k in self.SYMPTOMS):
            return [SafetyFlag("red_flag_symptom", "get_help_now", urgent=True)]
        if answers.get("first_time"):
            msg = self.cfg.first_episode_alone
            return [SafetyFlag("red_flag_first_time", msg, urgent=msg == "get_help_now")]
        return []

    # rule 5: once a week
    def weekly(self, flagged_fraction: float, week_index: int) -> list[SafetyFlag]:
        c, st = self.cfg, self.state
        st.weekly_load.append(flagged_fraction)
        recent = list(st.weekly_load)[-c.sustained_load_weeks :]
        if len(recent) == c.sustained_load_weeks and all(x >= c.sustained_load_frac for x in recent):
            if week_index - st.load_flag_sent_week >= c.sustained_load_weeks:
                st.load_flag_sent_week = week_index
                return [SafetyFlag("sustained_load", "sustained_load", urgent=False)]
        return []


def _rate(f: Features) -> float | None:
    return f.safety_hr if f.safety_hr is not None else (f.hr if f.hr_ok else None)
