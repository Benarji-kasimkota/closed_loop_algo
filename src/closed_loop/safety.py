"""Heart-first safety layer (Team 3 6.7, Team 1 confounds).

Runs on every window, before and independent of the detector, and in setup
mode too (the baseline is not needed for any rule here). It can only add
messages; nothing the model or the wearer's answers decide can silence it.

Why: within 6 hours of a heart attack, adrenaline, noradrenaline, cortisol,
lactate and glucose are raised (Little 1986); 17-35% of emergency chest-pain
patients meet panic disorder criteria (Tunnell 2024); no single symptom or
test reliably separates panic from heart attack, PE, arrhythmia or stroke
(Fieraru 2026). So the device must never label an episode as "just panic".

Rules. EVERY NUMBER IS A PLACEHOLDER marked needs-review in config.py:
  1. Hard ceiling: resting HR >= 150 bpm while still -> get medical help.
     It reads its own heart rate (dsp/safety_rate.py), never the
     quality-filtered one, so an irregular rhythm cannot silence it.
  2. Red flags first: on entering HIGH, ask about chest pain, trouble
     breathing and fainting, one question at a time, then separately whether
     this is a first-ever episode (Team 1 Day 2). Any symptom yes -> get
     medical help. First episode alone -> config.first_episode_alone.
     Known heart disease (recorded at setup) -> always the help message at HIGH.
     The question itself asks about a first-ever episode, because the device
     cannot know the wearer's history before it was worn.
  3. Not settling: HIGH still holding 10 min after the pacer started ->
     suggest medical help.
  4. Irregular beats are not just noise: on a still wrist, if >10% of beats
     over 2 min fail only the timing rule -> suggest a doctor's check
     (wrist PPG is not a validated rhythm test; Team 3 has not yet reviewed
     PPG arrhythmia detection).
  5. Month-long load: flagged-arousal time high for 4 weeks -> gentle
     suggestion to mention it to a doctor (Faresjo 2020 is group-level only).
"""

from __future__ import annotations

from collections import deque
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
    windows: deque = field(default_factory=lambda: deque(maxlen=64))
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

    # rules 1 and 4: every window
    def per_window(self, f: Features) -> list[SafetyFlag]:
        c, st = self.cfg, self.state
        out: list[SafetyFlag] = []
        now = f.t_end
        st.windows.append(f)

        # Rule 1 reads the safety heart rate, which no beat-quality rule can switch off
        # (Day 2 review). The quality-filtered rate is used only if no safety rate exists.
        rate = f.safety_hr if f.safety_hr is not None else (f.hr if f.hr_ok else None)
        if f.motion == MotionClass.STILL and rate is not None and rate >= c.hr_ceiling_still_bpm:
            if now - st.last_ceiling_flag >= self.signal.window_s:
                out.append(SafetyFlag("hr_ceiling", "hr_ceiling", urgent=True))
                st.last_ceiling_flag = now

        span = [w for w in st.windows if w.t_end > now - c.irregular_window_s + self.signal.window_s - 1e-9]
        needed = max(int(round((c.irregular_window_s - self.signal.window_s) / self.signal.hop_s)) + 1, 1)
        if (
            len(span) >= needed
            and all(w.motion == MotionClass.STILL and w.n_beats >= self.MIN_BEATS_FOR_RHYTHM for w in span)
            and sum(w.irregular_frac for w in span) / len(span) > c.irregular_beat_frac
            and now - st.last_rhythm_flag >= 24 * 3600.0
        ):
            out.append(SafetyFlag("irregular_beats", "rhythm_check", urgent=False))
            st.last_rhythm_flag = now
        return out

    # rules 2 and 3: follow the detector's level
    def on_level(self, level: Level, previous: Level, now: float) -> list[SafetyFlag]:
        c, st = self.cfg, self.state
        out: list[SafetyFlag] = []
        if level == Level.HIGH and previous != Level.HIGH:
            st.episode_started = now
            st.not_settling_sent = False
            if self.profile.known_heart_disease:
                out.append(SafetyFlag("known_heart_disease", "known_heart_condition", urgent=True))
            out.append(SafetyFlag("red_flag_question", "red_flag_chest_pain", urgent=False))
            st.red_flag_asked = True
        if level == Level.HIGH and st.pacer_started is not None and not st.not_settling_sent:
            if now - st.pacer_started >= c.not_settling_s:
                out.append(SafetyFlag("not_settling", "not_settling", urgent=True))
                st.not_settling_sent = True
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
