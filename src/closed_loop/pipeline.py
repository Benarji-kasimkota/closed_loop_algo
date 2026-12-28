"""The closed loop, end to end. One call per window (every 10 s by default).

    SensorWindow
      -> features.extract            (signal processing, quality, HR, HRV, breathing, EDA)
      -> SafetyLayer.per_window      (always first; needs no baseline)
      -> Baseline / ActivityHRModel  (learn while calm; weekly drift-checked update)
      -> Detector.step               (levels 0/1/2, gates, hysteresis)
      -> SafetyLayer.on_level        (red flags, not settling)
      -> ActionLayer.plan            (haptic tap, pacer, phone prompts)
      -> Decision

While the baseline is still being learned (first 7 days, Team 3 6.2) the
detector does not run, but the safety rules and the manual breathing button
do.

v0.2 adds, in this order inside each window:
  * HR only, no HRV, for 90 min after exercise (Team 3 6.4);
  * calm windows feed the baseline only if they are clear of exercise,
    flagged episodes and days marked ill (Team 3 12.3);
  * the emergency step after a pacer session (escalation.py);
  * gentle offers wait for 7 usable days and nights and pause after drift;
  * long-term weekly notes (trends.py);
  * output "unexplained_arousal" with a confidence, the signal grade and the
    calm context on every decision.

v0.2 follow-up (Team 3, Feasibility Report, Dec 28; two_checks.py): a gentle
offer at Level 1 needs the two checks to agree (newest 5 min against the 5 min
before, and against the lagged baseline) while the wearer is at rest and awake.
The checks run only when the raised-heart-rate-at-rest gate opens. A rise
without their agreement is logged only. If they agree later in the same
episode, the offer is made then. Level 2 and the safety rules are unchanged.
"""

from __future__ import annotations

import numpy as np

from .actions import ActionLayer
from .baseline import SIGNED_FEATURES, Baseline
from .classifier import LabelStore
from .config import Config
from .detector import Detector
from .drift import kernel_landmarks_test
from .escalation import Escalation
from .expected_state import ActivityHRModel
from .features import extract
from .safety import SafetyLayer
from .trends import Trends
from .two_checks import TwoCheck
from .detector import ChangePoint
from .dsp.filters import bandpass
from .dsp.ppg_peaks import detect_peaks
from .dsp.waveforms import WaveformModel
from .records import Action, Command, Decision, Features, Level, MotionClass, SafetyFlag, SensorWindow, UserProfile

WEEK_S = 7 * 86400.0


DAY = 86400.0


def _apply_profile_defaults(cfg: Config, profile: UserProfile) -> Config:
    """Team 3 6.5: step-down pacer and silent Level 1 by default for a panic disorder history."""
    if not profile.panic_disorder_history:
        return cfg
    from dataclasses import replace
    a = cfg.action
    return replace(cfg, action=replace(a, pacer_mode=a.panic_history_pacer_mode,
                                       level1_silent=a.level1_silent or a.panic_history_level1_silent))


class ClosedLoop:
    def __init__(self, cfg: Config | None = None, profile: UserProfile | None = None):
        self.profile = profile or UserProfile()
        self.cfg = _apply_profile_defaults(cfg or Config(), self.profile)
        self.baseline = Baseline(self.cfg.baseline)
        self.activity = ActivityHRModel()
        self.detector = Detector(self.cfg.detector, self.cfg.signal.hop_s)
        self.safety = SafetyLayer(self.cfg.safety, self.cfg.signal, self.profile)
        self.actions = ActionLayer(self.cfg.action)
        self.labels = LabelStore()
        self.template: WaveformModel | None = None
        self.coffee_log: list[float] = []
        self._stressed_until = float("-inf")
        self._week_index = 0
        self._week_scored = 0
        self._week_flagged = 0
        self._last_features: Features | None = None
        self.escalation = Escalation(self.cfg.escalation, self.cfg.safety, self.profile)
        self.trends = Trends(self.cfg.baseline)
        self.two_check = TwoCheck(self.cfg.two_check)
        self.change_point = ChangePoint(self.cfg.detector.cp_minute_s, self.cfg.detector.cp_drift_z, self.cfg.detector.cp_threshold_z)
        self._last_active_t = float("-inf")
        self._session_checked = False
        self._episode_start_t: float | None = None
        self.ill_days: set[int] = set()
        self.notes: list[tuple[float, str]] = []  # weekly notes (not alerts)

    # ------------------------------------------------------------------
    def process(self, window: SensorWindow) -> Decision:
        f = extract(window, self.cfg, self.template)
        self._maybe_learn_template(window, f)
        return self.process_features(f)

    def process_features(self, f: Features) -> Decision:
        now = f.t_end
        c = self.cfg
        if f.motion == MotionClass.ACTIVE:
            self._last_active_t = now
        after_exercise = now - self._last_active_t < c.baseline.exclude_after_exercise_s
        if after_exercise and f.motion != MotionClass.ACTIVE and f.hrv_ok:
            # Team 3 6.4: HR only, no HRV, for about 90 min after exercise.
            f.ln_rmssd, f.pnn50, f.hrv_ok, f.hrv_blocked_reason = None, None, False, "after exercise"
        self._last_features = f
        flags: list[SafetyFlag] = self.safety.per_window(f, self.actions.pacer.running)

        self.activity.push_intensity(now, f.motion_intensity)
        recent = self.activity.recent_intensity(now)

        clear = (now >= self._stressed_until and not self.actions.pacer.running and not after_exercise
                 and int(now // DAY) not in self.ill_days and not self.escalation.active)
        if clear and self.detector.state.level == Level.NORMAL:
            if self.baseline.add_calm(f):
                self.trends.add(f)
        elif clear and self.detector.state.level == Level.RISING:
            self.baseline.add_drift_sample(f)
        hr_med = self.baseline.median("hr", f)
        if not self.baseline.frozen and hr_med is not None and f.hr_ok and f.hr is not None and f.motion != MotionClass.STILL:
            self.activity.observe(f.hr, hr_med, f.motion_intensity, recent)
        if not self.activity.fitted:
            self.activity.fit()
        if not self.baseline.frozen and self.baseline.setup_complete(now):
            self.baseline.freeze(now)
        if self.baseline.due_for_update(now):
            report = self.baseline.refresh(now, kernel_landmarks_test)
            if any(isinstance(r, dict) and r.get("drifted") for r in report.values()):
                flags.append(SafetyFlag("baseline_shift", "baseline_shift", urgent=False))
        for note in self.trends.weekly(now):
            self.notes.append((now, note))
            flags.append(SafetyFlag(note, note, urgent=False))
        flags += self._weekly_tally(now)

        if not self.baseline.ready(now, f):
            days = self.baseline.days_collected(now)
            reasons = [f"learning your baseline: day {days:.1f} of {c.baseline.target_days:.0f}"]
            acts = self.actions.plan(Level.NORMAL, Level.NORMAL, now, f.breathing_rate, flags)
            acts += self._escalation_tick(f, hr_med, Level.NORMAL, now)
            return Decision(now, Level.NORMAL, None, reasons, acts, flags, scored=False, signal_grade=f.signal_grade)

        expected = self.activity.expected_hr(hr_med, f.motion_intensity, recent)
        hr_elev = None if f.hr is None else f.hr - expected
        z = {k: self.baseline.z(k, getattr(f, k), f) for k in SIGNED_FEATURES}
        if f.hr is not None:
            z["hr"] = self.baseline.z("hr", f.hr - (expected - hr_med), f)
        if c.detector.hrv_direction_free and z.get("ln_rmssd") is not None:
            z["ln_rmssd"] = abs(z["ln_rmssd"])  # Team 1: deviation either way, no fixed direction
        heat = bool(f.sweat_active) and f.motion == MotionClass.STILL and (z.get("skin_temp_c") or 0.0) >= c.detector.heat_skin_temp_z
        cp = self.change_point.push(now, z.get("hr") if f.hr_ok and f.signal_grade != "poor" else None)

        tc = None
        if c.two_check.enabled:
            self.two_check.push(f, z.get("hr"))
            r2 = self.two_check.step(now, f, self.baseline)
            tc = None if r2 is None else r2.as_dict()

        res = self.detector.step(f, z, hr_elev, heat)
        if res.level == Level.HIGH and self.actions.pacer.running:
            self.safety.pacer_started(now)
        if res.level >= Level.RISING and res.previous == Level.NORMAL:
            self._episode_start_t = now
        flags += self.safety.on_level(res.level, res.previous, now)
        quiet = not self.baseline.offers_allowed(now)
        quiet_reason = None
        two_ok = (not c.two_check.enabled) or self.two_check.passed_recently(now)
        if not quiet and not two_ok:
            quiet, quiet_reason = True, "the two checks have not agreed"
        acts = self.actions.plan(res.level, res.previous, now, f.breathing_rate, flags,
                                 quiet_level1=quiet, quiet_reason=quiet_reason)
        if (c.two_check.enabled and tc is not None and tc["passed"] and res.level == Level.RISING
                and res.previous == Level.RISING and self.baseline.offers_allowed(now)):
            acts += self.actions.gentle_offer(now)  # the checks agreed after the rise began
        if tc is not None:
            res.reasons.append(f"two checks: {tc['reason']} (alpha {tc['alpha']:.3f})")
        if any(a.command == Command.START_PACER for a in acts):
            self.safety.pacer_started(now)
            self._session_checked = False
            self.escalation.start_session(now, f)
        if not any(a.command == Command.STOP_PACER for a in acts):
            acts += self.actions.tick(res.level, now)
        acts += self._escalation_tick(f, hr_med, res.level, now)
        if res.level >= Level.RISING and res.previous == Level.NORMAL and self._episode_start_t is not None:
            # Team 3 12.3: calm windows just before a flagged episode leave the baseline.
            self.baseline.drop_rows_after(now - c.baseline.exclude_around_episode_s)

        if res.scored:
            self._week_scored += 1
            self._week_flagged += int(res.level >= Level.RISING)
        output = "unexplained_arousal" if res.level >= Level.RISING else None
        return Decision(now, res.level, res.score, res.reasons, acts, flags, scored=res.scored, output=output,
                        confidence=res.confidence, signal_grade=f.signal_grade, calm_context=res.calm_context, change_point_t=cp,
                        two_check=tc)

    def _escalation_tick(self, f: Features, hr_med: float | None, level: Level, now: float) -> list[Action]:
        out: list[Action] = []
        p = self.actions.pacer
        e = self.cfg.escalation
        if p.running and p.started_at is not None and not self._session_checked and now - p.started_at >= e.session_s:
            if level >= Level.RISING:
                self._session_checked = True
                out.append(self.actions.stop_for_check_in())
                out += self.escalation.session_ended(now, f, hr_med)
        flagged = level >= Level.RISING
        out += self.escalation.tick(now, f, hr_med, flagged)
        if self.escalation.state.stage.value == "idle":
            self._session_checked = self._session_checked and p.running
        return out

    # ---- wearer input ----------------------------------------------------
    def answer(self, answer: str, now: float) -> None:
        """One-tap check-in answer: 'stressed', 'fine' or 'exercising'. Becomes a label."""
        f = self._last_features
        self.labels.add(now, f.as_dict() if f else {}, answer)
        self.detector.on_answer(answer, now)
        if answer == "stressed":
            self._stressed_until = now + self.cfg.baseline.exclude_after_stressed_s

    def answer_red_flags(self, answers: dict[str, bool], now: float) -> list[Action]:
        """answers: {"chest_pain", "breathing_trouble", "fainting", "first_time"} -> bool."""
        flags = self.safety.answer_red_flags(answers)
        return [Action(Command.PHONE_MESSAGE, {"message_id": fl.message_id, "urgent": fl.urgent, "rule": fl.rule}) for fl in flags]

    def user_start_breathing(self, now: float) -> Action:
        rate = self._last_features.breathing_rate if self._last_features else None
        act = self.actions.user_start(now, rate)
        if self.detector.state.level == Level.HIGH:
            self.safety.pacer_started(now)
        self._session_checked = False
        self.escalation.start_session(now, self._last_features)
        return act

    # ---- emergency step (escalation.py) -------------------------------------
    def check_in_answer(self, better: bool, now: float) -> list[Action]:
        """Answer to the after-session check-in: one large tap (better) or a wrist turn (not better)."""
        f = self._last_features
        return self.escalation.answer(better, now, f, self.baseline.median("hr", f) if f else None)

    def accept_second_session(self, now: float) -> Action:
        return self.user_start_breathing(now)

    def contact_requested(self, now: float) -> list[Action]:
        return self.escalation.contact_requested(now)

    def cancel_countdown(self, now: float) -> list[Action]:
        return self.escalation.cancel_countdown(now)

    def call_button_pressed(self, now: float) -> list[Action]:
        return self.escalation.call_button_pressed(now)

    # ---- labels (Team 1 Phase B day 2) ---------------------------------------
    def label(self, label: str, now: float) -> None:
        """One-tap label after an episode. Stored for the per-person calibration path."""
        from .messages import LABEL_OPTIONS
        if label not in {k for k, _ in LABEL_OPTIONS}:
            raise ValueError(f"unknown label: {label}")
        f = self._last_features
        self.labels.add(now, f.as_dict() if f else {}, label)
        if label == "exercise":
            self.detector.on_answer("exercising", now)

    def mark_ill_day(self, day_start_t: float) -> None:
        """The wearer marked a day as ill: it leaves the baseline (Team 3 12.3)."""
        d = int(day_start_t // DAY)
        self.ill_days.add(d)
        self.baseline.drop_day(d)

    def user_stop_breathing(self, now: float) -> Action:
        return self.actions.user_stop()

    def log_coffee(self, now: float) -> None:
        """Context and a future classifier feature only. Never suppresses an alert (caffeine can trigger panic)."""
        self.coffee_log.append(now)

    def confirm_lasting_change(self, now: float) -> None:
        self.baseline.rebaseline(now)

    # ---- internals -------------------------------------------------------
    def _maybe_learn_template(self, window: SensorWindow, f: Features) -> None:
        if self.template is not None or f.motion != MotionClass.STILL or not f.hrv_ok:
            return
        s = self.cfg.signal
        x = bandpass(window.ppg, s.ppg_fs, *s.ppg_band_hz)
        peaks = detect_peaks(x, s.ppg_fs, s)
        if len(peaks) < 30:
            return
        ibi = float(np.median(np.diff(peaks)))  # samples per beat in this calm window
        model = WaveformModel(atom_len=max(8, int(round(s.waveform_atom_frac_of_ibi * ibi))), n_atoms=s.waveform_atoms,
                              window_pre_frac=s.waveform_window_pre_frac, window_post_frac=s.waveform_window_post_frac)
        try:
            self.template = model.fit(x, peaks)
        except ValueError:
            self.template = None

    def _weekly_tally(self, now: float) -> list[SafetyFlag]:
        if self.baseline.started_at is None:
            return []
        idx = int((now - self.baseline.started_at) // WEEK_S)
        out: list[SafetyFlag] = []
        if idx > self._week_index:
            frac = self._week_flagged / self._week_scored if self._week_scored else 0.0
            if self._week_scored:
                out = self.safety.weekly(frac, self._week_index)
            self._week_index, self._week_scored, self._week_flagged = idx, 0, 0
        return out
