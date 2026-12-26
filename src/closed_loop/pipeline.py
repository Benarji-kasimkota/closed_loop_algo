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
"""

from __future__ import annotations

import numpy as np

from .actions import ActionLayer
from .baseline import SIGNED_FEATURES, Baseline
from .classifier import LabelStore
from .config import Config
from .detector import Detector
from .drift import kernel_landmarks_test
from .expected_state import ActivityHRModel
from .features import extract
from .safety import SafetyLayer
from .dsp.filters import bandpass
from .dsp.ppg_peaks import detect_peaks
from .dsp.waveforms import WaveformModel
from .records import Action, Command, Decision, Features, Level, MotionClass, SafetyFlag, SensorWindow, UserProfile

WEEK_S = 7 * 86400.0


class ClosedLoop:
    def __init__(self, cfg: Config | None = None, profile: UserProfile | None = None):
        self.cfg = cfg or Config()
        self.profile = profile or UserProfile()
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

    # ------------------------------------------------------------------
    def process(self, window: SensorWindow) -> Decision:
        f = extract(window, self.cfg, self.template)
        self._maybe_learn_template(window, f)
        return self.process_features(f)

    def process_features(self, f: Features) -> Decision:
        now = f.t_end
        self._last_features = f
        flags: list[SafetyFlag] = self.safety.per_window(f)

        self.activity.push_intensity(now, f.motion_intensity)
        recent = self.activity.recent_intensity(now)

        if self.detector.state.level == Level.NORMAL and now >= self._stressed_until and not self.actions.pacer.running:
            self.baseline.add_calm(f)
        hr_med = self.baseline.median("hr", f)
        if not self.baseline.frozen and hr_med is not None and f.hr_ok and f.hr is not None and f.motion != MotionClass.STILL:
            self.activity.observe(f.hr, hr_med, f.motion_intensity, recent)
        if not self.activity.fitted:
            self.activity.fit()
        if not self.baseline.frozen and self.baseline.setup_complete(now):
            self.baseline.freeze(now)
        if self.baseline.due_for_update(now):
            report = self.baseline.weekly_update(now, kernel_landmarks_test)
            if any(r["drifted"] for r in report.values()):
                flags.append(SafetyFlag("baseline_shift", "baseline_shift", urgent=False))
        flags += self._weekly_tally(now)

        if not self.baseline.ready(now, f):
            days = self.baseline.days_collected(now)
            reasons = [f"learning your baseline: day {days:.1f} of {self.cfg.baseline.target_days:.0f}"]
            acts = self.actions.plan(Level.NORMAL, Level.NORMAL, now, f.breathing_rate, flags)
            return Decision(now, Level.NORMAL, None, reasons, acts, flags, scored=False)

        expected = self.activity.expected_hr(hr_med, f.motion_intensity, recent)
        hr_elev = None if f.hr is None else f.hr - expected
        z = {k: self.baseline.z(k, getattr(f, k), f) for k in SIGNED_FEATURES}
        if f.hr is not None:
            z["hr"] = self.baseline.z("hr", f.hr - (expected - hr_med), f)
        heat = bool(f.sweat_active) and f.motion == MotionClass.STILL and (z.get("skin_temp_c") or 0.0) >= self.cfg.detector.heat_skin_temp_z

        res = self.detector.step(f, z, hr_elev, heat)
        if res.level == Level.HIGH and self.actions.pacer.running:
            self.safety.pacer_started(now)
        flags += self.safety.on_level(res.level, res.previous, now)
        acts = self.actions.plan(res.level, res.previous, now, f.breathing_rate, flags)
        if any(a.command == Command.START_PACER for a in acts):
            self.safety.pacer_started(now)
        if not any(a.command == Command.STOP_PACER for a in acts):
            acts += self.actions.tick(res.level, now)

        if res.scored:
            self._week_scored += 1
            self._week_flagged += int(res.level >= Level.RISING)
        return Decision(now, res.level, res.score, res.reasons, acts, flags, scored=res.scored)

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
        return act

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
