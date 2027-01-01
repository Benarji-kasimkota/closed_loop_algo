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

Phase B day 3 (Teams 1 and 3, Dec 29):
  * the pacer's pulse is about 20% below resting heart rate (actions.py);
  * while the cue runs, heart rate is watched and the cue stops or switches
    if arousal rises (recovery.CueMonitor);
  * for 30 minutes after each cue, a recovery log (heart rate, HRV, motion
    each minute) and taps at the cue's end and 10 minutes on (recovery.RecoveryLog);
  * settled after a session = the tap first, then heart rate trending toward
    baseline (escalation.py);
  * the two checks allow for correlated readings and compare against the
    baseline's top 1% (two_checks.py);
  * personalizing in three steps (personalize.py): a personal model of all
    labelled arousal may hold back a gentle offer, only after it beats the
    generic rules on the wearer's own held-out labels.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .adaptive import EPISODE_CHOICES, LevelRules, TwoLevels, gate_report, match_stated_start, rise_stretches
from .adaptive import onset as find_onset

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
from .personalize import Personalizer
from .labels import EveningCheck, LabelLog, SurgeTracker, MODEL_CHOICES, canonical
from .dsp.pulse_quality import RecentPulses
from .messages import STARTED_OPTIONS
from .shape_rules import EVENING, LIVE, ShapeRules
from .recovery import CueMonitor, RecoveryLog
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
        self.cue = CueMonitor(self.cfg.action)
        self.recovery: RecoveryLog | None = None
        self.recovery_logs: list[RecoveryLog] = []
        self.personal = Personalizer(self.cfg.personalize)
        self._episode_features: dict | None = None
        self._personal_hold = False
        # Team 1, Phase B day 4: labelling with low burden
        self.label_log = LabelLog(self.cfg.labels)
        self.surges = SurgeTracker(self.cfg.labels)
        self.evening = EveningCheck(self.cfg.labels)
        # Pan-Tompkins ideas (Teams 1 and 3, Dec 31)
        self.levels = TwoLevels(self.cfg.adaptive)
        # Phase B day 5 (Dec 31): Team 2's pulse quality, Team 3's rise-slope and two-signal
        # rules, Team 1's label rules (with Team 3 14.5's settling)
        self.pulses = RecentPulses(self.cfg.pulse_quality)
        self.shape = ShapeRules(self.cfg.shape)
        self.level_rules = LevelRules(self.levels)
        self.symptoms_for_evening: list = []  # live panic taps: symptoms are asked in the evening
        self.shape_holds: list[dict] = []  # openings the shape rules moved to the evening list or marked unknown
        self.history: deque = deque()  # (t, hr, raw_z, features) for the look-back and searchback
        self.gate_spans: list[tuple[float, float]] = []  # when a heart-rate gate (live or silent) was open
        self._gate_since: float | None = None
        self.pacer_onsets: list[tuple[float, float | None]] = []  # (wearer tap, where the rise began)
        self.silent: TwoCheck | None = None
        if self.cfg.labels.shadow_gate_preset:
            from .presets import GATE_PRESETS, apply_preset
            self.silent = TwoCheck(apply_preset(self.cfg, GATE_PRESETS[self.cfg.labels.shadow_gate_preset]).two_check)

    # ------------------------------------------------------------------
    def process(self, window: SensorWindow) -> Decision:
        f = extract(window, self.cfg, self.template, self.pulses)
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
        if c.action.pause_pulse_scoring_during_cue and self.actions.pacer.running:
            # Team 2 day 4: the motor spoils the wrist pulse. Scoring pauses; safety rules keep safety_hr.
            f.hr_ok, f.hrv_ok, f.hrv_blocked_reason = False, False, "cue motor running"
        self._last_features = f
        flags: list[SafetyFlag] = self.safety.per_window(f, self.actions.pacer.running)

        self.activity.push_intensity(now, f.motion_intensity)
        recent = self.activity.recent_intensity(now)

        clear = (now >= self._stressed_until and not self.actions.pacer.running and not after_exercise
                 and int(now // DAY) not in self.ill_days and not self.escalation.active)
        # Team 1, Dec 31: flagged surges never feed the resting baseline. They still go to the
        # drift check below, or a lasting shift (which keeps a surge open) could never be seen.
        flagged = c.baseline.exclude_flagged_surges and self._flagged_now()
        if clear and not flagged and self.detector.state.level == Level.NORMAL:
            if self.baseline.add_calm(f):
                self.trends.add(f)
        elif clear and (self.detector.state.level == Level.RISING or flagged):
            self.baseline.add_drift_sample(f)
        hr_med = self.baseline.median("hr", f)
        self.actions.resting_hr = hr_med
        if c.personalize.pretrain_on_unlabelled and f.hr_ok:
            self.personal.observe_unlabelled(f.as_dict())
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
            acts += self._cue_and_recovery(f, acts, Level.NORMAL, hr_med)
            self._remember(f, None)
            acts += self._labelling(f, None)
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
        self.two_check.min_rise_override = self.levels.threshold(self._hr_sd(f))
        if self.silent is not None:
            # Team 3, Dec 31: the looser preset runs silently and only lists possible episodes
            self.silent.push(f, z.get("hr"), hr_med)
            was = self.silent.gate_open
            if self.silent.gate_only(now) and not was:
                self.surges.add_candidate(now - self.silent.gate_window_s, now, z.get("hr"), f.as_dict(), f.hr)
                if c.shape.rise_slope:
                    self.shape.note("near_miss", now, self.silent.gate_window_s, self.actions.resting_hr)
        if c.two_check.enabled:
            self.two_check.push(f, z.get("hr"), hr_med)
            r2 = self.two_check.step(now, f, self.baseline)
            tc = None if r2 is None else r2.as_dict()
            if tc is not None and tc["passed"] and self.shape.active:
                tc = self._shape_check(now, f, z, tc)

        res = self.detector.step(f, z, hr_elev, heat)
        if res.level == Level.HIGH and self.actions.pacer.running:
            self.safety.pacer_started(now)
        if res.level >= Level.RISING and res.previous == Level.NORMAL:
            self._episode_start_t = now
            self._episode_features = f.as_dict()
            p_ar = self.personal.prob_arousal(self._episode_features)
            self._personal_hold = p_ar is not None and p_ar < 0.5
        if res.level == Level.NORMAL:
            self._personal_hold = False
        flags += self.safety.on_level(res.level, res.previous, now)
        quiet = not self.baseline.offers_allowed(now)
        quiet_reason = None
        two_ok = (not c.two_check.enabled) or self.two_check.passed_recently(now)
        if not quiet and not two_ok:
            quiet, quiet_reason = True, "the two checks have not agreed"
        if not quiet and self._personal_hold:
            # Level 1 only: the personal model never touches Level 2 or a safety message.
            quiet, quiet_reason = True, "personal model: rises like this were usually not arousal for this person"
        cold = c.pulse_quality.enabled and c.pulse_quality.hold_offers_until_learned and f.template_learned is False
        if not quiet and cold:
            # Team 3 15.6 and Team 2 17.1 (Jan 1): no gentle offer until the pulse template has
            # been learned from still minutes. Level 1 only; the safety path is never held.
            quiet, quiet_reason = True, "cold start: no pulse template learned from still minutes yet"
        acts = self.actions.plan(res.level, res.previous, now, f.breathing_rate, flags,
                                 quiet_level1=quiet, quiet_reason=quiet_reason)
        if (c.two_check.enabled and tc is not None and tc["passed"] and res.level == Level.RISING
                and res.previous == Level.RISING and self.baseline.offers_allowed(now) and not self._personal_hold
                and not cold):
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
        acts += self._cue_and_recovery(f, acts, res.level, hr_med)
        raw_z = None
        if f.hr is not None and f.hr_ok and f.signal_grade != "poor":
            raw_z = self.baseline.z("hr", f.hr, f)  # not adjusted for movement, so movement surges show
        self._remember(f, raw_z)
        acts += self._labelling(f, raw_z)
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

    def _shape_check(self, now: float, f: Features, z: dict, tc: dict) -> dict:
        """Team 3 sec 14 (Dec 31): after the gate and the two checks pass, the rise-slope and
        two-signal rules decide between a live offer, the evening list and unknown. They never
        touch the safety path."""
        c = self.cfg
        floor = self.two_check.min_rise_override
        if floor is None:
            floor = c.two_check.gate_min_rise_bpm
        v = self.shape.check(now, self.two_check.gate_window_s, self.actions.resting_hr, float(floor))
        tc = dict(tc, shape=v)
        if v["action"] != LIVE:
            tc["passed"] = False
            self.two_check.last_pass_t = None
            self.shape_holds.append({"t": now, "action": v["action"], "reasons": v["reasons"]})
            if v["action"] == EVENING:
                self.surges.add_candidate(now - self.two_check.gate_window_s, now, z.get("hr"), f.as_dict(), f.hr,
                                          source="slope_hold")
        return tc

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

    def _cue_and_recovery(self, f: Features, acts: list[Action], level: Level, hr_med: float | None) -> list[Action]:
        """Team 1 day 3: watch the cue while it runs, then log the half hour after it."""
        now = f.t_end
        out: list[Action] = []
        cmds = [a.command for a in acts]
        if Command.START_PACER in cmds:
            self._cue_started(now, f)
        elif self.actions.pacer.running and self.cue.started_at is not None:
            stop = self.cue.step(now, f)
            if stop:
                self.actions.pacer.running = False
                out += stop
                if level >= Level.RISING and not self._session_checked:
                    self._session_checked = True
                    out += self.escalation.session_ended(now, f, hr_med)
        if Command.STOP_PACER in cmds or Command.STOP_PACER in [a.command for a in out]:
            merged = any(a.command == Command.PHONE_CHECK_IN and a.params.get("escalation") for a in acts + out)
            self._recovery_started(now, merged)
        if self.recovery is not None:
            prompting = self.escalation.prompting
            out += self.recovery.step(now, f, prompting, merged_prompt=getattr(self, "_recovery_merged", False))
            self._recovery_merged = False
            if self.recovery.done:
                self.recovery_logs.append(self.recovery)
                self.recovery = None
        return out

    def _cue_started(self, now: float, f: Features | None) -> None:
        if self.recovery is not None:  # a second cue began inside the last one's recovery half hour
            self.recovery.done = True
            self.recovery_logs.append(self.recovery)
            self.recovery = None
        self.cue.start(now, f)

    def _recovery_started(self, now: float, merged: bool) -> None:
        self.recovery = RecoveryLog(self.cfg.action, self.cue.started_at, now, stopped_for_rise=self.cue.stopped_for_rise)
        self._recovery_merged = merged
        self.cue.stop()

    def recovery_answer(self, answer: str, now: float) -> None:
        """Answer to a recovery tap: 'calmer', 'about_the_same' or 'worse'."""
        log = self.recovery or (self.recovery_logs[-1] if self.recovery_logs else None)
        if log is not None:
            log.answer(now, answer)

    # ---- Pan-Tompkins ideas (Teams 1 and 3, Dec 31) ------------------------------
    def _hr_sd(self, f: Features) -> float | None:
        st = self.baseline.stat("hr", f)
        return None if st is None else self.cfg.baseline.mad_to_sd * st.mad

    def _flagged_now(self) -> bool:
        return (self.two_check.gate_open or self.surges._open is not None
                or (self.silent is not None and self.silent.gate_open))

    def _remember(self, f: Features, raw_z: float | None) -> None:
        a = self.cfg.adaptive
        now = f.t_end
        self.history.append((now, f.hr if f.hr_ok else None, raw_z, f.as_dict()))
        self.shape.log.push(f)
        keep = max(a.lookback_s, a.searchback_s) + 60.0
        while self.history and self.history[0][0] < now - keep:
            self.history.popleft()
        open_now = self.two_check.gate_open or (self.silent is not None and self.silent.gate_open)
        if open_now and self._gate_since is None:
            self._gate_since = now
        elif not open_now and self._gate_since is not None:
            self.gate_spans.append((self._gate_since, now))
            self._gate_since = None
        self.gate_spans = [g for g in self.gate_spans if g[1] >= now - 2 * DAY]

    def gate_opened_between(self, t0: float, t1: float) -> bool:
        spans = self.gate_spans + ([(self._gate_since, float("inf"))] if self._gate_since is not None else [])
        return any(a <= t1 and t0 <= b for a, b in spans)

    def _rise_since(self, t0: float, now: float) -> float | None:
        rest = self.actions.resting_hr
        hrs = [h for t, h, _, _ in self.history if t0 <= t <= now and h is not None]
        return None if rest is None or not hrs else float(max(hrs) - rest)

    def _finish_label(self, lab, rise: float | None, onset_t: float | None, t0: float, t1: float, *,
                      two_candidates: bool = False, answer_s: float | None = None, auto: bool = False) -> None:
        """Record the onset, rise and whether the gate opened, then let LevelRules decide whether the
        label moves a level (Team 1 day 5, Team 3 14.5)."""
        a = self.cfg.adaptive
        lab.onset_t, lab.rise_bpm = onset_t, rise
        lab.gate_opened = self.gate_opened_between(t0 - a.gate_match_before_s, t1)
        lab.day = int(lab.episode_t // DAY)
        if answer_s is not None and answer_s < a.min_answer_s:
            lab.low_confidence = True
        counted = any(x.confirmed or (x.level_note or "").startswith(("confirmed", "waiting for the day"))
                      for x in self.label_log.same_episode(lab))
        lab._two_candidates = two_candidates
        onset, unclear = None, False
        if self.cfg.shape.rise_slope and lab.choice == "sudden_fear":
            # Team 3 (Jan 1): fast or slow comes from heart rate only
            prof = self.shape.profile(lab.episode_t, self.two_check.gate_window_s, self.actions.resting_hr)
            onset, unclear = prof.onset, bool(prof.drift_held)
        self.level_rules.consider(lab, rise, two_candidates=two_candidates, already_counted=counted, auto=auto,
                                  onset=onset, onset_unclear=unclear)
        self._after_level_rules(lab)

    def _after_level_rules(self, lab) -> None:
        if lab.confirmed and self.cfg.shape.rise_slope:
            self.shape.note("episode", lab.episode_t, self.two_check.gate_window_s, self.actions.resting_hr, lab.day)

    def hr_gate_report(self) -> dict:
        """Team 3, Dec 31: after 5-10 confirmed episodes, whether the heart-rate gate works for this person."""
        from .labels import WEARER_SOURCES
        rep = gate_report([x for x in self.label_log.labels if x.source in WEARER_SOURCES], self.cfg.adaptive)
        f = self._last_features
        rep["levels"] = self.levels.as_dict()
        rep["threshold_bpm"] = self.levels.threshold(self._hr_sd(f) if f else None)
        return rep

    # ---- labelling (Team 1 Phase B day 4) ------------------------------------
    def _labelling(self, f: Features, hr_z: float | None) -> list[Action]:
        lc = self.cfg.labels
        now = f.t_end
        s = self.surges.push(now, hr_z, f.motion, bool(f.asleep), f.as_dict(), f.hr if f.hr_ok else None)
        if s is not None and s.explained_by is not None and lc.auto_labels:
            lab = self.label_log.add(s.t0, now, s.explained_by, "auto_motion" if s.explained_by == "body" else "auto_sleep")
            s.label_id = lab.id
            if s.explained_by == "body":
                rest = self.actions.resting_hr
                rise = None if s.peak_hr is None or rest is None else float(s.peak_hr - rest)
                self._finish_label(lab, rise, s.t0, s.t0, s.t1, auto=True)
            if lc.auto_labels_train and lab.choice in MODEL_CHOICES and s.features:
                self.labels.add(s.t0, s.features, lab.choice)
                self.personal.update(self.labels.rows)
        # a day's ordinary answers count once no panic label can still arrive for it
        self.level_rules.close_days_before(int((now - self.cfg.adaptive.max_delay_h * 3600.0) // DAY))
        hour = f.hour_of_day if f.hour_of_day is not None else (now % 86400.0) / 3600.0
        if self.evening.due(now, hour, not f.asleep):
            self.evening.review(now)
            pending = [x for x in self.symptoms_for_evening if x.built_fast is None and x.symptom_count is None]
            act = self.evening.build(now, hour, self.surges, pending)
            if act is not None:
                self.symptoms_for_evening = []
            return [] if act is None else [act]
        return []

    def evening_answer(self, surge_id: int, choice: str, now: float, answer_s: float | None = None,
                       body_detail: str | None = None) -> list[Action]:
        """The wearer's tap for one moment in the evening check. Returns any symptom questions.
        answer_s: seconds the wearer spent on the screen (under min_answer_s is low-confidence)."""
        s = self.surges.get(surge_id)
        lab = self.label_log.add(s.t0, now, choice, "evening_check", self.cfg.adaptive.episode_merge_s)
        lab.body_detail = body_detail if lab.choice == "body" else None
        s.label_id = lab.id
        rest = self.actions.resting_hr
        rise = None if s.peak_hr is None or rest is None else float(s.peak_hr - rest)
        self._finish_label(lab, rise, s.t0, s.t0, s.t1, answer_s=answer_s)
        self.evening.answered(surge_id)
        if lab.choice in MODEL_CHOICES and s.features:
            self.labels.add(s.t0, s.features, lab.choice)
            self.personal.update(self.labels.rows)
        return self.label_log.symptom_questions(lab)

    def label_symptoms(self, label_id: int, answers: dict) -> list[Action]:
        """Answers to the skippable symptom questions (built_fast, symptoms, strength). The label is
        then weighed again for the two levels. Returns the 9-1-1 line when chest pain or trouble
        breathing was tapped."""
        lab = self.label_log.add_symptoms(label_id, answers)
        counted = any(x.confirmed for x in self.label_log.same_episode(lab))
        if not lab.confirmed:
            self.level_rules.consider(lab, lab.rise_bpm, onset=lab.onset_kind, onset_unclear=lab.onset_unclear,
                                      two_candidates=getattr(lab, "_two_candidates", False),
                                      already_counted=counted)
            self._after_level_rules(lab)
        return self.label_log.safety_line(lab)

    def label_progress(self) -> dict:
        """Progress toward the labels the personal model needs (Team 1 day 4)."""
        return self.label_log.progress(self.cfg.personalize.min_labelled_events)

    def set_vibration_strength(self, x: float) -> float:
        return self.actions.set_strength(x)

    # ---- wearer input ----------------------------------------------------
    def answer(self, answer: str, now: float) -> None:
        """One-tap check-in answer: 'stressed', 'fine' or 'exercising'. Becomes a label."""
        t0 = self._episode_start_t if self._episode_start_t is not None else now
        lab = self.label_log.add(t0, now, answer, "check_in")
        on = find_onset(self.history, now, self.cfg.adaptive)
        self._finish_label(lab, self._rise_since(on if on is not None else t0, now), on, on if on is not None else t0, now)
        self.labels.add(now, self._label_features(), answer)
        self.personal.update(self.labels.rows)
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
        # Team 3, Dec 31: look back up to an hour at a lower threshold to mark where the rise began
        on = find_onset(self.history, now, self.cfg.adaptive)
        self.pacer_onsets.append((now, on))
        act.params["onset_t"] = on
        self._cue_started(now, self._last_features)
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
        st = self.escalation.state
        if st.stage.value == "not_yet" and st.screen == "second_session":
            self.escalation.offer_answer(True, now)
        return self.user_start_breathing(now)

    def responded(self, now: float, how: str = "tap") -> list[Action]:
        """Any tap (or a wrist turn) during the responsiveness check, no answer or the countdown
        (Team 1, Jan 1). Leads to the not-yet screens."""
        return self.escalation.responded(now, self._last_features, how=how)

    def offer_answer(self, accepted: bool, now: float) -> list[Action]:
        """The wearer's answer on the not-yet screen on show (extra round, contact, 988, call button)."""
        if accepted and self.escalation.state.screen == "second_session":
            return [self.accept_second_session(now)]
        return self.escalation.offer_answer(accepted, now)

    def contact_requested(self, now: float) -> list[Action]:
        return self.escalation.contact_requested(now)

    def cancel_countdown(self, now: float) -> list[Action]:
        return self.escalation.cancel_countdown(now)

    def call_button_pressed(self, now: float) -> list[Action]:
        return self.escalation.call_button_pressed(now)

    # ---- labels (Team 1 Phase B day 2) ---------------------------------------
    def label(self, label: str, now: float, started: str | None = None, answer_s: float | None = None) -> list[Action]:
        """One-tap label after an episode, in the one format (Team 1 day 4). Older keys are
        accepted and stored as their new choice.

        Team 1 day 5 (Dec 31): the live tap asks "When did it start?" first (started: just_now,
        5_min, 15_min or 30_min_or_more). The wearer's start time is matched against the rises of
        the last 30 minutes; when two rises fit, the label is kept as a record and moves neither
        level. A panic tap offers the breathing pacer at once and leaves the symptom questions to
        the evening (labels.symptoms_in_evening); otherwise they are returned now."""
        choice = canonical(label)  # raises on an unknown label
        if choice == "sleep":
            raise ValueError("'sleep' is only set automatically")
        starts = dict(STARTED_OPTIONS)
        if started is not None and started not in starts:
            raise ValueError(f"unknown start time: {started}")
        a = self.cfg.adaptive
        on = find_onset(self.history, now, a)
        t0 = self._episode_start_t if self._episode_start_t is not None else (on if on is not None else now)
        feats = self._label_features()
        near = None
        two = False
        stated = None if started is None else now - starts[started]
        offered = any(now - t < a.searchback_s for t in self.actions.offers)
        if choice == "sudden_fear" and not offered:
            # Team 1, Dec 31 (Pan-Tompkins' searchback): a reported episode with no offer keeps
            # the near-miss of the last 30 minutes as its example: the one that fits the wearer's
            # own start time when they gave one, else the biggest
            spans = rise_stretches(self.history, now, a.searchback_s, a.lookback_z, a.lookback_gap_s)
            if stated is not None and spans:
                fit = match_stated_start(spans, stated, started == "30_min_or_more", a.match_tolerance_s)
                two = len(fit) > 1
                if len(fit) == 1:
                    near = fit[0]["row"]
            if near is None and not two:
                cand = [r for r in self.history if now - a.searchback_s <= r[0] <= now and r[2] is not None]
                if cand:
                    near = max(cand, key=lambda r: r[2])
            if near is not None:
                feats = near[3]
                if self._episode_start_t is None:
                    t0 = near[0] if on is None else min(on, near[0])
        lab = self.label_log.add(t0, now, label, "after_episode", a.episode_merge_s)
        lab.searchback = near is not None
        lab.stated_start_t = stated
        self._finish_label(lab, self._rise_since(on if on is not None else t0, now), on, on if on is not None else t0, now,
                           two_candidates=two, answer_s=answer_s)
        self.labels.add(now, feats, choice)
        self.personal.update(self.labels.rows)
        if label == "exercise":
            self.detector.on_answer("exercising", now)
        if choice == "sudden_fear" and self.cfg.labels.symptoms_in_evening:
            self.symptoms_for_evening.append(lab)
            out = [Action(Command.PHONE_MESSAGE, {"message_id": "live_tap_logged", "label_id": lab.id})]
            if not self.actions.pacer.running:
                out.append(Action(Command.PHONE_OFFER_BREATHING, {"message_id": "offer_breathing_tap",
                                                                   "reason": "panic_tap"}))
            return out
        return self.label_log.symptom_questions(lab)

    def _label_features(self) -> dict:
        """A label describes the episode, so it keeps the features from the episode's start."""
        if self._episode_features is not None:
            return self._episode_features
        f = self._last_features
        return f.as_dict() if f else {}

    def mark_ill_day(self, day_start_t: float) -> None:
        """The wearer marked a day as ill: it leaves the baseline (Team 3 12.3)."""
        d = int(day_start_t // DAY)
        self.ill_days.add(d)
        self.baseline.drop_day(d)

    def user_stop_breathing(self, now: float) -> Action:
        act = self.actions.user_stop()
        self._recovery_started(now, merged=False)
        return act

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
