"""Haptic action layer (Team 3 6.5; Team 2 touch-therapy review).

What the loop is allowed to do on its own is kept small and reversible, so a
wrong guess costs little (Team 1 'When the closed loop guesses wrong'):
  * RISING: one gentle tap and an offer to breathe, or silent logging.
  * HIGH:   start the haptic breathing pacer at once and check in on the phone.
  * Nothing is ever sent to another person automatically.
  * The wearer can always stop the pacer with one tap.

Pacer: 6 breaths per minute, 4 s in and 6 s out, at least 5 minutes. One 5-20
minute session at that pace raised RMSSD strongly in 59 adults (You 2021);
a vibrotactile pacer reduced anxiety under a cognitive stressor (Miri 2020,
personalised 5-9 breaths/min); breathwork lowered stress g = -0.35 (Fincham
2023, no panic trials). Team 1: there is no trial evidence that breathing
stops an attack in progress, so it is offered as low-risk help, not a cure.

Recovery is judged on HR, not HRV, because paced breathing raises HRV by
itself (You 2021; Team 3 failure #13). The detector's exit uses the stress
score, and the HR term dominates once the pacer runs; see open questions.

'step_down' mode (open question to Team 1): start near the wearer's current
breathing rate and slow by 1 breath/min each minute down to 6, since syncing
gets harder under a stressor (PIV, Miri 2020).

Phase B day 3 (Team 1): the pacer's pulse runs about 20% below the wearer's
resting heart rate (action.pacer_pulse_frac_of_resting_hr; slow haptic
heartbeat, Costa et al.), breathing near 6 a minute without asking for deep
breaths, 5 minutes a session. Team 1 also found that feeling calmer often comes
before heart rate drops, and that a 5-minute session did as well as 20.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .config import ActionConfig
from .messages import CHECK_IN_OPTIONS, LABEL_OPTIONS, RED_FLAG_QUESTIONS
from .records import Action, Command, Level, SafetyFlag


@dataclass
class PacerState:
    running: bool = False
    started_at: float | None = None
    stopped_by_user: bool = False


class ActionLayer:
    """v0.2 additions:
      * gentle offers (Level 1) are capped at action.max_gentle_offers_per_week
        (Team 3 11.3 and 12.4; disputed, the PI and Team 1 decide). Beyond the
        cap a rise is logged only. Pacer starts at Level 2 are not capped.
      * after a flagged episode ends, one optional label tap (Team 1 Phase B
        day 2): sudden fear, dizzy or short of air, stress, exercise or
        something else. These labels feed the per-person calibration path.
      * a safety flag whose message_id is "log_only" is logged, not shown.
    """

    def __init__(self, cfg: ActionConfig):
        self.cfg = cfg
        self.pacer = PacerState()
        self.offers: deque = deque(maxlen=64)
        self.offered_this_episode = False
        self.resting_hr: float | None = None  # set by the pipeline from the baseline, for the pacer pulse
        self.strength = self._clamp(cfg.vibration_strength)  # Team 1 day 4: the wearer can change it

    def _clamp(self, x: float) -> float:
        c = self.cfg
        return float(min(c.vibration_strength_max, max(c.vibration_strength_min, x)))

    def set_strength(self, x: float) -> float:
        """The wearer's vibration strength, 0 to 1 of the motor's range, kept inside the allowed range."""
        self.strength = self._clamp(float(x))
        return self.strength

    def offers_this_week(self, now: float) -> int:
        return sum(1 for t in self.offers if now - t < 7 * 86400.0)

    def pacer_params(self, breathing_rate: float | None) -> dict:
        p = self._pacer_params(breathing_rate)
        r = self.resting_hr
        p["pulse_bpm"] = None if r is None else round(self.cfg.pacer_pulse_frac_of_resting_hr * r, 1)
        p["breathing_wording"] = "slow, never deep"  # Team 1: never ask for deep or big breaths
        p["strength"] = self.strength
        return p

    def _pacer_params(self, breathing_rate: float | None) -> dict:
        c = self.cfg
        if c.pacer_mode == "ramp":  # Team 2 breathing cue v0.1 (lab only)
            if breathing_rate:
                start = breathing_rate * (1.0 - c.pacer_start_below_frac)
            else:
                start = c.pacer_start_default_bpm
            start = float(min(c.pacer_start_max_bpm, max(c.pacer_floor_bpm, start)))
            target = max(c.pacer_floor_bpm, min(c.pacer_target_bpm, start))
            return {"mode": "ramp", "start_bpm": round(start, 2), "target_bpm": target,
                    "step_bpm_per_min": c.pacer_step_bpm_per_min, "floor_bpm": c.pacer_floor_bpm,
                    "inhale_exhale_ratio": 1.0, "hold_s": 0.0, "inhale": "rise", "exhale": "fall",
                    "turn_gap_ms": c.pacer_turn_gap_ms, "motor": c.pacer_motor, "min_minutes": c.pacer_min_minutes,
                    "lab_only": True}
        if c.pacer_mode == "step_down":
            start = max(c.pacer_target_bpm, min(breathing_rate or 12.0, 20.0))
            return {"mode": "step_down", "start_bpm": start, "target_bpm": c.pacer_target_bpm,
                    "step_bpm_per_min": c.pacer_step_bpm_per_min, "inhale_exhale_ratio": c.pacer_inhale_s / c.pacer_exhale_s,
                    "min_minutes": c.pacer_min_minutes}
        return {"mode": "fixed", "inhale_s": c.pacer_inhale_s, "exhale_s": c.pacer_exhale_s, "min_minutes": c.pacer_min_minutes}

    def plan(self, level: Level, previous: Level, now: float, breathing_rate: float | None,
             safety: list[SafetyFlag], quiet_level1: bool = False, quiet_reason: str | None = None) -> list[Action]:
        c = self.cfg
        out: list[Action] = []

        if level == Level.HIGH and previous != Level.HIGH:
            if not self.pacer.running:
                out.append(self._start_pacer(now, breathing_rate))
            out.append(Action(Command.PHONE_MESSAGE, {"message_id": "pacer_started", "urgent": False}))
            out.append(Action(Command.PHONE_CHECK_IN, {"message_id": "check_in", "options": list(CHECK_IN_OPTIONS)}))
        elif level == Level.RISING and previous == Level.NORMAL:
            if quiet_level1:
                out.append(Action(Command.LOG_ONLY, {"event": "rising", "reason": quiet_reason} if quiet_reason else {"event": "rising"}))
            else:
                out += self.gentle_offer(now)

        if level == Level.NORMAL and previous == Level.HIGH and self.pacer.running:
            minutes = (now - (self.pacer.started_at or now)) / 60.0
            if minutes >= c.pacer_min_minutes:
                out.append(self._stop_pacer())
                out.append(Action(Command.PHONE_MESSAGE, {"message_id": "post_episode", "minutes": round(minutes), "urgent": False}))
        if level == Level.NORMAL and (previous == Level.HIGH or (previous == Level.RISING and self.offered_this_episode)):
            out.append(self.label_tap())
            self.offered_this_episode = False

        for flag in safety:
            if flag.rule == "red_flag_question":
                # One question per screen, symptoms first (Team 1 Day 2 review).
                out.append(Action(Command.PHONE_RED_FLAG_QUESTION, {
                    "message_id": flag.message_id, "urgent": flag.urgent, "rule": flag.rule,
                    "questions": [{"key": k, "message_id": m} for k, m in RED_FLAG_QUESTIONS],
                    "one_at_a_time": True,
                }))
            elif flag.message_id == "log_only":
                out.append(Action(Command.LOG_ONLY, {"event": flag.rule}))
            else:
                out.append(Action(Command.PHONE_MESSAGE, {"message_id": flag.message_id, "urgent": flag.urgent, "rule": flag.rule}))
        return out

    def gentle_offer(self, now: float) -> list[Action]:
        """One gentle tap and an offer to breathe, unless silent or over the weekly limit."""
        c = self.cfg
        cap = c.max_gentle_offers_per_week
        if self.offered_this_episode:
            return []
        if c.level1_silent:
            return [Action(Command.LOG_ONLY, {"event": "rising"})]
        if c.offer_lockout_s and self.offers and now - self.offers[-1] < c.offer_lockout_s:
            # Team 1, Dec 31 (Pan-Tompkins' refractory period): the same episode gets one offer
            return [Action(Command.LOG_ONLY, {"event": "rising", "reason": "same episode: an offer was made in the last 30 min"})]
        if cap is not None and self.offers_this_week(now) >= cap:
            return [Action(Command.LOG_ONLY, {"event": "rising", "reason": "weekly gentle-offer limit"})]
        self.offers.append(now)
        self.offered_this_episode = True
        return [Action(Command.HAPTIC_TAP, {"gentle": True, "strength": self.strength}),
                Action(Command.PHONE_OFFER_BREATHING, {"message_id": "offer_breathing"}),
                Action(Command.PHONE_CHECK_IN, {"message_id": "check_in", "options": list(CHECK_IN_OPTIONS)})]

    @staticmethod
    def label_tap() -> Action:
        return Action(Command.PHONE_LABEL_TAP, {"message_id": "label_tap", "options": [k for k, _ in LABEL_OPTIONS], "optional": True})

    def stop_for_check_in(self) -> Action:
        """Escalation step 1: the session has run its length; stop and check in."""
        return self._stop_pacer()

    def tick(self, level: Level, now: float) -> list[Action]:
        """Stop a pacer that has run its minimum once the level is back to normal."""
        if self.pacer.running and level == Level.NORMAL and self.pacer.started_at is not None:
            if (now - self.pacer.started_at) / 60.0 >= self.cfg.pacer_min_minutes:
                return [self._stop_pacer()]
        return []

    def user_start(self, now: float, breathing_rate: float | None = None) -> Action:
        """The wearer's one-tap start (Team 3 day 4: always on). Never counted as an offer."""
        if not self.cfg.wearer_pacer_button:
            raise RuntimeError("the wearer's start-pacer button is switched off in this config")
        act = self._start_pacer(now, breathing_rate)
        act.params["started_by"] = "wearer"
        return act

    def user_stop(self) -> Action:
        self.pacer.stopped_by_user = True
        return self._stop_pacer()

    def _start_pacer(self, now: float, breathing_rate: float | None) -> Action:
        self.pacer = PacerState(running=True, started_at=now)
        return Action(Command.START_PACER, {**self.pacer_params(breathing_rate), "started_by": "model"})

    def _stop_pacer(self) -> Action:
        self.pacer.running = False
        return Action(Command.STOP_PACER, {})


def ramp_schedule(params: dict) -> list[dict]:
    """Minute-by-minute plan for the ramp cue (Team 2 v0.1): the rate, and each breath's
    inhale (vibration rising) and exhale (falling), equal in length, with the turn gap
    taken out of each half. No holds."""
    if params.get("mode") != "ramp":
        raise ValueError("ramp_schedule needs ramp-mode pacer params")
    out = []
    rate = params["start_bpm"]
    gap = params["turn_gap_ms"] / 1000.0
    for minute in range(int(round(params["min_minutes"]))):
        cycle = 60.0 / rate
        half = cycle / 2.0
        out.append({"minute": minute, "bpm": round(rate, 2), "inhale_s": round(half - gap, 3),
                    "exhale_s": round(half - gap, 3), "gap_s": gap, "hold_s": 0.0})
        rate = max(params["target_bpm"], params["floor_bpm"], rate - params["step_bpm_per_min"])
    return out
