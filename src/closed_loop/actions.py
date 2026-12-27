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
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import ActionConfig
from .messages import CHECK_IN_OPTIONS, RED_FLAG_QUESTIONS
from .records import Action, Command, Level, SafetyFlag


@dataclass
class PacerState:
    running: bool = False
    started_at: float | None = None
    stopped_by_user: bool = False


class ActionLayer:
    def __init__(self, cfg: ActionConfig):
        self.cfg = cfg
        self.pacer = PacerState()

    def pacer_params(self, breathing_rate: float | None) -> dict:
        c = self.cfg
        if c.pacer_mode == "step_down":
            start = max(c.pacer_target_bpm, min(breathing_rate or 12.0, 20.0))
            return {"mode": "step_down", "start_bpm": start, "target_bpm": c.pacer_target_bpm,
                    "step_bpm_per_min": c.pacer_step_bpm_per_min, "inhale_exhale_ratio": c.pacer_inhale_s / c.pacer_exhale_s,
                    "min_minutes": c.pacer_min_minutes}
        return {"mode": "fixed", "inhale_s": c.pacer_inhale_s, "exhale_s": c.pacer_exhale_s, "min_minutes": c.pacer_min_minutes}

    def plan(self, level: Level, previous: Level, now: float, breathing_rate: float | None,
             safety: list[SafetyFlag], quiet_level1: bool = False) -> list[Action]:
        c = self.cfg
        out: list[Action] = []

        if level == Level.HIGH and previous != Level.HIGH:
            if not self.pacer.running:
                out.append(self._start_pacer(now, breathing_rate))
            out.append(Action(Command.PHONE_MESSAGE, {"message_id": "pacer_started", "urgent": False}))
            out.append(Action(Command.PHONE_CHECK_IN, {"message_id": "check_in", "options": list(CHECK_IN_OPTIONS)}))
        elif level == Level.RISING and previous == Level.NORMAL:
            if c.level1_silent or quiet_level1:
                out.append(Action(Command.LOG_ONLY, {"event": "rising"}))
            else:
                out.append(Action(Command.HAPTIC_TAP, {"gentle": True}))
                out.append(Action(Command.PHONE_OFFER_BREATHING, {"message_id": "offer_breathing"}))
                out.append(Action(Command.PHONE_CHECK_IN, {"message_id": "check_in", "options": list(CHECK_IN_OPTIONS)}))

        if level == Level.NORMAL and previous == Level.HIGH and self.pacer.running:
            minutes = (now - (self.pacer.started_at or now)) / 60.0
            if minutes >= c.pacer_min_minutes:
                out.append(self._stop_pacer())
                out.append(Action(Command.PHONE_MESSAGE, {"message_id": "post_episode", "minutes": round(minutes), "urgent": False}))

        for flag in safety:
            if flag.rule == "red_flag_question":
                # One question per screen, symptoms first (Team 1 Day 2 review).
                out.append(Action(Command.PHONE_RED_FLAG_QUESTION, {
                    "message_id": flag.message_id, "urgent": flag.urgent, "rule": flag.rule,
                    "questions": [{"key": k, "message_id": m} for k, m in RED_FLAG_QUESTIONS],
                    "one_at_a_time": True,
                }))
            else:
                out.append(Action(Command.PHONE_MESSAGE, {"message_id": flag.message_id, "urgent": flag.urgent, "rule": flag.rule}))
        return out

    def tick(self, level: Level, now: float) -> list[Action]:
        """Stop a pacer that has run its minimum once the level is back to normal."""
        if self.pacer.running and level == Level.NORMAL and self.pacer.started_at is not None:
            if (now - self.pacer.started_at) / 60.0 >= self.cfg.pacer_min_minutes:
                return [self._stop_pacer()]
        return []

    def user_start(self, now: float, breathing_rate: float | None = None) -> Action:
        return self._start_pacer(now, breathing_rate)

    def user_stop(self) -> Action:
        self.pacer.stopped_by_user = True
        return self._stop_pacer()

    def _start_pacer(self, now: float, breathing_rate: float | None) -> Action:
        self.pacer = PacerState(running=True, started_at=now)
        return Action(Command.START_PACER, self.pacer_params(breathing_rate))

    def _stop_pacer(self) -> Action:
        self.pacer.running = False
        return Action(Command.STOP_PACER, {})
