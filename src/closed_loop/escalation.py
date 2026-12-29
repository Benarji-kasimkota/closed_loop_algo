"""The emergency step after a pacer session (Feasibility Report, proposed design).

The PI asked on Dec 27 for a 9-1-1 step when the person does not relax after
the haptic session, sending location, current heart rate and whether they are
conscious. Team 3 designed it with Teams 1 and 2; this module codes that
design. EVERY TIME AND NUMBER IS A PLACEHOLDER (config.EscalationConfig, all
needs-review), and the automatic call is also a legal question, so it is OFF
by default (escalation.auto_call = False).

  1. A pacer session ends (escalation.session_s) while arousal is still flagged.
  2. Check-in: calm words, one large tap or a wrist turn, no fast vibration.
     "Settled" = the person says yes AND heart rate has moved back toward their
     own baseline. No answer counts as not settled. Heart rate alone never
     decides, because about half of attacks bring no heart-rate rise.
     Phase B day 3 (Team 1): the tap comes first, then heart rate must be
     trending toward baseline (flat or falling over the last 5 minutes and no
     higher than at the session start). It does not have to be back within 10
     minutes (escalation.settle_rule "tap_then_trend"; v0.2's share-of-the-rise
     rule is "fraction").
  3. Answers "not better": offer a second session and a message to the trusted
     contact, then show the call button. A person who can answer decides for
     themselves; nothing is called automatically.
  4. No answer to two prompts:
       * no hard sign -> message the trusted contact (if they consented at
         setup) and keep prompting;
       * hard sign (>= 150 bpm at rest, or a lost pulse while the watch is on
         the wrist) and about a minute without movement -> a loud 30 s
         countdown with a cancel button.
  5. Countdown ends:
       * auto_call on  -> CALL_EMERGENCY, and message the trusted contact, with
         location, current heart rate with its signal grade, and the words
         "did not answer two prompts";
       * auto_call off -> message the trusted contact and show a large call
         button (the default until the legal question is answered; the parts
         list notes that phone apps cannot place 9-1-1 calls by themselves).
     Nothing ever says "unconscious": a watch cannot sense consciousness.

Other rules:
  * Chest pain, breathing trouble or fainting keep their own path in safety.py,
    at any heart rate; this module never replaces it.
  * Sleep: the check-in runs only while awake and while heart rate is still
    high. A person who falls asleep after the pacer is not prompted.
  * The call button is framed as for medical emergencies, shown only from step
    3, and every press is logged for review (Team 1: a button pressed to feel
    safe can keep the fear going).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from enum import Enum

from .config import EscalationConfig, SafetyConfig
from .records import Action, Command, Features, MotionClass, UserProfile


class Stage(str, Enum):
    IDLE = "idle"
    WAIT_AWAKE = "wait_awake"
    CHECK_IN = "check_in"
    OFFERED = "offered"  # answered "not better": second session, contact, call button
    NO_ANSWER = "no_answer"
    COUNTDOWN = "countdown"
    ENDED = "ended"  # countdown ran out; waits for any answer


DID_NOT_ANSWER = "did not answer two prompts"


@dataclass
class EscalationState:
    stage: Stage = Stage.IDLE
    hr_at_session_start: float | None = None
    prompts_sent: int = 0
    last_prompt_t: float | None = None
    contact_messaged: bool = False
    countdown_started: float | None = None
    last_moved_t: float = float("-inf")
    call_button_shown: bool = False
    log: list = field(default_factory=list)  # (t, event, details) for review
    hr_hist: deque = field(default_factory=lambda: deque(maxlen=720))  # (t, hr) from usable windows


class Escalation:
    def __init__(self, cfg: EscalationConfig, safety: SafetyConfig, profile: UserProfile):
        self.cfg = cfg
        self.safety = safety
        self.profile = profile
        self.state = EscalationState()

    # ---- helpers -----------------------------------------------------------
    def _log(self, now: float, event: str, **details) -> None:
        self.state.log.append((now, event, details))

    @property
    def active(self) -> bool:
        return self.state.stage not in (Stage.IDLE,)

    def _rate(self, f: Features | None) -> float | None:
        if f is None:
            return None
        return f.safety_hr if f.safety_hr is not None else (f.hr if f.hr_ok else None)

    def _payload(self, f: Features | None) -> dict:
        r = self._rate(f)
        return {"location": "attached_by_phone", "hr": None if r is None else round(r),
                "hr_grade": f.signal_grade if f is not None else "unknown", "note": DID_NOT_ANSWER}

    def _prompt(self, now: float) -> Action:
        st = self.state
        st.prompts_sent += 1
        st.last_prompt_t = now
        mid = "pacer_check_in" if st.prompts_sent == 1 else "pacer_check_in_again"
        self._log(now, "prompt", n=st.prompts_sent)
        return Action(Command.PHONE_CHECK_IN, {"message_id": mid, "options": ["better", "not_better"],
                                               "input": "one_large_tap_or_wrist_turn", "haptic": "slow", "escalation": True})

    def hard_sign(self, f: Features) -> bool:
        if f.motion != MotionClass.STILL:
            return False
        r = self._rate(f)
        if r is not None and r >= self.cfg.hard_sign_hr_bpm:
            return True
        lost = f.on_wrist is True and f.safety_hr is None and f.n_beats < self.safety.safety_hr_min_beats
        return bool(lost)

    def hr_slope(self, now: float) -> float | None:
        """Heart-rate slope over the last settle_trend_window_s, in bpm per minute (None with < 3 points)."""
        w = self.cfg.settle_trend_window_s
        pts = [(t, h) for t, h in self.state.hr_hist if now - w <= t <= now]
        if len(pts) < 3 or pts[-1][0] - pts[0][0] < w / 3:
            return None
        tt = np.array([t for t, _ in pts]) / 60.0
        return float(np.polyfit(tt - tt[0], [h for _, h in pts], 1)[0])

    def settled(self, f: Features | None, hr_baseline: float | None) -> bool:
        """Is heart rate backing the wearer's "better" tap? (The tap itself is checked by the caller.)

        tap_then_trend (Team 1 day 3): heart rate no higher than at the session start and, where a
        trend can be read, flat or falling. fraction (v0.2): a share of the rise must be gone.
        """
        r, start = self._rate(f), self.state.hr_at_session_start
        if self.cfg.settle_rule == "tap_then_trend":
            if r is None or start is None:
                return False
            if hr_baseline is not None and r <= hr_baseline:
                return True
            slope = self.hr_slope(f.t_end) if f is not None else None
            return r <= start and (slope is None or slope <= self.cfg.settle_max_slope_bpm_per_min)
        if r is None or start is None or hr_baseline is None:
            return False
        rise = start - hr_baseline
        if rise <= 0:
            return r <= start
        return (start - r) >= self.cfg.settle_toward_baseline_frac * rise

    # ---- entry points ------------------------------------------------------
    def start_session(self, now: float, f: Features | None) -> None:
        """Called when a pacer session starts (automatic or by the wearer)."""
        if self.state.stage in (Stage.IDLE, Stage.OFFERED):
            self.state.hr_at_session_start = self._rate(f)
            self._log(now, "session_start", hr=self.state.hr_at_session_start)

    def session_ended(self, now: float, f: Features | None, hr_baseline: float | None) -> list[Action]:
        """A pacer session reached its length while arousal is still flagged."""
        st = self.state
        if st.stage in (Stage.NO_ANSWER, Stage.COUNTDOWN, Stage.ENDED):
            return []
        st.prompts_sent = 0
        if f is not None and f.asleep and self.cfg.check_in_only_awake:
            st.stage = Stage.WAIT_AWAKE
            self._log(now, "asleep_after_session")
            return []
        st.stage = Stage.CHECK_IN
        return [self._prompt(now)]

    def answer(self, better: bool, now: float, f: Features | None, hr_baseline: float | None) -> list[Action]:
        st = self.state
        out: list[Action] = []
        if st.stage == Stage.COUNTDOWN:
            out += self.cancel_countdown(now)
        self._log(now, "answer", better=better)
        st.prompts_sent = 0
        if better and self.settled(f, hr_baseline):
            self._log(now, "settled")
            self.reset()
            return out
        if better:
            # Says better but heart rate has not come back: no pressure, the safety rules keep running.
            out.append(Action(Command.OFFER_SECOND_SESSION, {"message_id": "second_session_offer", "optional": True}))
            self.reset()
            return out
        st.stage = Stage.OFFERED
        out.append(Action(Command.OFFER_SECOND_SESSION, {"message_id": "second_session_offer"}))
        if self.profile.trusted_contact_consented:
            out.append(Action(Command.OFFER_CONTACT_MESSAGE, {"message_id": "contact_offer"}))
        out.append(self._show_call_button(now))
        return out

    def contact_requested(self, now: float) -> list[Action]:
        """The wearer tapped yes on the contact offer."""
        self._log(now, "contact_requested")
        if not self.profile.trusted_contact_consented:
            return []
        return [Action(Command.MESSAGE_TRUSTED_CONTACT, {"message_id": "contact_wearer_asked", "location": "attached_by_phone"})]

    def call_button_pressed(self, now: float) -> list[Action]:
        """Every press is logged for review (Team 1). The phone dials with the person on the line."""
        self._log(now, "call_button_pressed")
        return [Action(Command.CALL_EMERGENCY, {"by_wearer": True})]

    def cancel_countdown(self, now: float) -> list[Action]:
        st = self.state
        if st.stage != Stage.COUNTDOWN:
            return []
        self._log(now, "countdown_cancelled")
        st.stage = Stage.CHECK_IN
        st.countdown_started = None
        st.prompts_sent = 0
        return [Action(Command.STOP_COUNTDOWN, {"message_id": "countdown_cancelled"})]

    def reset(self) -> None:
        log, hist = self.state.log, self.state.hr_hist
        self.state = EscalationState(log=log, hr_hist=hist)

    # ---- every window --------------------------------------------------------
    def tick(self, now: float, f: Features, hr_baseline: float | None, still_flagged: bool) -> list[Action]:
        c, st = self.cfg, self.state
        if f.motion != MotionClass.STILL:
            st.last_moved_t = now
        r = self._rate(f)
        if r is not None and f.signal_grade != "poor":
            st.hr_hist.append((now, r))
        out: list[Action] = []

        if st.stage == Stage.WAIT_AWAKE:
            if not f.asleep:
                if still_flagged and not self.settled(f, hr_baseline):
                    st.stage = Stage.CHECK_IN
                    out.append(self._prompt(now))
                else:
                    self.reset()
            return out

        if st.stage in (Stage.CHECK_IN, Stage.NO_ANSWER) and f.asleep and c.check_in_only_awake:
            # Fell asleep: stop prompting; the safety rules keep running.
            st.stage = Stage.WAIT_AWAKE
            self._log(now, "asleep_stop_prompting")
            return out

        if st.stage in (Stage.CHECK_IN, Stage.NO_ANSWER) and st.last_prompt_t is not None:
            if now - st.last_prompt_t >= c.prompt_timeout_s:
                if st.stage == Stage.CHECK_IN and st.prompts_sent >= c.prompts_before_no_answer:
                    st.stage = Stage.NO_ANSWER
                    self._log(now, "no_answer", prompts=st.prompts_sent)
                    if c.message_contact_on_no_answer and self.profile.trusted_contact_consented and not st.contact_messaged:
                        out.append(Action(Command.MESSAGE_TRUSTED_CONTACT, {"message_id": "contact_no_answer", **self._payload(f)}))
                        st.contact_messaged = True
                if st.stage in (Stage.CHECK_IN, Stage.NO_ANSWER):
                    out.append(self._prompt(now))  # keep prompting

        if st.stage == Stage.NO_ANSWER and self.hard_sign(f) and now - st.last_moved_t >= c.still_before_countdown_s:
            st.stage = Stage.COUNTDOWN
            st.countdown_started = now
            self._log(now, "countdown_start", hr=self._rate(f), grade=f.signal_grade)
            out.append(Action(Command.START_COUNTDOWN, {"message_id": "countdown", "seconds": c.countdown_s, "loud": True, "cancel_button": True}))
            return out

        if st.stage == Stage.COUNTDOWN and st.countdown_started is not None and now - st.countdown_started >= c.countdown_s:
            st.stage = Stage.ENDED
            payload = self._payload(f)
            if self.profile.trusted_contact_consented and (c.auto_call or not st.contact_messaged):
                mid = "contact_emergency_called" if c.auto_call else "contact_no_answer"
                out.append(Action(Command.MESSAGE_TRUSTED_CONTACT, {"message_id": mid, **payload}))
                st.contact_messaged = True
            if c.auto_call:
                self._log(now, "emergency_call", **payload)
                out.append(Action(Command.CALL_EMERGENCY, {"by_wearer": False, **payload}))
            else:
                self._log(now, "call_ready_no_auto_call", **payload)
                out.append(Action(Command.SHOW_CALL_BUTTON, {"message_id": "emergency_call_ready", "loud": True}))
        return out

    def _show_call_button(self, now: float) -> Action:
        self.state.call_button_shown = True
        self._log(now, "call_button_shown")
        return Action(Command.SHOW_CALL_BUTTON, {"message_id": "call_button", "medical_emergencies_only": True})
