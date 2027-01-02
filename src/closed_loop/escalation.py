"""The emergency step after a pacer session (bennu, Dec 27; redesigned Phase B day 6, Jan 1).

The PI asked on Dec 27 for a 9-1-1 step when the person does not relax after
the haptic session, sending location, current heart rate and whether they are
responding. EVERY TIME AND NUMBER IS A PLACEHOLDER (config.EscalationConfig,
all needs-review) for a cardiologist to set, and the automatic call is also a
legal question, so it is OFF by default (escalation.auto_call = False).

Day 6 design (Team 1's no-calm step with Team 3's amendments, final in Team 3
doc section 15.7, agreed with Teams 1 and 2). Two checks are kept apart:

  1. Settling check. When a session ends with arousal still flagged:
     "Do you feel better now?" [Yes] [Not yet], waiting prompt_timeout_s.
     "Yes" backed by heart rate trending toward baseline ends it. "Yes" without
     that offers an optional second round and ends it; the Phase A time rules
     keep running either way.
  2. Not yet. One screen at a time: at most extra_rounds_max more breathing
     rounds, the contact offer (if the wearer named one), an optional "talk to
     someone now (call or text 988)" screen (US and Canada only), then the 9-1-1 button "for a
     medical emergency", which stays. Nothing is called automatically.
  3. Responsiveness check. No answer to the settling check is not a "not yet":
     "Tap the screen, or turn your wrist back and forth, to let me know you're
     there." After responsive_timeout_s one stronger try with sound ("Tap the
     screen now"), then no answer. Only a counted response leads to the not-yet
     screens, during the countdown too (Team 2 17.3, Team 1 day 7): a touch on
     the screen or button, a double wrist twist after the device asked, or 30 s
     of steady walking once no hard sign holds. Other movement (limb jerks
     happen while fainted, Lempert 1994) never counts and never restarts the
     stillness clock.
  4. No answer.
       * A hard sign and about a minute with no movement: the countdown.
       * No hard sign, heart rate still raised: the chosen contact is told
         (location, heart rate, that the wearer did not respond).
       * No hard sign, heart rate easing or asleep (at least asleep_min_s of
         sleep-like stillness): the contact is told only if the wearer chose
         that at setup (UserProfile.contact_if_no_answer_calm, never pre-ticked).
         No call. It checks again every recheck_s.
  5. Hard signs (placeholders for a cardiologist): heart rate at or above
     hard_sign_hr_bpm at rest; under low_hr_bpm and more than
     low_hr_below_rest_bpm under the person's own resting median for the time
     of day, both estimates agreeing, held low_hr_hold_s; a pulse lost
     while on the wrist and still, with a good signal just before the loss; a
     fall of at least sudden_fall_bpm within sudden_fall_window_s that ends at
     least sudden_fall_below_rest_bpm under resting, with both estimates agreeing
     for sudden_fall_agree_s, while awake (Team 3 16.3: a faint can look like
     easing, and ordinary recovery must not count). Hard signs are checked while asleep too, and the wearer counts as
     asleep only after asleep_min_s of sleep-like stillness (a faint can look
     like sleep, Team 1 day 7); a hard sign while asleep brings the louder check.
  6. Countdown. "You haven't answered. Calling for help in {seconds} seconds.
     Tap the screen to cancel." A counted response cancels and goes to the
     not-yet screens.
  7. Countdown ends.
       * auto_call off (default): message the contact with location, heart rate
         with its grade and "did not answer two prompts", and show a large call
         button (a variant when no contact was told);
       * auto_call on: the call, with a recorded message that says the wearer
         did not respond to two prompts and has not moved, heart rate and grade.
     Nothing ever says "unconscious": a watch cannot sense consciousness.

Other rules:
  * Chest pain, breathing trouble or fainting keep their own path in safety.py,
    at any heart rate; this module never replaces it.
  * Every stage change, answer, screen, button press, contact message, countdown
    start and cancel, and call is logged for review (state.log).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .config import EscalationConfig, SafetyConfig
from .records import Action, Command, Features, MotionClass, UserProfile


class Stage(str, Enum):
    IDLE = "idle"
    WAIT_AWAKE = "wait_awake"
    CHECK_IN = "check_in"  # the settling check: "Do you feel better now?"
    NOT_YET = "not_yet"  # one screen at a time: extra round, contact, 988, call button
    RESPONSIVE_CHECK = "responsive_check"  # "Tap anywhere ... to let me know you're there"
    NO_ANSWER = "no_answer"
    COUNTDOWN = "countdown"
    ENDED = "ended"  # the countdown ran out; any response still leads to the not-yet screens
    OFFERED = "not_yet"  # day 5 name (alias of NOT_YET)


DID_NOT_ANSWER = "did not answer two prompts"
PROMPTING_STAGES = ("check_in", "responsive_check", "no_answer", "countdown")
RESPONSE_STAGES = ("check_in", "responsive_check", "no_answer", "countdown", "ended")


@dataclass
class EscalationState:
    stage: Stage = Stage.IDLE
    hr_at_session_start: float | None = None
    prompts_sent: int = 0  # responsiveness tries in this run
    last_prompt_t: float | None = None
    contact_messaged: bool = False
    countdown_started: float | None = None
    last_moved_t: float = float("-inf")
    call_button_shown: bool = False
    screens: list = field(default_factory=list)  # not-yet screens still to show
    screen: str | None = None  # the screen on show
    extra_rounds: int = 0
    asleep_since: float | None = None
    rest_hr: float | None = None
    fall_low_since: float | None = None  # rate agreed and at least sudden_fall_below_rest_bpm under resting
    last_twist_t: float = float("-inf")
    low_since: float | None = None
    lost_since: float | None = None
    last_good_t: float | None = None
    last_recheck_t: float | None = None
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

    def _to(self, now: float, stage: Stage, why: str) -> None:
        if self.state.stage != stage:
            self._log(now, "stage", frm=self.state.stage.value, to=stage.value, why=why)
        self.state.stage = stage

    @property
    def active(self) -> bool:
        return self.state.stage != Stage.IDLE

    @property
    def prompting(self) -> bool:
        return self.state.stage.value in PROMPTING_STAGES

    def _rate(self, f: Features | None) -> float | None:
        if f is None:
            return None
        return f.safety_hr if f.safety_hr is not None else (f.hr if f.hr_ok else None)

    def _payload(self, f: Features | None, responded: bool = False) -> dict:
        r = self._rate(f)
        return {"location": "attached_by_phone", "hr": None if r is None else round(r),
                "hr_grade": f.signal_grade if f is not None else "unknown", "note": DID_NOT_ANSWER,
                "responded": responded}

    def _settling_prompt(self, now: float) -> Action:
        self.state.last_prompt_t = now
        self._log(now, "prompt", kind="settling")
        return Action(Command.PHONE_CHECK_IN, {"message_id": "pacer_check_in", "options": ["yes", "not_yet"],
                                               "input": "one_large_tap_or_wrist_turn", "haptic": "slow",
                                               "escalation": True})

    def _responsive_prompt(self, now: float) -> Action:
        st = self.state
        st.prompts_sent += 1
        st.last_prompt_t = now
        stronger = st.prompts_sent >= 2
        self._log(now, "prompt", kind="responsive", n=st.prompts_sent)
        return Action(Command.PHONE_CHECK_IN, {
            "message_id": "responsive_check_again" if stronger else "responsive_check",
            "options": ["screen_tap"], "input": "screen_tap_or_double_twist",
            "animation": None if stronger else "double_twist",
            "haptic": "strong" if stronger else "slow", "sound": stronger, "escalation": True})

    # ---- tracking and hard signs ---------------------------------------------
    def _track(self, now: float, f: Features, hr_baseline: float | None) -> None:
        st, c = self.state, self.cfg
        if f.motion != MotionClass.STILL and self.cfg.movement_counts_as_response:
            st.last_moved_t = now  # PR 9 rule; with Team 2's 17.3 rule only a counted response moves it
        r = self._rate(f)
        if r is not None and f.signal_grade != "poor":
            st.hr_hist.append((now, r))
        if r is not None and f.signal_grade == "good":
            st.last_good_t = now
        lost = f.on_wrist is True and f.safety_hr is None and f.n_beats < self.safety.safety_hr_min_beats
        if lost:
            if st.lost_since is None:
                st.lost_since = now
        else:
            st.lost_since = None
        asleep_off = bool(f.asleep) and not c.hard_signs_while_asleep
        low = (r is not None and not asleep_off and hr_baseline is not None and r < c.low_hr_bpm
               and r < hr_baseline - c.low_hr_below_rest_bpm and f.minute_agrees is True)
        st.low_since = (now if st.low_since is None else st.low_since) if low else None
        sleepy = bool(f.asleep) and f.motion == MotionClass.STILL
        st.asleep_since = (now if st.asleep_since is None else st.asleep_since) if sleepy else None
        if hr_baseline is not None:
            st.rest_hr = hr_baseline
        below = c.sudden_fall_below_rest_bpm
        ended_low = (r is not None and below is not None and hr_baseline is not None
                     and f.minute_agrees is True and r <= hr_baseline - below)
        st.fall_low_since = (now if st.fall_low_since is None else st.fall_low_since) if ended_low else None

    def asleep(self, now: float) -> bool:
        """Asleep only after asleep_min_s of sleep-like stillness (Team 1 day 7: a faint can look like sleep)."""
        st = self.state
        return st.asleep_since is not None and now - st.asleep_since >= self.cfg.asleep_min_s

    def sudden_fall(self, now: float) -> bool:
        """The fast-fall hard sign (Team 3 16.3): at least sudden_fall_bpm within sudden_fall_window_s,
        ending at least sudden_fall_below_rest_bpm under resting, both estimates agreeing for
        sudden_fall_agree_s, while awake. With sudden_fall_below_rest_bpm None, the fall alone (Jan 1)."""
        st, c = self.state, self.cfg
        pts = [(t, h) for t, h in st.hr_hist if now - c.sudden_fall_window_s <= t <= now]
        if len(pts) < 2:
            return False
        if max(h for _, h in pts) - pts[-1][1] < c.sudden_fall_bpm:
            return False
        if c.sudden_fall_awake_only and self.asleep(now):
            return False
        if c.sudden_fall_below_rest_bpm is None:
            return True
        return st.fall_low_since is not None and now - st.fall_low_since >= c.sudden_fall_agree_s

    def hard_sign(self, f: Features, now: float | None = None, at_rest_only: bool = True) -> str | None:
        """The hard sign seen now ("hr_high", "hr_low", "pulse_lost", "sudden_fall"), or None. At rest only,
        unless at_rest_only is False (the walking response checks the rate itself, Team 2 17.3)."""
        if at_rest_only and f.motion != MotionClass.STILL:
            return None
        now = f.t_end if now is None else now
        st, c = self.state, self.cfg
        r = self._rate(f)
        if r is not None and r >= c.hard_sign_hr_bpm:
            return "hr_high"
        if st.low_since is not None and now - st.low_since >= c.low_hr_hold_s:
            return "hr_low"
        if st.lost_since is not None and st.last_good_t is not None and \
                st.lost_since - st.last_good_t <= c.pulse_lost_good_before_s:
            return "pulse_lost"
        if self.sudden_fall(now):
            return "sudden_fall"
        return None

    def hr_slope(self, now: float) -> float | None:
        """Heart-rate slope over the last settle_trend_window_s, in bpm per minute (None with < 3 points)."""
        w = self.cfg.settle_trend_window_s
        pts = [(t, h) for t, h in self.state.hr_hist if now - w <= t <= now]
        if len(pts) < 3 or pts[-1][0] - pts[0][0] < w / 3:
            return None
        tt = np.array([t for t, _ in pts]) / 60.0
        return float(np.polyfit(tt - tt[0], [h for _, h in pts], 1)[0])

    def settled(self, f: Features | None, hr_baseline: float | None) -> bool:
        """Is heart rate backing the wearer's "yes"? (The tap itself is checked by the caller.)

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

    def hr_state(self, f: Features | None, hr_baseline: float | None, now: float) -> str:
        """"asleep", "easing" or "raised" (Team 3 15.7). Unknown heart rate counts as raised."""
        st, c = self.state, self.cfg
        if st.asleep_since is not None and now - st.asleep_since >= c.asleep_min_s:
            return "asleep"
        recent = [h for t, h in st.hr_hist if now - c.hr_state_window_s <= t <= now]
        r = float(np.median(recent)) if recent else self._rate(f)  # a median, so one noisy window does not flip it
        if r is None:
            return "raised"
        if hr_baseline is not None and r <= hr_baseline + c.raised_above_rest_bpm:
            return "easing"
        slope = self.hr_slope(now)
        if slope is not None and slope < -c.easing_slope_bpm_per_min:
            return "easing"
        return "raised"

    # ---- entry points --------------------------------------------------------
    def start_session(self, now: float, f: Features | None) -> None:
        """Called when a pacer session starts (automatic or by the wearer)."""
        if self.state.stage in (Stage.IDLE, Stage.NOT_YET):
            self.state.hr_at_session_start = self._rate(f)
            self._log(now, "session_start", hr=self.state.hr_at_session_start)

    def session_ended(self, now: float, f: Features | None, hr_baseline: float | None) -> list[Action]:
        """A pacer session reached its length while arousal is still flagged."""
        st = self.state
        if st.stage.value in ("responsive_check", "no_answer", "countdown", "ended"):
            return []
        st.prompts_sent = 0
        if f is not None and f.asleep and self.asleep(now) and self.cfg.check_in_only_awake:
            self._to(now, Stage.WAIT_AWAKE, "asleep after the session")
            return []
        self._to(now, Stage.CHECK_IN, "session ended, arousal still flagged")
        return [self._settling_prompt(now)]

    def answer(self, better: bool, now: float, f: Features | None, hr_baseline: float | None) -> list[Action]:
        """The settling check: Yes (better) or Not yet."""
        st = self.state
        out: list[Action] = []
        if st.stage == Stage.COUNTDOWN:
            out += self.cancel_countdown(now, go_on=False)
        self._log(now, "answer", better=better)
        st.prompts_sent = 0
        if better and self.settled(f, hr_baseline):
            self._log(now, "settled")
            self.reset(now)
            return out
        if better:
            # Says better but heart rate has not come back: no pressure; the safety rules keep running.
            self._log(now, "screen", screen="second_session", optional=True)
            out.append(Action(Command.OFFER_SECOND_SESSION, {"message_id": "second_session_offer", "optional": True}))
            self.reset(now)
            return out
        return out + self._not_yet(now)

    def responded(self, now: float, f: Features | None = None, how: str = "tap") -> list[Action]:
        """Any tap, or purposeful movement, from the settling check on: a response.

        It leads to the not-yet screens, and during the countdown it cancels it (Team 1, Team 3 R6).
        """
        st, c = self.state, self.cfg
        if st.stage.value not in RESPONSE_STAGES:
            return []
        kind = "touch" if how == "tap" else how
        if kind not in c.response_kinds and not (kind == "movement" and c.movement_counts_as_response):
            # Team 2 17.3: e.g. an accelerometer tap; it never cancels the countdown
            self._log(now, "not_a_response", how=how, stage=st.stage.value)
            return []
        st.last_moved_t = now
        self._log(now, "responded", how=how, stage=st.stage.value)
        out: list[Action] = []
        if st.stage == Stage.COUNTDOWN:
            out += self.cancel_countdown(now, go_on=False)
        st.prompts_sent = 0
        return out + self._not_yet(now)

    def _not_yet(self, now: float) -> list[Action]:
        st, c = self.state, self.cfg
        self._to(now, Stage.NOT_YET, "not yet, or a response")
        screens = []
        if st.extra_rounds < c.extra_rounds_max:
            screens.append("second_session")
        if self.profile.trusted_contact_consented and not st.contact_messaged:
            screens.append("contact")
        if c.offer_crisis_line and self.profile.country in c.crisis_line_countries:
            screens.append("crisis_line")  # Team 1 day 7 gap 4: 988 is US and Canada only
        screens.append("call_button")
        st.screens = screens
        return self._next_screen(now)

    def _next_screen(self, now: float) -> list[Action]:
        st = self.state
        if not st.screens:
            st.screen = None
            return []
        st.screen = st.screens.pop(0)
        self._log(now, "screen", screen=st.screen)
        if st.screen == "second_session":
            return [Action(Command.OFFER_SECOND_SESSION, {"message_id": "second_session_offer", "screen": True})]
        if st.screen == "contact":
            return [Action(Command.OFFER_CONTACT_MESSAGE, {"message_id": "contact_offer", "screen": True})]
        if st.screen == "crisis_line":
            return [Action(Command.OFFER_CRISIS_LINE, {"message_id": "crisis_line_offer", "number": self.cfg.crisis_line,
                                                       "call_or_text": True, "screen": True})]
        return [self._show_call_button(now)]

    def offer_answer(self, accepted: bool, now: float) -> list[Action]:
        """The wearer's answer on the not-yet screen on show.

        Yes to another round: the caller starts it (pipeline.accept_second_session) and its end runs the
        settling check again. The call button stays once shown; a press goes through call_button_pressed.
        """
        st = self.state
        if st.stage != Stage.NOT_YET or st.screen is None:
            return []
        screen = st.screen
        self._log(now, "screen_answer", screen=screen, accepted=accepted)
        out: list[Action] = []
        if accepted and screen == "second_session":
            st.extra_rounds += 1
            st.screen, st.screens = None, []
            self._to(now, Stage.IDLE, "another round of breathing")
            return out
        if accepted and screen == "contact":
            out += self.contact_requested(now)
        if accepted and screen == "crisis_line":
            self._log(now, "crisis_line_opened")
            out.append(Action(Command.OPEN_CRISIS_LINE, {"number": self.cfg.crisis_line, "by_wearer": True}))
        if screen == "call_button":
            return out
        return out + self._next_screen(now)

    def contact_requested(self, now: float) -> list[Action]:
        """The wearer tapped yes on the contact offer."""
        self._log(now, "contact_requested")
        if not self.profile.trusted_contact_consented:
            return []
        self.state.contact_messaged = True
        self._log(now, "contact_message", message_id="contact_wearer_asked")
        return [Action(Command.MESSAGE_TRUSTED_CONTACT, {"message_id": "contact_wearer_asked",
                                                         "location": "attached_by_phone"})]

    def call_button_pressed(self, now: float) -> list[Action]:
        """Every press is logged for review (Team 1). The phone dials with the person on the line."""
        self._log(now, "call_button_pressed")
        return [Action(Command.CALL_EMERGENCY, {"by_wearer": True})]

    def cancel_countdown(self, now: float, go_on: bool = True) -> list[Action]:
        """One touch cancels the countdown and goes to the not-yet screens."""
        st = self.state
        if st.stage != Stage.COUNTDOWN:
            return []
        self._log(now, "countdown_cancelled")
        st.countdown_started = None
        st.prompts_sent = 0
        out = [Action(Command.STOP_COUNTDOWN, {"message_id": "countdown_cancelled"})]
        if go_on:
            out += self._not_yet(now)
        return out

    def reset(self, now: float | None = None) -> None:
        old = self.state
        if now is not None and old.stage != Stage.IDLE:
            self._log(now, "stage", frm=old.stage.value, to="idle", why="ended")
        self.state = EscalationState(log=old.log, hr_hist=old.hr_hist, last_good_t=old.last_good_t,
                                     last_moved_t=old.last_moved_t, extra_rounds=0)

    # ---- every window --------------------------------------------------------
    def tick(self, now: float, f: Features, hr_baseline: float | None, still_flagged: bool) -> list[Action]:
        c, st = self.cfg, self.state
        self._track(now, f, hr_baseline)
        out: list[Action] = []

        if st.stage == Stage.WAIT_AWAKE:
            # Team 1 day 7 gap 1: hard signs stay on while asleep; one wakes them with the louder check
            sign = self.hard_sign(f, now) if c.hard_signs_while_asleep else None
            if sign is not None:
                self._to(now, Stage.RESPONSIVE_CHECK, f"hard sign while asleep: {sign}")
                st.prompts_sent = max(st.prompts_sent, c.prompts_before_no_answer - 1)
                return [self._responsive_prompt(now)]
            if not f.asleep:
                if still_flagged and not self.settled(f, hr_baseline):
                    self._to(now, Stage.CHECK_IN, "awake again, still flagged")
                    out.append(self._settling_prompt(now))
                else:
                    self.reset(now)
            return out

        prompted = st.stage.value in ("responsive_check", "no_answer", "countdown", "ended")
        if prompted:
            if c.movement_counts_as_response and f.motion != MotionClass.STILL and not f.asleep:
                return self.responded(now, f, how="movement")  # PR 9 rule, off by default
            if f.twist_tremor:
                self._log(now, "tremor_not_a_response")  # Team 2 17.3: logged, never counted
            # Team 2 17.3: a double wrist twist after the device asked, or steady walking once no hard sign holds
            if "double_twist" in c.response_kinds and f.twist_end_t is not None and \
                    st.last_prompt_t is not None and f.twist_end_t >= st.last_prompt_t and \
                    f.twist_end_t > st.last_twist_t:
                st.last_twist_t = f.twist_end_t
                return self.responded(now, f, how="double_twist")
            if "walking" in c.response_kinds and f.steady_walking and \
                    self.hard_sign(f, now, at_rest_only=False) is None:
                return self.responded(now, f, how="walking")

        if st.stage == Stage.CHECK_IN and f.asleep and self.asleep(now) and c.check_in_only_awake:
            self._to(now, Stage.WAIT_AWAKE, "fell asleep during the settling check")
            return out

        if st.stage == Stage.CHECK_IN and st.last_prompt_t is not None and now - st.last_prompt_t >= c.prompt_timeout_s:
            # no answer to "Do you feel better now?" is not a "not yet": check they are there
            self._to(now, Stage.RESPONSIVE_CHECK, "no answer to the settling check")
            return [self._responsive_prompt(now)]

        if st.stage == Stage.RESPONSIVE_CHECK and st.last_prompt_t is not None and \
                now - st.last_prompt_t >= c.responsive_timeout_s:
            if st.prompts_sent < c.prompts_before_no_answer:
                return [self._responsive_prompt(now)]  # one stronger try, with sound
            self._to(now, Stage.NO_ANSWER, f"no response to {st.prompts_sent} prompts")
            st.last_recheck_t = now

        if st.stage == Stage.NO_ANSWER:
            sign = self.hard_sign(f, now)
            if sign is not None and now - st.last_moved_t >= c.still_before_countdown_s:
                st.countdown_started = now
                self._to(now, Stage.COUNTDOWN, f"hard sign: {sign}")
                will_tell = c.auto_call or self.profile.trusted_contact_consented
                self._log(now, "countdown_start", hr=self._rate(f), grade=f.signal_grade, sign=sign)
                out.append(Action(Command.START_COUNTDOWN, {
                    "message_id": "countdown" if will_tell else "countdown_call_button", "seconds": c.countdown_s,
                    "loud": True, "cancel": "screen_tap", "sign": sign}))
                return out
            out += self._contact_on_no_answer(now, f, hr_baseline)
            if st.last_recheck_t is not None and now - st.last_recheck_t >= c.recheck_s:
                st.last_recheck_t = now
                self._log(now, "recheck", hr_state=self.hr_state(f, hr_baseline, now))
                if not f.asleep:
                    st.prompts_sent = max(st.prompts_sent, c.prompts_before_no_answer - 1)
                    out.append(self._responsive_prompt(now))
            return out

        if st.stage == Stage.COUNTDOWN and st.countdown_started is not None and now - st.countdown_started >= c.countdown_s:
            self._to(now, Stage.ENDED, "countdown ran out")
            payload = self._payload(f)
            told = False
            if self.profile.trusted_contact_consented:
                mid = "contact_emergency_called" if c.auto_call else "contact_no_answer"
                out.append(Action(Command.MESSAGE_TRUSTED_CONTACT, {"message_id": mid, **payload}))
                self._log(now, "contact_message", message_id=mid, **payload)
                st.contact_messaged = told = True
            if c.auto_call:
                self._log(now, "emergency_call", **payload)
                out.append(Action(Command.CALL_EMERGENCY, {"by_wearer": False,
                                                           "recording": "emergency_call_recording", **payload}))
            else:
                mid = "emergency_call_ready" if told else "emergency_call_ready_no_contact"
                self._log(now, "call_ready_no_auto_call", message_id=mid, **payload)
                st.call_button_shown = True
                out.append(Action(Command.SHOW_CALL_BUTTON, {"message_id": mid, "loud": True}))
        return out

    def _contact_on_no_answer(self, now: float, f: Features, hr_baseline: float | None) -> list[Action]:
        """Team 3 15.7: tell the chosen contact while heart rate is still raised; while it is easing or the
        wearer is asleep, only if the wearer chose that at setup. No call either way."""
        st, c = self.state, self.cfg
        if st.contact_messaged or not c.message_contact_on_no_answer or not self.profile.trusted_contact_consented:
            return []
        state = self.hr_state(f, hr_baseline, now)
        if state != "raised" and not self.profile.contact_if_no_answer_calm:
            if not any(e == "contact_not_told" for _, e, _d in st.log[-20:]):
                self._log(now, "contact_not_told", hr_state=state)
            return []
        st.contact_messaged = True
        payload = self._payload(f)
        self._log(now, "contact_message", message_id="contact_no_answer", hr_state=state, **payload)
        return [Action(Command.MESSAGE_TRUSTED_CONTACT, {"message_id": "contact_no_answer", "hr_state": state,
                                                         **payload})]

    def _show_call_button(self, now: float) -> Action:
        self.state.call_button_shown = True
        self._log(now, "call_button_shown")
        return Action(Command.SHOW_CALL_BUTTON, {"message_id": "call_button", "medical_emergencies_only": True})
