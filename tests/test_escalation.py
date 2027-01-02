"""The emergency step after a breathing session (bennu, Dec 27; redesigned Phase B day 6, Jan 1).

Synthetic, feature-level. These tests check the order of steps in Team 1's
no-calm step with Team 3's amendments (Team 3 doc 15.7): the settling check and
the responsiveness check are kept apart, the not-yet screens come one at a
time, a response always cancels the countdown, the contact rule depends on
whether heart rate is still raised, and nothing calls emergency services on its
own unless auto_call is turned on. All timings are placeholders.
"""

from dataclasses import replace

import numpy as np

from closed_loop.config import Config
from closed_loop.escalation import DID_NOT_ANSWER, Escalation, Stage
from closed_loop.messages import MESSAGES
from closed_loop.records import Command, MotionClass, UserProfile
from synthetic import Person, features

P = Person()
BASE = P.resting_hr


def make(auto_call=False, consented=True, calm_opt_in=False, country="US", **kw):
    cfg = Config()
    esc = replace(cfg.escalation, auto_call=auto_call, **kw)
    return Escalation(esc, cfg.safety, UserProfile(trusted_contact_consented=consented,
                                                  contact_if_no_answer_calm=calm_opt_in, country=country))


def f(t, hr_add=40.0, **kw):
    return features(t, P, np.random.default_rng(int(t) % 1000), hr_add=hr_add, **kw)


def at(t, hr, **kw):
    """A window with an exact heart rate."""
    return replace(f(t, 0.0), hr=hr, safety_hr=hr, **kw)


def cmds(actions):
    return [a.command for a in actions]


def mids(actions):
    return [a.params.get("message_id") for a in actions]


def drive(e, start, hr_add=40.0, n=40, **kw):
    out = []
    for i in range(n):
        t = start + 10.0 * i
        out += e.tick(t, f(t, hr_add, **kw), BASE, True)
    return out


def ended(e, hr_add=40.0):
    e.start_session(0.0, f(0.0, hr_add))
    return e.session_ended(300.0, f(300.0, hr_add), BASE)


def to_no_answer(e, hr_add=40.0):
    ended(e, hr_add)
    out = []
    t = 310.0
    while e.state.stage not in (Stage.NO_ANSWER, Stage.COUNTDOWN) and t < 1000:
        out += e.tick(t, f(t, hr_add), BASE, True)
        t += 10.0
    return out, t


# ---------------------------------------------------------------- the settling check
def test_one_session_brings_only_the_settling_check():
    e = make()
    acts = ended(e)
    assert cmds(acts) == [Command.PHONE_CHECK_IN]
    assert acts[0].params["message_id"] == "pacer_check_in" and acts[0].params["options"] == ["yes", "not_yet"]
    assert MESSAGES["pacer_check_in"] == "Do you feel better now?"


def test_settled_answer_ends_it():
    e = make()
    e.start_session(0.0, f(0.0, 40))
    e.session_ended(300.0, f(300.0, 15), BASE)
    acts = e.answer(True, 310.0, f(310.0, 10), BASE)
    assert acts == [] and e.state.stage == Stage.IDLE


# ---------------------------------------------------------------- not yet: one screen at a time
def test_not_yet_shows_one_screen_at_a_time_and_calls_nothing():
    e = make()
    ended(e)
    seen = [e.answer(False, 310.0, f(310.0), BASE)]
    for i in range(4):
        seen.append(e.offer_answer(False, 320.0 + 10 * i))
    assert [cmds(s) for s in seen] == [[Command.OFFER_SECOND_SESSION], [Command.OFFER_CONTACT_MESSAGE],
                                       [Command.OFFER_CRISIS_LINE], [Command.SHOW_CALL_BUTTON], []]
    assert e.state.call_button_shown and e.state.screen == "call_button"  # the button stays
    assert all(Command.CALL_EMERGENCY not in cmds(s) for s in seen)
    assert MESSAGES["call_button"] == "For a medical emergency, you can call 9-1-1 from here."


def test_no_contact_screen_without_consent():
    e = make(consented=False)
    ended(e)
    seen = cmds(e.answer(False, 310.0, f(310.0), BASE))
    for i in range(3):
        seen += cmds(e.offer_answer(False, 320.0 + 10 * i))
    assert Command.OFFER_CONTACT_MESSAGE not in seen and Command.SHOW_CALL_BUTTON in seen


def test_crisis_line_screen_is_optional_and_opens_only_on_the_wearers_yes():
    e = make()
    ended(e)
    e.answer(False, 310.0, f(310.0), BASE)
    e.offer_answer(False, 320.0)  # no extra round
    e.offer_answer(False, 330.0)  # no contact message
    acts = e.offer_answer(True, 340.0)
    assert cmds(acts)[0] == Command.OPEN_CRISIS_LINE and acts[0].params == {"number": "988", "by_wearer": True}
    assert Command.SHOW_CALL_BUTTON in cmds(acts)
    off = make(offer_crisis_line=False)
    ended(off)
    seen = cmds(off.answer(False, 310.0, f(310.0), BASE))
    for i in range(3):
        seen += cmds(off.offer_answer(False, 320.0 + 10 * i))
    assert Command.OFFER_CRISIS_LINE not in seen


def test_at_most_one_extra_breathing_round():
    e = make()
    ended(e)
    e.answer(False, 310.0, f(310.0), BASE)
    assert e.offer_answer(True, 320.0) == [] and e.state.stage == Stage.IDLE  # the caller starts the round
    e.start_session(330.0, f(330.0))
    e.session_ended(630.0, f(630.0), BASE)
    acts = e.answer(False, 640.0, f(640.0), BASE)
    assert cmds(acts) == [Command.OFFER_CONTACT_MESSAGE]  # no second extra round


# ---------------------------------------------------------------- the responsiveness check
def test_no_answer_to_the_settling_check_starts_the_responsiveness_check():
    e = make()
    acts, _ = to_no_answer(e, hr_add=30.0)
    prompts = [a for a in acts if a.command == Command.PHONE_CHECK_IN]
    assert [a.params["message_id"] for a in prompts] == ["responsive_check", "responsive_check_again"]
    assert prompts[0].params["sound"] is False and prompts[1].params["sound"] is True
    assert prompts[1].params["haptic"] == "strong"
    assert e.state.stage == Stage.NO_ANSWER


def test_a_tap_in_the_responsiveness_check_goes_to_the_not_yet_screens():
    e = make()
    ended(e)
    drive(e, 310.0, n=6)  # past the settling check's wait
    assert e.state.stage == Stage.RESPONSIVE_CHECK
    acts = e.responded(380.0)
    assert e.state.stage == Stage.NOT_YET and cmds(acts) == [Command.OFFER_SECOND_SESSION]


def moved(t, hr_add=40.0, twist_at=None, walking=False, **kw):
    x = f(t, hr_add, motion=MotionClass.LIGHT, intensity=0.05, **kw)
    x.twist_end_t, x.steady_walking = twist_at, walking
    return x


def test_ordinary_movement_is_not_a_response_but_a_prompted_twist_is():
    """Team 2 17.3 and Team 1 day 7: limb jerks while fainted must not count (Lempert 1994)."""
    e = make()
    ended(e)
    drive(e, 310.0, n=6)
    assert e.state.stage == Stage.RESPONSIVE_CHECK
    assert e.tick(380.0, moved(380.0), BASE, True) == [] or e.state.stage != Stage.NOT_YET
    assert e.state.stage != Stage.NOT_YET
    # a twist from before the device asked doesn't count
    e.tick(390.0, moved(390.0, twist_at=e.state.last_prompt_t - 5.0), BASE, True)
    assert e.state.stage != Stage.NOT_YET
    acts = e.tick(400.0, moved(400.0, twist_at=395.0), BASE, True)
    assert e.state.stage == Stage.NOT_YET and Command.OFFER_SECOND_SESSION in cmds(acts)
    assert any(ev == "responded" and d.get("how") == "double_twist" for _, ev, d in e.state.log)


def test_an_accelerometer_tap_never_counts_and_a_screen_touch_does():
    e = make()
    ended(e)
    drive(e, 310.0, n=6)
    assert e.responded(380.0, how="accelerometer_tap") == [] and e.state.stage == Stage.RESPONSIVE_CHECK
    assert any(ev == "not_a_response" for _, ev, _ in e.state.log)
    e.responded(390.0, how="tap")
    assert e.state.stage == Stage.NOT_YET


# ---------------------------------------------------------------- no answer, no hard sign
def test_no_answer_with_raised_heart_rate_tells_the_contact_and_calls_nobody():
    e = make()
    acts, t = to_no_answer(e, hr_add=30.0)  # ~96 bpm, no hard sign
    acts += drive(e, t, hr_add=30.0, n=40)
    c = cmds(acts)
    assert c.count(Command.MESSAGE_TRUSTED_CONTACT) == 1
    assert Command.START_COUNTDOWN not in c and Command.CALL_EMERGENCY not in c
    msg = next(a for a in acts if a.command == Command.MESSAGE_TRUSTED_CONTACT)
    assert msg.params["note"] == DID_NOT_ANSWER and msg.params["hr_state"] == "raised"
    assert msg.params["responded"] is False and msg.params["location"]
    assert "conscious" not in str(msg.params).lower()
    assert c.count(Command.PHONE_CHECK_IN) >= 3  # it checks again every 5 minutes


def test_no_answer_while_easing_tells_the_contact_only_with_the_setup_choice():
    e = make()
    acts, t = to_no_answer(e, hr_add=5.0)  # near the resting level: easing
    acts += drive(e, t, hr_add=5.0, n=40)
    assert Command.MESSAGE_TRUSTED_CONTACT not in cmds(acts)
    assert any(ev == "contact_not_told" for _, ev, _ in e.state.log)
    opted = make(calm_opt_in=True)
    acts, t = to_no_answer(opted, hr_add=5.0)
    acts += drive(opted, t, hr_add=5.0, n=5)
    msg = [a for a in acts if a.command == Command.MESSAGE_TRUSTED_CONTACT]
    assert len(msg) == 1 and msg[0].params["hr_state"] == "easing"


def test_the_calm_contact_choice_is_never_pre_ticked():
    assert UserProfile().contact_if_no_answer_calm is False


def test_asleep_needs_five_minutes_of_sleep_like_stillness():
    e = make()
    for i in range(29):  # 280 s
        e.tick(1000.0 + 10 * i, f(1000.0 + 10 * i, 30, asleep=True), BASE, False)
    assert e.hr_state(f(1280.0, 30, asleep=True), BASE, 1280.0) == "raised"
    e.tick(1300.0, f(1300.0, 30, asleep=True), BASE, False)
    assert e.hr_state(f(1300.0, 30, asleep=True), BASE, 1300.0) == "asleep"


# ---------------------------------------------------------------- hard signs
def test_hard_sign_and_still_starts_the_countdown_but_no_auto_call_by_default():
    e = make()
    acts, t = to_no_answer(e, hr_add=95.0)  # ~150 bpm, still
    acts += drive(e, t, hr_add=95.0, n=10)
    c = cmds(acts)
    cd = next(a for a in acts if a.command == Command.START_COUNTDOWN)
    assert cd.params["message_id"] == "countdown" and cd.params["cancel"] == "screen_tap"
    assert Command.CALL_EMERGENCY not in c  # auto_call is off until the legal and clinical review
    btn = next(a for a in acts if a.command == Command.SHOW_CALL_BUTTON)
    assert btn.params["loud"] and btn.params["message_id"] == "emergency_call_ready"
    assert c.count(Command.MESSAGE_TRUSTED_CONTACT) == 1
    assert MESSAGES["countdown"] == "You haven't answered. Calling for help in {seconds} seconds. Tap the screen to cancel."


def test_without_a_contact_the_countdown_and_button_say_so():
    e = make(consented=False)
    acts, t = to_no_answer(e, hr_add=95.0)
    acts += drive(e, t, hr_add=95.0, n=10)
    assert "countdown_call_button" in mids(acts) and "emergency_call_ready_no_contact" in mids(acts)
    assert Command.MESSAGE_TRUSTED_CONTACT not in cmds(acts)


def test_auto_call_only_when_turned_on():
    e = make(auto_call=True)
    acts, t = to_no_answer(e, hr_add=95.0)
    acts += drive(e, t, hr_add=95.0, n=10)
    call = [a for a in acts if a.command == Command.CALL_EMERGENCY]
    assert len(call) == 1 and call[0].params["by_wearer"] is False
    assert call[0].params["note"] == DID_NOT_ANSWER and "hr_grade" in call[0].params
    assert call[0].params["recording"] == "emergency_call_recording"
    rec = MESSAGES["emergency_call_recording"].lower()
    assert "did not respond to two prompts and has not moved" in rec and "conscious" not in rec


def test_any_tap_cancels_the_countdown_and_goes_to_the_not_yet_screens():
    e = make(auto_call=True)
    _, t = to_no_answer(e, hr_add=95.0)
    assert e.state.stage == Stage.COUNTDOWN
    acts = e.responded(t)
    assert cmds(acts)[:2] == [Command.STOP_COUNTDOWN, Command.OFFER_SECOND_SESSION]
    later = drive(e, t + 10, hr_add=95.0, n=3)
    assert Command.CALL_EMERGENCY not in cmds(later)
    assert cmds(e.cancel_countdown(t + 50)) == []  # nothing left to cancel


def test_other_movement_never_cancels_the_countdown_a_twist_does():
    """Team 2 17.3: a counted response always cancels the countdown (Team 3 R6); other movement never does."""
    e = make(auto_call=True)
    _, t = to_no_answer(e, hr_add=95.0)
    while e.state.stage != Stage.COUNTDOWN and t < 2000:
        e.tick(t, f(t, 95.0), BASE, True)
        t += 10.0
    assert e.state.stage == Stage.COUNTDOWN
    t = e.state.countdown_started + 5.0
    assert Command.STOP_COUNTDOWN not in cmds(e.tick(t, moved(t, 95.0), BASE, True))
    assert e.state.stage == Stage.COUNTDOWN
    acts = e.tick(t + 5, moved(t + 5, 95.0, twist_at=t + 4), BASE, True)
    assert Command.STOP_COUNTDOWN in cmds(acts) and Command.CALL_EMERGENCY not in cmds(acts)


def test_walking_counts_only_once_no_hard_sign_holds():
    for hr_add, counts in ((95.0, False), (30.0, True)):
        e = make()
        ended(e, hr_add)
        drive(e, 310.0, hr_add=hr_add, n=6)
        assert e.state.stage == Stage.RESPONSIVE_CHECK
        e.tick(380.0, moved(380.0, hr_add, walking=True), BASE, True)
        assert (e.state.stage == Stage.NOT_YET) is counts, hr_add


def test_low_heart_rate_is_a_hard_sign_only_far_below_own_rest_held_and_agreed():
    e = make()
    for i in range(7):
        e.tick(1000.0 + 10 * i, at(1000.0 + 10 * i, 36.0, minute_agrees=True), BASE, False)
    assert e.hard_sign(at(1060.0, 36.0, minute_agrees=True), 1060.0) == "hr_low"
    short = make()
    short.tick(1000.0, at(1000.0, 36.0, minute_agrees=True), BASE, False)
    assert short.hard_sign(at(1000.0, 36.0, minute_agrees=True), 1000.0) is None  # not held a minute
    unsure = make()
    for i in range(7):
        unsure.tick(1000.0 + 10 * i, at(1000.0 + 10 * i, 36.0), BASE, False)  # estimates not known to agree
    assert unsure.hard_sign(at(1060.0, 36.0), 1060.0) is None
    near = make()
    for i in range(7):
        near.tick(1000.0 + 10 * i, at(1000.0 + 10 * i, 38.0, minute_agrees=True), 45.0, False)  # own rest 45
    assert near.hard_sign(at(1060.0, 38.0, minute_agrees=True), 1060.0) is None


def test_the_jan_1_fall_rule_behind_a_setting_needs_speed():
    e = make(sudden_fall_below_rest_bpm=None)
    hrs = [120, 120, 118, 110, 100, 92, 86]
    for i, h in enumerate(hrs):
        e.tick(1000.0 + 10 * i, at(1000.0 + 10 * i, float(h)), BASE, False)
    assert e.hard_sign(at(1060.0, 86.0), 1060.0) == "sudden_fall"
    slow = make(sudden_fall_below_rest_bpm=None)
    for i in range(30):  # the same fall over 5 minutes
        slow.tick(1000.0 + 10 * i, at(1000.0 + 10 * i, 120.0 - 34 * i / 29), BASE, False)
    assert slow.hard_sign(at(1290.0, 86.0), 1290.0) is None


def test_a_lost_pulse_counts_only_after_a_good_signal():
    e = make()
    e.tick(1000.0, at(1000.0, 80.0), BASE, False)
    lost = replace(at(1010.0, 80.0), hr=None, safety_hr=None, hr_ok=False, n_beats=0, signal_grade="poor")
    e.tick(1010.0, lost, BASE, False)
    assert e.hard_sign(lost, 1010.0) == "pulse_lost"
    never = make()
    never.tick(1010.0, lost, BASE, False)
    assert never.hard_sign(lost, 1010.0) is None


# ---------------------------------------------------------------- other rules
def test_no_prompts_while_asleep_after_five_minutes_of_stillness():
    e = make()
    e.start_session(0.0, f(0.0))
    for t in range(0, 301, 10):
        e.tick(float(t), f(float(t), asleep=True), BASE, True)
    assert e.session_ended(300.0, f(300.0, asleep=True), BASE) == []
    assert e.state.stage == Stage.WAIT_AWAKE
    assert drive(e, 310.0, asleep=True, n=10) == []


def test_just_fallen_still_is_not_asleep_yet():
    """Team 1 day 7: a faint can look like sleep, so under 5 minutes of stillness is not sleep."""
    e = make()
    e.start_session(0.0, f(0.0))
    e.tick(290.0, f(290.0, asleep=True), BASE, True)
    acts = e.session_ended(300.0, f(300.0, asleep=True), BASE)
    assert e.state.stage == Stage.CHECK_IN and acts


def test_a_hard_sign_while_asleep_brings_the_louder_check():
    e = make()
    e.start_session(0.0, f(0.0))
    for t in range(0, 301, 10):
        e.tick(float(t), f(float(t), asleep=True), BASE, True)
    e.session_ended(300.0, f(300.0, asleep=True), BASE)
    assert e.state.stage == Stage.WAIT_AWAKE
    acts = drive(e, 310.0, hr_add=95.0, asleep=True, n=3)
    assert e.state.stage in (Stage.RESPONSIVE_CHECK, Stage.NO_ANSWER, Stage.COUNTDOWN)
    assert any(a.params.get("message_id") == "responsive_check_again" for a in acts)
    off = make(hard_signs_while_asleep=False)
    off.start_session(0.0, f(0.0))
    for t in range(0, 301, 10):
        off.tick(float(t), f(float(t), asleep=True), BASE, True)
    off.session_ended(300.0, f(300.0, asleep=True), BASE)
    assert drive(off, 310.0, hr_add=95.0, asleep=True, n=3) == [] and off.state.stage == Stage.WAIT_AWAKE


def test_988_shows_only_in_the_us_and_canada():
    for country, shown in (("US", True), ("CA", True), ("GB", False), (None, False)):
        e = make(country=country)
        ended(e)
        seen = [e.answer(False, 310.0, f(310.0), BASE)]
        for i in range(4):
            seen.append(e.offer_answer(False, 320.0 + 10 * i))
        assert (Command.OFFER_CRISIS_LINE in [c for s in seen for c in cmds(s)]) is shown, country


def _fall(e, hrs, agree=True, start=1000.0, step=30.0):
    t = start
    for hr in hrs:
        e.tick(t, at(t, hr, minute_agrees=agree), BASE, False)
        t += step
    return t - step


def test_a_fast_fall_counts_only_far_below_rest_agreed_and_held():
    """Team 3 16.3: ordinary recovery (150 to 115) and a fall to just under resting don't count."""
    rest = BASE  # the test's resting level
    e = make()
    t = _fall(e, (150.0, 140.0, 125.0, 115.0))
    assert not e.sudden_fall(t)
    near = make()
    t = _fall(near, (rest + 35, rest + 20, rest - 3, rest - 4, rest - 4))
    assert not near.sudden_fall(t)                       # under resting, but not 10 under
    far = make()
    t = _fall(far, (rest + 30, rest + 5, rest - 15, rest - 16))
    assert far.sudden_fall(t) and far.hard_sign(at(t, rest - 16, minute_agrees=True), t) == "sudden_fall"
    short = make()
    t = _fall(short, (rest + 30, rest + 5, rest - 15))
    assert not short.sudden_fall(t)                      # not yet agreed for 30 s
    disagree = make()
    t = _fall(disagree, (rest + 30, rest + 5, rest - 15, rest - 16), agree=False)
    assert not disagree.sudden_fall(t)
    old = make(sudden_fall_below_rest_bpm=None)
    t = _fall(old, (150.0, 140.0, 125.0, 115.0))
    assert old.sudden_fall(t)                            # the Jan 1 rule, kept behind a setting


def test_tremor_is_logged_and_never_a_response():
    e = make()
    ended(e)
    drive(e, 310.0, n=6)
    x = moved(380.0)
    x.twist_tremor = True
    e.tick(380.0, x, BASE, True)
    assert e.state.stage == Stage.RESPONSIVE_CHECK
    assert any(ev == "tremor_not_a_response" for _, ev, _ in e.state.log)

def test_call_button_press_is_logged_and_dials_with_the_wearer():
    e = make()
    acts = e.call_button_pressed(5.0)
    assert acts[0].command == Command.CALL_EMERGENCY and acts[0].params["by_wearer"] is True
    assert any(ev == "call_button_pressed" for _, ev, _ in e.state.log)


def test_every_step_is_logged_for_review():
    e = make(auto_call=True)
    _, t = to_no_answer(e, hr_add=95.0)
    e.responded(t)
    e.offer_answer(False, t + 10)
    events = {ev for _, ev, _ in e.state.log}
    assert {"session_start", "stage", "prompt", "countdown_start", "countdown_cancelled", "responded",
            "screen", "screen_answer"} <= events


def test_every_escalation_setting_needs_review():
    from dataclasses import fields
    from closed_loop.config import PROVENANCE, EscalationConfig
    for fl in fields(EscalationConfig):
        assert PROVENANCE[f"escalation.{fl.name}"][0] == "needs-review", fl.name
