"""The emergency step after a breathing session (bennu, Dec 27; Teams 1-3 Phase B day 1).

Synthetic, feature-level. These tests check the design's order of steps and
that nothing calls emergency services on its own unless auto_call is turned
on. All timings are placeholders.
"""

from dataclasses import replace

import numpy as np

from closed_loop.config import Config
from closed_loop.escalation import DID_NOT_ANSWER, Escalation, Stage
from closed_loop.records import Command, MotionClass, UserProfile
from synthetic import Person, features

P = Person()
BASE = P.resting_hr


def make(auto_call=False, consented=True):
    cfg = Config()
    esc = replace(cfg.escalation, auto_call=auto_call)
    return Escalation(esc, cfg.safety, UserProfile(trusted_contact_consented=consented))


def f(t, hr_add=40.0, **kw):
    return features(t, P, np.random.default_rng(int(t) % 1000), hr_add=hr_add, **kw)


def cmds(actions):
    return [a.command for a in actions]


def drive_no_answer(e, start, hr_add=40.0, n=40, **kw):
    out = []
    for i in range(n):
        t = start + 10.0 * i
        out += e.tick(t, f(t, hr_add, **kw), BASE, True)
    return out


def test_no_call_after_one_session_only_a_check_in():
    e = make()
    e.start_session(0.0, f(0.0))
    acts = e.session_ended(300.0, f(300.0), BASE)
    assert cmds(acts) == [Command.PHONE_CHECK_IN]
    assert Command.CALL_EMERGENCY not in cmds(acts)


def test_settled_answer_ends_it():
    e = make()
    e.start_session(0.0, f(0.0, 40))
    e.session_ended(300.0, f(300.0, 15), BASE)
    acts = e.answer(True, 310.0, f(310.0, 10), BASE)
    assert acts == [] and e.state.stage == Stage.IDLE


def test_not_better_offers_second_session_contact_and_button():
    e = make()
    e.start_session(0.0, f(0.0))
    e.session_ended(300.0, f(300.0), BASE)
    acts = e.answer(False, 310.0, f(310.0), BASE)
    assert cmds(acts) == [Command.OFFER_SECOND_SESSION, Command.OFFER_CONTACT_MESSAGE, Command.SHOW_CALL_BUTTON]
    assert Command.CALL_EMERGENCY not in cmds(acts)


def test_no_contact_offer_without_consent():
    e = make(consented=False)
    e.start_session(0.0, f(0.0))
    e.session_ended(300.0, f(300.0), BASE)
    assert Command.OFFER_CONTACT_MESSAGE not in cmds(e.answer(False, 310.0, f(310.0), BASE))


def test_two_missed_prompts_without_hard_sign_message_contact_and_keep_prompting():
    e = make()
    e.start_session(0.0, f(0.0))
    e.session_ended(300.0, f(300.0), BASE)
    acts = drive_no_answer(e, 310.0, hr_add=30.0)  # ~100 bpm, no hard sign
    c = cmds(acts)
    assert c.count(Command.MESSAGE_TRUSTED_CONTACT) == 1
    assert Command.START_COUNTDOWN not in c and Command.CALL_EMERGENCY not in c
    assert c.count(Command.PHONE_CHECK_IN) >= 3
    msg = next(a for a in acts if a.command == Command.MESSAGE_TRUSTED_CONTACT)
    assert msg.params["note"] == DID_NOT_ANSWER
    assert "conscious" not in str(msg.params).lower()


def test_hard_sign_and_still_starts_countdown_but_no_auto_call_by_default():
    e = make()
    e.start_session(0.0, f(0.0, 85))
    e.session_ended(300.0, f(300.0, 85), BASE)
    acts = drive_no_answer(e, 310.0, hr_add=85.0, n=40)  # ~150+ bpm, still
    c = cmds(acts)
    assert Command.START_COUNTDOWN in c
    assert Command.CALL_EMERGENCY not in c  # auto_call is off until the legal and clinical review
    assert any(a.command == Command.SHOW_CALL_BUTTON and a.params.get("loud") for a in acts)
    assert c.count(Command.MESSAGE_TRUSTED_CONTACT) == 1


def test_auto_call_only_when_turned_on():
    e = make(auto_call=True)
    e.start_session(0.0, f(0.0, 85))
    e.session_ended(300.0, f(300.0, 85), BASE)
    acts = drive_no_answer(e, 310.0, hr_add=85.0, n=40)
    call = [a for a in acts if a.command == Command.CALL_EMERGENCY]
    assert len(call) == 1 and call[0].params["by_wearer"] is False
    assert call[0].params["note"] == DID_NOT_ANSWER and "hr_grade" in call[0].params


def test_cancel_during_countdown_stops_it():
    e = make(auto_call=True)
    e.start_session(0.0, f(0.0, 85))
    e.session_ended(300.0, f(300.0, 85), BASE)
    t, started = 310.0, None
    while started is None and t < 1000:
        acts = e.tick(t, f(t, 85), BASE, True)
        if Command.START_COUNTDOWN in cmds(acts):
            started = t
        t += 10.0
    assert started is not None
    assert cmds(e.cancel_countdown(t)) == [Command.STOP_COUNTDOWN]
    later = drive_no_answer(e, t + 10, hr_add=85.0, n=3)
    assert Command.CALL_EMERGENCY not in cmds(later)


def test_movement_resets_the_still_minute_before_a_countdown():
    e = make(auto_call=True)
    e.start_session(0.0, f(0.0, 85))
    e.session_ended(300.0, f(300.0, 85), BASE)
    acts = []
    for i in range(40):
        t = 310.0 + 10.0 * i
        moving = i % 4 == 0
        acts += e.tick(t, f(t, 85, motion=MotionClass.LIGHT if moving else MotionClass.STILL, intensity=0.05 if moving else 0.005), BASE, True)
    assert Command.START_COUNTDOWN not in cmds(acts)


def test_no_prompts_while_asleep():
    e = make()
    e.start_session(0.0, f(0.0))
    assert e.session_ended(300.0, f(300.0, asleep=True), BASE) == []
    assert e.state.stage == Stage.WAIT_AWAKE
    assert drive_no_answer(e, 310.0, asleep=True, n=10) == []


def test_call_button_press_is_logged_and_dials_with_the_wearer():
    e = make()
    acts = e.call_button_pressed(5.0)
    assert acts[0].command == Command.CALL_EMERGENCY and acts[0].params["by_wearer"] is True
    assert any(ev == "call_button_pressed" for _, ev, _ in e.state.log)


def test_every_escalation_setting_needs_review():
    from dataclasses import fields
    from closed_loop.config import PROVENANCE, EscalationConfig
    for fl in fields(EscalationConfig):
        assert PROVENANCE[f"escalation.{fl.name}"][0] == "needs-review", fl.name
