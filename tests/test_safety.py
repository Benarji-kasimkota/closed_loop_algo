"""Heart-first safety rules (Team 3 6.7). These must hold whatever the model says."""

from dataclasses import replace

import numpy as np

from closed_loop import ClosedLoop, Config
from closed_loop.records import Command, Level, MotionClass, UserProfile
from synthetic import Person, features, run, warm_up
from test_closed_loop import message_ids, ramp

P = Person()


def test_hr_ceiling_fires_even_before_baseline_exists():
    loop = ClosedLoop()
    d = loop.process_features(features(0.0, P, np.random.default_rng(0), hr_add=100))
    assert any(f.rule == "hr_ceiling" and f.urgent for f in d.safety)
    assert "hr_ceiling" in [a.params.get("message_id") for a in d.actions]


def test_hr_ceiling_ignores_exercise():
    loop = ClosedLoop()
    d = loop.process_features(features(0.0, P, np.random.default_rng(1), hr_add=100, motion=MotionClass.ACTIVE, intensity=0.4))
    assert not any(f.rule == "hr_ceiling" for f in d.safety)


def test_known_heart_disease_always_gets_help_message_at_high():
    loop = ClosedLoop(profile=UserProfile(known_heart_disease=True))
    t = warm_up(loop, P, days=8.0)
    ds, _ = run(loop, t, 60, P, np.random.default_rng(2), hr_add=ramp(12, 6, 35), breath_add=ramp(12, 6, 8))
    assert "known_heart_condition" in message_ids(ds)


def test_red_flag_yes_means_get_help():
    loop = ClosedLoop()
    acts = loop.answer_red_flags(True, 0.0)
    assert acts and acts[0].params["message_id"] == "get_help_now" and acts[0].params["urgent"]
    assert loop.answer_red_flags(False, 0.0) == []


def test_not_settling_after_ten_minutes_suggests_help():
    loop = ClosedLoop()
    t = warm_up(loop, P, days=8.0)
    hr = ramp(12, 6, 35)
    br = ramp(12, 6, 8)
    ds, _ = run(loop, t, 12 + 6 + 75, P, np.random.default_rng(3), hr_add=hr, breath_add=br)  # ~15 min elevated
    assert "not_settling" in message_ids(ds)


def test_irregular_beats_on_a_still_wrist_suggest_a_check():
    loop = ClosedLoop()
    rng = np.random.default_rng(4)
    flagged = []
    for i in range(12):
        d = loop.process_features(features(i * 10.0, P, rng, irregular_frac=0.25))
        flagged += [f.rule for f in d.safety]
    assert "irregular_beats" in flagged


def test_irregular_beats_while_moving_are_not_flagged():
    loop = ClosedLoop()
    rng = np.random.default_rng(5)
    flagged = []
    for i in range(12):
        d = loop.process_features(features(i * 10.0, P, rng, irregular_frac=0.25, motion=MotionClass.LIGHT, intensity=0.05))
        flagged += [f.rule for f in d.safety]
    assert "irregular_beats" not in flagged


def test_safety_cannot_be_silenced_by_answers():
    loop = ClosedLoop()
    t = warm_up(loop, P, days=8.0)
    loop.answer("fine", t)
    loop.answer("exercising", t)
    d = loop.process_features(features(t + 1, P, np.random.default_rng(6), hr_add=100))
    assert any(f.rule == "hr_ceiling" for f in d.safety)


def test_sustained_load_suggestion_after_four_high_weeks():
    loop = ClosedLoop()
    flags = []
    for w in range(5):
        flags += loop.safety.weekly(0.2, w)
    assert any(f.rule == "sustained_load" for f in flags)
