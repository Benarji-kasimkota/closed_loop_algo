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


def test_red_flag_questions_are_asked_one_at_a_time():
    loop = ClosedLoop()
    t = warm_up(loop, P, days=8.0)
    ds, _ = run(loop, t, 60, P, np.random.default_rng(2), hr_add=ramp(12, 6, 35), breath_add=ramp(12, 6, 8))
    q = [a for d in ds for a in d.actions if a.command == Command.PHONE_RED_FLAG_QUESTION]
    assert q and q[0].params["one_at_a_time"]
    keys = [x["key"] for x in q[0].params["questions"]]
    assert keys == ["chest_pain", "breathing_trouble", "fainting", "first_time"]


def test_any_symptom_yes_means_get_help_now():
    loop = ClosedLoop()
    for symptom in ("chest_pain", "breathing_trouble", "fainting"):
        acts = loop.answer_red_flags({symptom: True}, 0.0)
        assert acts[0].params["message_id"] == "get_help_now" and acts[0].params["urgent"]
    assert loop.answer_red_flags({"chest_pain": False, "breathing_trouble": False, "fainting": False, "first_time": False}, 0.0) == []


def test_first_episode_alone_follows_the_clinician_setting():
    loop = ClosedLoop()  # default kept at emergency until a clinician rules
    assert loop.answer_red_flags({"first_time": True}, 0.0)[0].params["message_id"] == "get_help_now"
    cfg = Config()
    cfg = replace(cfg, safety=replace(cfg.safety, first_episode_alone="first_episode_check"))
    acts = ClosedLoop(cfg).answer_red_flags({"first_time": True}, 0.0)
    assert acts[0].params["message_id"] == "first_episode_check" and not acts[0].params["urgent"]


def test_a_joined_red_flag_answer_is_refused():
    import pytest
    with pytest.raises(ValueError):
        ClosedLoop().answer_red_flags({"any_red_flag": True}, 0.0)


def test_ceiling_does_not_depend_on_beat_quality():
    loop = ClosedLoop()
    f = features(0.0, P, np.random.default_rng(10), hr_add=100, hr_ok=False)
    assert not f.hr_ok
    d = loop.process_features(f)
    assert any(fl.rule == "hr_ceiling" for fl in d.safety)


def test_fast_irregular_rhythm_on_raw_signal_still_reaches_the_ceiling():
    """Day 2 review: the quality gate must not silence the ceiling when the rhythm is irregular."""
    from synthetic import raw_window
    from closed_loop.features import extract

    hit = 0
    for seed in range(5):
        w = raw_window(60.0, hr=170, rmssd_ms=60, irregular_frac=0.4, seed=seed)
        f = extract(w, Config())
        assert f.safety_hr is not None and f.safety_hr >= 150, f.safety_hr
        hit += ClosedLoop().process(w).safety != []
    assert hit == 5


def test_normal_resting_rhythm_does_not_trip_the_ceiling():
    from synthetic import raw_window
    for seed in range(5):
        d = ClosedLoop().process(raw_window(60.0, hr=70, seed=seed))
        assert not any(fl.rule == "hr_ceiling" for fl in d.safety)


def test_not_settling_after_ten_minutes_suggests_help():
    loop = ClosedLoop()
    t = warm_up(loop, P, days=8.0)
    hr = ramp(12, 6, 35)
    br = ramp(12, 6, 8)
    ds, _ = run(loop, t, 12 + 6 + 75, P, np.random.default_rng(3), hr_add=hr, breath_add=br)  # ~15 min elevated
    assert "not_settling" in message_ids(ds)


def test_irregular_beats_for_30_minutes_at_rest_suggest_a_check():
    # Phase A: irregular beats for at least 30 min at rest (the old 10%/2 min rule was unsupported).
    loop = ClosedLoop()
    rng = np.random.default_rng(4)
    flagged = []
    for i in range(200):
        d = loop.process_features(features(i * 10.0, P, rng, irregular_frac=0.25))
        flagged += [(d.t_end, f.rule) for f in d.safety]
    times = [t for t, r in flagged if r == "irregular_beats"]
    # each window holds the 60 s before its end, so the first window's data starts at -60 s
    assert times and times[0] >= 1800.0 - 60.0 - 10.0


def test_ten_minutes_of_irregular_beats_is_not_enough():
    loop = ClosedLoop()
    rng = np.random.default_rng(4)
    flagged = []
    for i in range(60):
        d = loop.process_features(features(i * 10.0, P, rng, irregular_frac=0.25))
        flagged += [f.rule for f in d.safety]
    assert "irregular_beats" not in flagged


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
