"""v0.2 rules from Phase A and Phase B day 1-2 (synthetic, feature level)."""

from dataclasses import replace

import numpy as np

from closed_loop.baseline import Baseline
from closed_loop.config import Config
from closed_loop.pipeline import ClosedLoop
from closed_loop.records import Command, Level, MotionClass, UserProfile
from closed_loop.safety import SafetyLayer
from closed_loop.trends import Trends
from synthetic import Person, features, ramp, run, warm_up

P = Person()


def rules(ds):
    return [f.rule for d in ds for f in d.safety]


def cmds(ds):
    return [a.command for d in ds for a in d.actions]


# --------------------------------------------------------------- safety advice
def test_120_bpm_at_rest_for_10_minutes_gives_calm_advice_not_urgent():
    s = SafetyLayer(Config().safety, Config().signal, UserProfile())
    rng = np.random.default_rng(1)
    out = []
    for i in range(70):
        out += s.per_window(features(i * 10.0, P, rng, hr_add=58.0))  # ~124 bpm still
    hits = [f for f in out if f.rule == "sustained_fast_rate"]
    assert len(hits) == 1 and not hits[0].urgent


def test_120_bpm_with_movement_is_not_the_rest_advice():
    s = SafetyLayer(Config().safety, Config().signal, UserProfile())
    rng = np.random.default_rng(2)
    out = []
    for i in range(70):
        m = MotionClass.LIGHT if i % 5 == 0 else MotionClass.STILL
        out += s.per_window(features(i * 10.0, P, rng, hr_add=55.0, motion=m, intensity=0.05 if m == MotionClass.LIGHT else 0.005))
    assert "sustained_fast_rate" not in [f.rule for f in out]


def test_trembling_cannot_trigger_the_hard_ceiling_alone():
    s = SafetyLayer(Config().safety, Config().signal, UserProfile())
    rng = np.random.default_rng(3)
    out = []
    for i in range(3):
        out += s.per_window(features(i * 10.0, P, rng, hr_add=95.0, trembling=True))
    names = [f.rule for f in out]
    assert "hr_ceiling" not in names and "hr_ceiling_pending_tremor" in names


def test_a_still_untrembling_reading_above_150_still_flags_at_once():
    s = SafetyLayer(Config().safety, Config().signal, UserProfile())
    out = s.per_window(features(0.0, P, np.random.default_rng(4), hr_add=95.0))
    assert [f.rule for f in out if f.urgent] == ["hr_ceiling"]


def test_not_settling_steps_from_gentle_at_10_min_to_firm_at_30():
    loop = ClosedLoop()
    t = warm_up(loop, P, days=8.0)
    ds, _ = run(loop, t, 18 + 200, P, np.random.default_rng(3), hr_add=ramp(12, 6, 35), breath_add=ramp(12, 6, 8))
    msgs = [(d.t_end, f.message_id, f.urgent) for d in ds for f in d.safety]
    soft = [m for m in msgs if m[1] == "not_settling"]
    firm = [m for m in msgs if m[1] == "not_settling_firm"]
    assert soft and not soft[0][2]
    assert firm and firm[0][2] and firm[0][0] > soft[0][0]


# ---------------------------------------------------------------- baseline
def test_offers_wait_for_seven_days_and_seven_nights():
    cfg = Config().baseline
    b = Baseline(cfg)
    rng = np.random.default_rng(5)
    for d in range(8):
        for k in range(30):
            b.add_calm(features(d * 86400.0 + 36000 + k * 60, P, rng))
    assert not b.offers_allowed(8 * 86400.0)  # no nights yet
    for d in range(8):
        for k in range(30):
            b.add_calm(features(d * 86400.0 + 3600 * 3 + k * 60, P, rng, asleep=True, hour=3.0))
    assert b.offers_allowed(8 * 86400.0)


def test_poor_grade_windows_never_enter_the_baseline():
    b = Baseline(Config().baseline)
    assert not b.add_calm(features(0.0, P, np.random.default_rng(6), grade="poor"))


def test_baseline_drift_pauses_offers_for_seven_days():
    loop = ClosedLoop()
    t = warm_up(loop, P, days=29.0)  # the baseline freezes at 28 days; drift checks start then
    assert loop.baseline.offers_allowed(t)
    # resting HR moves up by 12 bpm for a week: the drift test should fire at a weekly check
    p2 = Person(resting_hr=P.resting_hr + 12)
    t2 = t
    rng = np.random.default_rng(7)
    paused_at = None
    while t2 < t + 9 * 86400.0 and paused_at is None:
        loop.process_features(features(t2, p2, rng, hour=10.0, asleep=(t2 % 86400.0) >= 79200.0))
        if not loop.baseline.offers_allowed(t2):
            paused_at = t2
        t2 += 300.0
    assert paused_at is not None
    assert not loop.baseline.offers_allowed(paused_at + 6 * 86400.0)
    # after the 7-day relearn the new level is the person's baseline again
    levels = []
    while t2 < paused_at + 10 * 86400.0:
        d = loop.process_features(features(t2, p2, rng, hour=10.0, asleep=(t2 % 86400.0) >= 79200.0))
        if t2 > paused_at + 8 * 86400.0:
            levels.append(d.level)
        t2 += 300.0
    assert loop.baseline.offers_allowed(t2)
    assert sum(lv == Level.NORMAL for lv in levels) > 0.9 * len(levels)


def test_exercise_and_the_90_minutes_after_it_stay_out_of_the_baseline():
    loop = ClosedLoop()
    t = warm_up(loop, P, days=8.0)
    rng = np.random.default_rng(8)
    run(loop, t, 30, P, rng, motion=MotionClass.ACTIVE, intensity=0.4, hr_add=40)
    n0 = sum(len(r) for r in loop.baseline.rows.values())
    ds, _ = run(loop, t + 300, 60, P, rng, hr_add=5)
    assert sum(len(r) for r in loop.baseline.rows.values()) == n0
    assert all(d.signal_grade == "good" for d in ds)
    assert loop._last_features.ln_rmssd is None  # HR only, no HRV, after exercise


# ---------------------------------------------------------------- detector
def test_hrv_change_alone_does_not_confirm_a_fast_surge():
    loop = ClosedLoop()
    t = warm_up(loop, P, days=8.0)
    ds, _ = run(loop, t, 60, P, np.random.default_rng(9), hr_add=ramp(12, 6, 35), ln_rmssd_add=ramp(12, 6, -0.6))
    assert not any(d.level == Level.HIGH for d in ds)


def test_output_is_unexplained_arousal_never_panic():
    loop = ClosedLoop()
    t = warm_up(loop, P, days=8.0)
    ds, _ = run(loop, t, 60, P, np.random.default_rng(2), hr_add=ramp(12, 6, 35), breath_add=ramp(12, 6, 8), eda_add=ramp(12, 6, 1.0))
    outs = {d.output for d in ds}
    assert "unexplained_arousal" in outs and not any("panic" in str(o) for o in outs)
    flagged = [d for d in ds if d.level >= Level.RISING]
    assert all(d.confidence is not None and 0.0 <= d.confidence <= 1.0 for d in flagged)
    assert any(d.calm_context == "rest" for d in flagged)


def test_poor_signal_is_unknown_not_calm_or_attack():
    loop = ClosedLoop()
    t = warm_up(loop, P, days=8.0)
    ds, _ = run(loop, t, 30, P, np.random.default_rng(10), hr_add=40, grade="poor")
    assert all(not d.scored and d.level == Level.NORMAL for d in ds)


def test_trembling_delays_level_2_by_a_minute():
    def first_high(trembling):
        loop = ClosedLoop()
        t = warm_up(loop, P, days=8.0)
        ds, _ = run(loop, t, 60, P, np.random.default_rng(2), hr_add=ramp(12, 6, 35), breath_add=ramp(12, 6, 8),
                    eda_add=ramp(12, 6, 1.0), trembling=trembling)
        return next((d.t_end - t for d in ds if d.level == Level.HIGH), None)
    a, b = first_high(False), first_high(True)
    assert a is not None and b is not None and b >= a + 60.0


# ---------------------------------------------------------------- actions
def test_one_gentle_offer_a_week_by_default():
    loop = ClosedLoop()
    t = warm_up(loop, P, days=8.0)
    taps = 0
    rng = np.random.default_rng(11)
    for k in range(3):  # three slow builds on three days
        ds, _ = run(loop, t + k * 86400.0, 90, P, rng, hr_add=ramp(6, 60, 10), ln_rmssd_add=ramp(6, 60, -0.4), eda_add=ramp(6, 60, 0.6))
        taps += cmds(ds).count(Command.HAPTIC_TAP)
    assert taps == 1


def test_label_tap_after_an_offered_episode_and_labels_are_stored():
    loop = ClosedLoop()
    t = warm_up(loop, P, days=8.0)
    rng = np.random.default_rng(12)
    ds, t2 = run(loop, t, 90, P, rng, hr_add=ramp(6, 60, 10), ln_rmssd_add=ramp(6, 60, -0.4), eda_add=ramp(6, 60, 0.6))
    ds2, _ = run(loop, t2, 120, P, rng)
    taps = [a for d in ds + ds2 for a in d.actions if a.command == Command.PHONE_LABEL_TAP]
    assert len(taps) == 1 and "sudden_fear" in taps[0].params["options"]
    loop.label("stress", t2 + 1300)
    assert loop.labels.count("stress") == 1


def test_panic_history_defaults_to_step_down_pacer_and_silent_level_1():
    loop = ClosedLoop(profile=UserProfile(panic_disorder_history=True))
    assert loop.cfg.action.pacer_mode == "step_down" and loop.cfg.action.level1_silent


# ---------------------------------------------------------------- pipeline + emergency step
def test_session_that_does_not_settle_leads_to_a_check_in_not_a_call():
    loop = ClosedLoop()
    t = warm_up(loop, P, days=8.0)
    ds, _ = run(loop, t, 18 + 60, P, np.random.default_rng(13), hr_add=ramp(12, 6, 35), breath_add=ramp(12, 6, 8), eda_add=ramp(12, 6, 1.0))
    c = cmds(ds)
    assert Command.START_PACER in c and Command.PHONE_CHECK_IN in c
    assert Command.CALL_EMERGENCY not in c and Command.START_COUNTDOWN not in c


# ---------------------------------------------------------------- long-term notes
def test_slow_resting_hr_rise_gives_a_weekly_note_not_an_alert():
    cfg = Config().baseline
    tr = Trends(cfg)
    rng = np.random.default_rng(14)
    notes = []
    for day in range(70):
        add = 0.0 if day < 35 else 5.0
        for k in range(10):
            tr.add(features(day * 86400.0 + 36000 + k * 600, P, rng, hr_add=add))
        notes += tr.weekly(day * 86400.0 + 86000)
    assert notes.count("slow_hr_rise") == 1
