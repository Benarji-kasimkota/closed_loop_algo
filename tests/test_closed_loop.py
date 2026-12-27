"""End-to-end behaviour on feature-level synthetic scenarios.

Scenario table (Team 3 8.1 and Team 1 confounds):
  surge at rest      -> HIGH, pacer starts, red-flag question asked
  slow build at rest -> RISING (one tap), not HIGH
  cardio             -> not judged, no alert, then post-exercise lockout
  coffee (small HR)  -> no HIGH
  heat               -> RISING softened to logging only
  no RMSSD drop      -> HIGH still possible if breathing or EDA support it (Team 1 Day 1)
"""

from dataclasses import replace

import numpy as np
import pytest

from closed_loop import ClosedLoop, Config
from closed_loop.records import Command, Level, MotionClass, UserProfile
from synthetic import Person, features, run, warm_up

P = Person()


def make(profile=None, **detector_overrides):
    cfg = Config()
    cfg = replace(cfg, baseline=replace(cfg.baseline, target_days=30.0))
    if detector_overrides:
        cfg = replace(cfg, detector=replace(cfg.detector, **detector_overrides))
    loop = ClosedLoop(cfg, profile)
    t = warm_up(loop, P, days=8.0)
    return loop, t


def commands(decisions):
    return [a.command for d in decisions for a in d.actions]


def message_ids(decisions):
    return [a.params.get("message_id") for d in decisions for a in d.actions]


def ramp(n_flat, n_ramp, peak):
    return lambda i: 0.0 if i < n_flat else min(peak, peak * (i - n_flat) / max(n_ramp, 1))


def test_no_alerts_while_baseline_is_learning():
    loop = ClosedLoop()
    rng = np.random.default_rng(0)
    d = loop.process_features(features(0.0, P, rng, hr_add=40))
    assert d.level == Level.NORMAL and not d.scored
    assert "learning your baseline" in d.reasons[0]


def test_calm_rest_stays_normal():
    loop, t = make()
    ds, _ = run(loop, t, 120, P, np.random.default_rng(1))
    assert all(d.level == Level.NORMAL for d in ds)
    assert Command.START_PACER not in commands(ds)


def test_fast_surge_at_rest_starts_pacer_and_asks_red_flags():
    loop, t = make()
    ds, _ = run(loop, t, 60, P, np.random.default_rng(2), hr_add=ramp(12, 6, 35), breath_add=ramp(12, 6, 8), eda_add=ramp(12, 6, 1.0))
    assert any(d.level == Level.HIGH for d in ds)
    cmds = commands(ds)
    assert Command.START_PACER in cmds
    assert Command.PHONE_RED_FLAG_QUESTION in cmds


def test_high_without_rmssd_drop_when_breathing_supports_it():
    loop, t = make()
    ds, _ = run(loop, t, 60, P, np.random.default_rng(3), hr_add=ramp(12, 6, 35), ln_rmssd_add=0.2, breath_add=ramp(12, 6, 8))
    assert any(d.level == Level.HIGH for d in ds)


def test_hr_rise_alone_is_not_enough_for_high():
    loop, t = make()
    ds, _ = run(loop, t, 60, P, np.random.default_rng(4), hr_add=ramp(12, 6, 35), ln_rmssd_add=0.3)
    assert not any(d.level == Level.HIGH for d in ds)


def test_slow_build_gives_rising_not_high():
    loop, t = make()
    ds, _ = run(loop, t, 90, P, np.random.default_rng(5), hr_add=ramp(6, 60, 10), ln_rmssd_add=ramp(6, 60, -0.4), eda_add=ramp(6, 60, 0.6))
    levels = {d.level for d in ds}
    assert Level.RISING in levels and Level.HIGH not in levels
    assert Command.HAPTIC_TAP in commands(ds)


def test_cardio_is_not_judged_and_locks_out_afterwards():
    loop, t = make()
    rng = np.random.default_rng(6)
    ds, t = run(loop, t, 60, P, rng, motion=MotionClass.ACTIVE, intensity=0.4, hr_add=30)
    assert all(not d.scored for d in ds)
    after, _ = run(loop, t, 20, P, rng, hr_add=30)  # sitting down, HR still high
    assert all(d.level == Level.NORMAL for d in after)
    assert any("post-exercise lockout" in r for d in after for r in d.reasons)


def test_coffee_sized_rise_does_not_reach_high():
    loop, t = make()
    loop.log_coffee(t)
    ds, _ = run(loop, t, 120, P, np.random.default_rng(7), hr_add=ramp(0, 90, 6))
    assert not any(d.level == Level.HIGH for d in ds)


def test_heat_context_logs_level1_quietly():
    loop, t = make()
    ds, _ = run(loop, t, 60, P, np.random.default_rng(8), hr_add=8, ln_rmssd_add=-0.4, eda_add=0.6, temp_add=1.5, sweat_active=True)
    assert Command.HAPTIC_TAP not in commands(ds)
    assert any("heat context" in r for d in ds for r in d.reasons)


def test_fine_answers_raise_the_level1_bar():
    loop, t = make()
    start = loop.detector.state.l1_threshold
    for k in range(3):
        loop.answer("fine", t + k)
    assert loop.detector.state.l1_threshold == pytest.approx(start + 0.25)


def test_wearer_can_always_stop_the_pacer():
    loop, t = make()
    run(loop, t, 60, P, np.random.default_rng(9), hr_add=ramp(12, 6, 35), breath_add=ramp(12, 6, 8))
    act = loop.user_stop_breathing(t + 600)
    assert act.command == Command.STOP_PACER and not loop.actions.pacer.running


def test_step_down_pacer_starts_near_current_breathing():
    cfg = Config()
    cfg = replace(cfg, action=replace(cfg.action, pacer_mode="step_down"))
    loop = ClosedLoop(cfg)
    params = loop.actions.pacer_params(breathing_rate=18.0)
    assert params["mode"] == "step_down" and params["start_bpm"] == 18.0 and params["target_bpm"] == 6.0
