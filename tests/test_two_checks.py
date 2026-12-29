"""Team 3's two-check method (Feasibility Report, Dec 28): synthetic checks only."""

from dataclasses import replace

import numpy as np
import pytest

from closed_loop.baseline import Baseline
from closed_loop.config import PROVENANCE, BaselineConfig, Config, TwoCheckConfig
from closed_loop.pipeline import ClosedLoop
from closed_loop.records import Command, Features, Level, MotionClass
from closed_loop.two_checks import TwoCheck, min_rank_p

from synthetic import Person, ramp, run, warm_up

P = Person()
DAY = 86400.0


def feat(t, hr, motion=MotionClass.STILL, asleep=False, grade="good"):
    return Features(t_end=t, motion=motion, motion_intensity=0.005, rhythmic_motion=False, hr=hr, safety_hr=hr,
                    hr_ok=True, hrv_ok=True, asleep=asleep, hour_of_day=10.0, signal_grade=grade)


def baseline_with(hr_values, t_end):
    """A frozen baseline whose rows (one per 10 s) end at t_end."""
    b = Baseline(BaselineConfig())
    rng = np.random.default_rng(0)
    n = len(hr_values)
    for i, hr in enumerate(hr_values):
        b.add_calm(replace(feat(t_end - (n - i) * 10.0, hr + rng.normal(0, 0.5)), ln_rmssd=3.8))
    return b


def feed(tc, b, t0, hrs, z_of, **kw):
    """Feed one window every 10 s; returns the results of every test that ran."""
    out = []
    for i, hr in enumerate(hrs):
        f = feat(t0 + i * 10.0, hr, **kw)
        tc.push(f, z_of(hr))
        r = tc.step(f.t_end, f, b)
        if r is not None:
            out.append(r)
    return out


def z_of(hr):
    return (hr - 66.0) / 3.0


NOW = 40 * DAY
BASE = baseline_with([66.0] * 2000, NOW - 4 * DAY)  # older than the 3-day lag


def test_every_two_check_setting_has_a_source():
    for name in [f"two_check.{k}" for k in TwoCheckConfig.__dataclass_fields__]:
        assert name in PROVENANCE, name


def test_calm_data_never_opens_the_gate_and_runs_no_test():
    tc = TwoCheck(TwoCheckConfig())
    rng = np.random.default_rng(1)
    res = feed(tc, BASE, NOW, list(66 + rng.normal(0, 1.5, 360)), z_of)
    assert res == [] and len(tc.tests) == 0


def test_new_sustained_rise_at_rest_passes_both_checks():
    tc = TwoCheck(TwoCheckConfig())
    hrs = [66.0] * 60 + [82.0] * 40  # 10 min calm, then a rise held for over 5 min
    res = feed(tc, BASE, NOW, hrs, z_of)
    assert len(res) == 1 and res[0].passed and res[0].reason == "both checks agree"
    assert res[0].short_p < res[0].alpha and res[0].long_p < res[0].alpha


def test_rise_that_did_not_just_start_fails_the_short_check():
    tc = TwoCheck(TwoCheckConfig())
    tc.gate_open = True  # pretend the gate was already open, so the next due test runs now
    tc.last_test_t = NOW - 1e6
    hrs = [82.0] * 100  # raised for over 15 minutes: nothing changed in the last 5
    res = feed(tc, BASE, NOW, hrs, z_of)
    assert res and not any(r.passed for r in res)
    assert any("short check does not" in r.reason for r in res)


def test_rise_that_is_usual_for_this_person_fails_the_long_check():
    tc = TwoCheck(TwoCheckConfig())
    high_base = baseline_with([82.0] * 2000, NOW - 4 * DAY)  # this person used to sit at 82
    res = feed(tc, high_base, NOW, [66.0] * 60 + [82.0] * 40, z_of)
    assert len(res) == 1 and not res[0].passed
    assert "long check does not" in res[0].reason


def test_baseline_newer_than_the_lag_is_not_used():
    tc = TwoCheck(TwoCheckConfig())
    recent = baseline_with([66.0] * 2000, NOW - 1 * DAY)  # all rows inside the 3-day lag
    res = feed(tc, recent, NOW, [66.0] * 60 + [82.0] * 40, z_of)
    assert len(res) == 1 and not res[0].passed and res[0].n_baseline == 0
    assert "too small" in res[0].reason


def test_gate_needs_rest_and_awake():
    hrs = [66.0] * 60 + [82.0] * 40
    for kw in ({"motion": MotionClass.LIGHT}, {"asleep": True}):
        tc = TwoCheck(TwoCheckConfig())
        assert feed(tc, BASE, NOW, hrs, z_of, **kw) == []


def test_poor_windows_are_left_out():
    tc = TwoCheck(TwoCheckConfig())
    assert feed(tc, BASE, NOW, [66.0] * 60 + [82.0] * 40, z_of, grade="poor") == []


def test_alpha_comes_from_the_offer_budget():
    tc = TwoCheck(TwoCheckConfig())
    assert tc.alpha(NOW) == pytest.approx(0.05)  # 1 / 14 assumed tests, capped at the usual 0.05
    tc.tests.extend(NOW - np.arange(100) * 3000.0)  # 100 tests in the last week
    assert tc.alpha(NOW) == pytest.approx(1 / 100)
    one_a_day = TwoCheck(TwoCheckConfig(offers_per_week_for_alpha=7.0))
    one_a_day.tests.extend(NOW - np.arange(100) * 3000.0)
    assert one_a_day.alpha(NOW) == pytest.approx(0.05)
    tc.tests.extend([NOW - 8 * DAY] * 50)  # older than a week: dropped
    assert tc.alpha(NOW) == pytest.approx(1 / 100)


def test_short_check_says_when_alpha_is_out_of_reach():
    """v0.2 rank mode only: the autocorrelation-aware t-test (default since day 3) has no such floor."""
    assert min_rank_p(5, 5) == pytest.approx(1 / 252)
    tc = TwoCheck(TwoCheckConfig(reading_spacing="every_minute"))
    tc.tests.extend(NOW - np.arange(400) * 1000.0)  # alpha 1/400 is below 1/252
    res = feed(tc, BASE, NOW, [66.0] * 60 + [82.0] * 40, z_of)
    assert res and not res[0].passed and "cannot reach alpha" in res[0].reason


def test_kernel_landmarks_long_check_runs_but_is_weak_with_five_readings():
    """Finding for Team 3: with 5 minute readings the Kernel Landmarks test cannot confirm even a
    16 bpm rise at alpha 0.05, while the rank test can. It needs more readings than the short window gives."""
    kl = feed(TwoCheck(TwoCheckConfig(long_test="kernel_landmarks")), BASE, NOW, [66.0] * 60 + [82.0] * 40, z_of)
    rank = feed(TwoCheck(TwoCheckConfig(long_test="rank")), BASE, NOW, [66.0] * 60 + [82.0] * 40, z_of)
    assert len(kl) == 1 and kl[0].long_p is not None
    assert rank[0].long_p < 0.05 and kl[0].long_p > rank[0].long_p


def test_retest_waits_while_the_gate_stays_open():
    tc = TwoCheck(TwoCheckConfig())
    res = feed(tc, BASE, NOW, [66.0] * 60 + [82.0] * 150, z_of)  # gate open about 20 min
    times = [r.t for r in res]
    assert len(times) >= 2 and all(b - a >= 600.0 for a, b in zip(times, times[1:]))


# ---------------------------------------------------------------- in the pipeline
def commands(ds):
    return [a.command for d in ds for a in d.actions]


def test_short_rise_is_logged_not_offered():
    loop = ClosedLoop()
    t = warm_up(loop, P, days=8.0)
    bump = lambda i: 10.0 if 6 <= i < 24 else 0.0  # three minutes raised, then back
    ds, _ = run(loop, t, 60, P, np.random.default_rng(21), hr_add=bump, ln_rmssd_add=lambda i: -0.4 if 6 <= i < 24 else 0.0,
                eda_add=lambda i: 0.6 if 6 <= i < 24 else 0.0)
    assert any(d.level == Level.RISING for d in ds)
    assert Command.HAPTIC_TAP not in commands(ds)
    logged = [a for d in ds for a in d.actions if a.command == Command.LOG_ONLY]
    assert any(a.params.get("reason") == "the two checks have not agreed" for a in logged)


def test_offer_comes_when_the_checks_agree_later_in_the_episode():
    loop = ClosedLoop()
    t = warm_up(loop, P, days=8.0)
    ds, _ = run(loop, t, 90, P, np.random.default_rng(5), hr_add=ramp(6, 60, 10), ln_rmssd_add=ramp(6, 60, -0.4), eda_add=ramp(6, 60, 0.6))
    first_rising = next(i for i, d in enumerate(ds) if d.level == Level.RISING)
    first_tap = next(i for i, d in enumerate(ds) if Command.HAPTIC_TAP in [a.command for a in d.actions])
    assert first_tap > first_rising
    assert ds[first_tap].two_check["passed"] and commands(ds).count(Command.HAPTIC_TAP) == 1


def test_turning_the_checks_off_gives_the_v02_behaviour():
    cfg = replace(Config(), two_check=TwoCheckConfig(enabled=False))
    loop = ClosedLoop(cfg)
    t = warm_up(loop, P, days=8.0)
    bump = lambda i: 10.0 if 6 <= i < 24 else 0.0
    ds, _ = run(loop, t, 60, P, np.random.default_rng(21), hr_add=bump, ln_rmssd_add=lambda i: -0.4 if 6 <= i < 24 else 0.0,
                eda_add=lambda i: 0.6 if 6 <= i < 24 else 0.0)
    assert Command.HAPTIC_TAP in commands(ds)
    assert all(d.two_check is None for d in ds)


def test_level2_is_not_held_back_by_the_checks():
    loop = ClosedLoop()
    t = warm_up(loop, P, days=8.0)
    ds, _ = run(loop, t, 60, P, np.random.default_rng(2), hr_add=ramp(12, 6, 35), breath_add=ramp(12, 6, 8), eda_add=ramp(12, 6, 1.0))
    assert Command.START_PACER in commands(ds)
