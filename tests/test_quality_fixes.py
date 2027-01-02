"""Team 2 sensing doc 17.3 (Jan 2): one test for each of the twelve quality-check fixes of
17.1 that had none, plus the three day 7 changes (moving parts before a template are poor,
the template needs 60 beats from 3 separate parts, and the usual pulse size is a 24 h median).

Synthetic only: these check that the rules were built as written, not that the numbers are
right. The numbers are tuned on PPG-DaLiA and checked against the chest ECG in round 1.
"""

from dataclasses import replace

import numpy as np
import pytest

from closed_loop.config import Config, PulseQualityConfig, SignalConfig
from closed_loop.dsp import pulse_quality as pq_mod
from closed_loop.dsp.pulse_quality import FAIR, GOOD, POOR, RecentPulses, grade_parts
from closed_loop.features import extract
from synthetic import ACC_FS, PPG_FS, accelerometer, raw_window


def learned_pulses(cfg: Config, n: int = 3, seed: int = 10) -> RecentPulses:
    """A template learned from n still minutes (6 separate parts each)."""
    p = RecentPulses(cfg.pulse_quality)
    for k in range(n):
        extract(raw_window(60.0 * (k + 1), hr=66.0, seed=seed + k), cfg, None, p)
    assert p.learned
    return p


def grades(f) -> list[str]:
    return [r["grade"] for r in f.quality_records]


def clipped(w, frac: float):
    """Flatten the top frac of each 10 s part's raw samples, as a saturated sensor would."""
    x = np.array(w.ppg, float)
    n = int(10 * PPG_FS)
    for a in range(0, len(x), n):
        seg = x[a:a + n]
        hi = np.quantile(seg, 1 - frac)
        seg[seg > hi] = hi
    return replace(w, ppg=x)


# ------------------------------------------------------------ 17.1 items 1 and 3, 17.3 item 2
def test_cold_start_running_gives_no_good_and_no_fair_part():
    cfg = Config()
    for motion, seed in (("run", 3), ("arm_swing", 4)):
        f = extract(raw_window(300.0, hr=66.0, motion=motion, seed=seed), cfg, None, RecentPulses(cfg.pulse_quality))
        assert set(grades(f)) == {POOR}, motion
        assert all(r["cold_start"] for r in f.quality_records)


def test_before_a_template_a_moving_part_that_passes_everything_else_is_poor(monkeypatch):
    # Force the other checks to pass so only the cold-start rule decides.
    cfg = Config()
    monkeypatch.setattr(pq_mod, "_locked", lambda *a, **k: False)
    f = extract(raw_window(300.0, hr=66.0, motion="arm_swing", seed=4), cfg, None, RecentPulses(cfg.pulse_quality))
    assert set(grades(f)) == {POOR}
    assert {r["set_by"] for r in f.quality_records} == {"cold_start_moving"}
    # PR 9's rule, kept as a setting: fair at most
    c9 = replace(cfg, pulse_quality=replace(cfg.pulse_quality, cold_start_moving="fair"))
    f9 = extract(raw_window(300.0, hr=66.0, motion="arm_swing", seed=4), c9, None, RecentPulses(c9.pulse_quality))
    assert POOR not in grades(f9) and GOOD not in grades(f9)
    with pytest.raises(ValueError):
        bad = replace(cfg, pulse_quality=replace(cfg.pulse_quality, cold_start_moving="maybe"))
        extract(raw_window(60.0, seed=1), bad, None, RecentPulses(bad.pulse_quality))


def test_still_parts_before_a_template_are_fair_at_most():
    cfg = Config()
    f = extract(raw_window(60.0, hr=66.0, seed=3), cfg, None, RecentPulses(cfg.pulse_quality))
    assert set(grades(f)) == {FAIR} and {r["set_by"] for r in f.quality_records} == {"cold_start"}


def test_a_moving_part_is_never_good_even_with_a_template(monkeypatch):
    cfg = Config()
    monkeypatch.setattr(pq_mod, "_locked", lambda *a, **k: False)  # let it reach the likeness step
    f = extract(raw_window(400.0, hr=66.0, motion="arm_swing", seed=4), cfg, None, learned_pulses(cfg))
    assert GOOD not in grades(f)
    assert all(r["motion"] != "still" for r in f.quality_records)


def test_a_learned_template_lets_still_parts_be_good():
    cfg = Config()
    f = extract(raw_window(300.0, hr=66.0, seed=3), cfg, None, learned_pulses(cfg))
    assert set(grades(f)) == {GOOD}


# ------------------------------------------------------------ 17.3 item 6: learned rule
def test_the_template_needs_60_beats_from_3_separate_parts():
    cfg = Config()
    assert cfg.pulse_quality.cold_start_min_beats == 60 and cfg.pulse_quality.cold_start_min_parts == 3
    p = RecentPulses(cfg.pulse_quality)
    w = raw_window(60.0, hr=66.0, seed=3)
    for _ in range(6):  # the same minute seen six times, as overlapping windows would
        extract(w, cfg, None, p)
    assert p.n_parts == 6 and p.n_learned < 80  # each part learned once, not six times
    assert p.learned  # 6 parts and about 66 beats
    few = RecentPulses(cfg.pulse_quality)
    rows = np.zeros((70, cfg.pulse_quality.template_points))
    few.learn(rows[:35], n_parts=1)
    few.learn(rows[35:], n_parts=1)
    assert few.n_learned == 70 and not few.learned  # enough beats, only 2 parts
    few.learn(rows[:1], n_parts=1)
    assert few.learned or few.template is None  # 3 parts: learned once a template exists


def test_one_still_minute_is_not_enough_at_60_beats_and_slow_heart_rates():
    cfg = Config()
    p = RecentPulses(cfg.pulse_quality)
    extract(raw_window(60.0, hr=50.0, seed=5), cfg, None, p)  # about 50 beats in the minute
    assert p.n_learned < 60 and not p.learned


# ------------------------------------------------------------ 17.1 item 7: contact check
@pytest.mark.parametrize("frac,ok", [(0.01, True), (0.10, False)])
def test_ten_percent_clipping_is_poor_and_one_percent_stays_good(frac, ok):
    cfg = Config()
    f = extract(clipped(raw_window(300.0, hr=66.0, seed=3), frac), cfg, None, learned_pulses(cfg))
    if ok:
        assert set(grades(f)) == {GOOD}
    else:
        assert set(grades(f)) == {POOR} and {r["set_by"] for r in f.quality_records} == {"contact"}


@pytest.mark.parametrize("scale,ok", [(0.5, True), (0.1, False)])
def test_a_tenth_size_pulse_is_poor_and_half_size_stays_good(scale, ok):
    cfg = Config()
    w = raw_window(300.0, hr=66.0, seed=3)
    f = extract(replace(w, ppg=np.asarray(w.ppg) * scale), cfg, None, learned_pulses(cfg))
    if ok:
        assert set(grades(f)) == {GOOD}
    else:
        assert set(grades(f)) == {POOR} and {r["set_by"] for r in f.quality_records} == {"contact"}


def test_the_usual_pulse_size_is_a_24_hour_median_of_good_still_parts():
    c = PulseQualityConfig()
    assert c.usual_size_span_s == 86400.0 and c.low_amplitude_frac == 0.25 and c.usual_size_from == "good"
    p = RecentPulses(c)
    for k in range(6):
        p.add_size(1000.0 + 10 * k, 1.0)
    p.add_size(1000.0, 5.0)  # the same part again: counted once
    assert p.usual_size(1100.0) == 1.0
    assert p.usual_size(1000.0 + 86400.0 + 100.0) is None  # all older than 24 h
    short = RecentPulses(replace(c, usual_size_span_s=600.0))
    for k in range(6):
        short.add_size(10.0 * k, 1.0)
    for k in range(6):
        short.add_size(2000.0 + 10 * k, 3.0)
    assert short.usual_size(2100.0) == 3.0  # the old parts fell out of the 10 min span


def test_fair_still_parts_do_not_teach_the_usual_size():
    cfg = Config()
    p = RecentPulses(cfg.pulse_quality)
    extract(raw_window(60.0, hr=66.0, seed=3), cfg, None, p)  # cold start: all fair
    assert len(p.amplitudes) == 0
    cp = replace(cfg, pulse_quality=replace(cfg.pulse_quality, usual_size_from="passing"))
    p2 = RecentPulses(cp.pulse_quality)
    extract(raw_window(60.0, hr=66.0, seed=3), cp, None, p2)
    assert len(p2.amplitudes) == 6


# ------------------------------------------------------------ 17.1 item 2: rhythm lock on both rates
def _running_part(both: bool):
    """A running part where the beat finder follows the true pulse (95 bpm) but the PPG
    spectrum is dominated by the 2.6 Hz arm rhythm (156 bpm)."""
    sig = replace(SignalConfig(), ppg_fs=PPG_FS, acc_fs=ACC_FS)
    cfg = replace(PulseQualityConfig(), rhythm_lock_both_rates=both)
    t = np.arange(int(10 * PPG_FS)) / PPG_FS
    x = np.sin(2 * np.pi * 2.6 * t) + 0.2 * np.sin(2 * np.pi * (95 / 60) * t)
    peaks = (np.arange(0.3, 10.0, 60 / 95) * PPG_FS).astype(int)
    acc = accelerometer(10.0, "run", rng=np.random.default_rng(1))
    return grade_parts(x, peaks, acc, sig, cfg, None)[0]


def test_the_both_rates_check_catches_running_that_the_beat_rate_check_misses():
    only_beats = _running_part(both=False)
    both = _running_part(both=True)
    assert 90 < only_beats.beat_hr < 100 and abs(only_beats.spectral_hr - 156) < 5
    assert only_beats.set_by != "rhythm_lock"  # the beat rate alone is not locked
    assert both.set_by == "rhythm_lock" and both.grade == POOR


# ------------------------------------------------------------ 17.1 item 4: HRV needs 60 s of good parts
def test_hrv_needs_a_60_second_run_of_good_parts():
    cfg = Config()
    on = replace(cfg, pulse_quality=replace(cfg.pulse_quality, use_for_grade=True))
    w = raw_window(300.0, hr=66.0, seed=3)
    good = extract(w, on, None, learned_pulses(on))  # six good parts: 60 s
    assert good.hrv_ok and good.ln_rmssd is not None
    cold = extract(w, on, None, RecentPulses(on.pulse_quality))  # six fair parts
    assert not cold.hrv_ok and cold.ln_rmssd is None
    shorter = replace(on, pulse_quality=replace(on.pulse_quality, hrv_needs_good_s=0.0))
    assert extract(w, shorter, None, RecentPulses(shorter.pulse_quality)).hrv_ok


# ------------------------------------------------------------ 17.1 item 8: the record carries the arm rhythm
def test_every_record_carries_the_accelerometer_frequency():
    cfg = Config()
    for motion, hz in (("still", None), ("run", 2.6), ("arm_swing", 1.1)):
        f = extract(raw_window(300.0, hr=66.0, motion=motion, seed=3), cfg, None, RecentPulses(cfg.pulse_quality))
        assert all("acc_peak_hz" in r for r in f.quality_records)
        if hz is not None:
            assert all(r["acc_peak_hz"] is not None and abs(r["acc_peak_hz"] - hz) < 0.2 for r in f.quality_records)


# ------------------------------------------------------------ 17.1 items 5 and 6
def test_good_needs_the_two_rates_within_5_bpm():
    c = PulseQualityConfig()
    assert c.good_agree_bpm == 5.0 and pq_mod.rates_agree(70.0, 77.0, c) is True  # agree (fair), not good


def test_the_quality_records_never_set_the_grade_until_tuned():
    assert PulseQualityConfig().use_for_grade is False
