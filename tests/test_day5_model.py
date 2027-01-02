"""Phase B day 5 (Dec 31): Team 2's pulse quality check, Team 3's rise-slope and two-signal
rules and shape round (R1-R6), Team 1's label record and level rules (with Team 3 14.5).

Synthetic only. These tests check that the specs were built as written; whether the
numbers are right is for the public-data round and, later, the pilot.
"""

from dataclasses import replace

import numpy as np
import pytest

from closed_loop.adaptive import LevelRules, TwoLevels, match_stated_start, rise_stretches
from closed_loop.config import AdaptiveConfig, Config, PulseQualityConfig, ShapeConfig
from closed_loop.dsp.pulse_quality import QualityRecord, RecentPulses, minute_agrees, rates_agree
from closed_loop.features import extract
from closed_loop.harness import runner
from closed_loop.harness import shape_round as sr
from closed_loop.labels import Label, LabelLog
from closed_loop.messages import MESSAGES
from closed_loop.pipeline import ClosedLoop
from closed_loop.records import Command, MotionClass
from closed_loop.shape_rules import (EVENING, FAST, LIVE, NO_RISE, NOT_JUDGED, PLATEAU, SLOW, UNKNOWN, Minute, ShapeRules,
                                     inject_rise, part_a, part_b, rise_slope)
from synthetic import raw_window

DAY = 86400.0


# ---------------------------------------------------------------- Team 2: pulse quality
def test_rates_agree_uses_the_larger_of_8_bpm_and_10_percent():
    c = PulseQualityConfig()
    assert rates_agree(70.0, 77.0, c) is True and rates_agree(70.0, 79.0, c) is False
    assert rates_agree(150.0, 164.0, c) is True  # 10% of 150 is 15
    assert rates_agree(None, 70.0, c) is None and rates_agree(70.0, None, c) is None


def test_minute_agrees_needs_5_of_6_parts_and_never_returns_false():
    c = PulseQualityConfig()
    good = QualityRecord(0, 10, "good", True, "still", "likeness", 0.95, 70.0, 71.0)
    bad = QualityRecord(0, 10, "poor", False, "light", "agreement", 0.5, 70.0, 90.0)
    assert minute_agrees([good] * 5 + [bad], c) is True
    assert minute_agrees([good] * 4 + [bad] * 2, c) is None  # Team 3 14.3: unknown, not disagreement
    assert minute_agrees([good] * 4 + [bad] * 2, c, min_pass=4) is True


def test_clean_still_pulse_writes_one_record_per_part_and_agrees():
    cfg = Config()
    pulses = RecentPulses(cfg.pulse_quality)
    f = extract(raw_window(60.0, hr=66.0, seed=1), cfg, None, pulses)
    assert f.quality_records is not None and len(f.quality_records) == 6
    r = f.quality_records[0]
    assert set(r) >= {"t0", "t1", "grade", "agree", "motion", "set_by", "likeness"}
    assert sum(x["grade"] != "poor" and x["agree"] is True for x in f.quality_records) >= 5
    assert f.minute_agrees is True and pulses.template is not None  # learned from still, good parts


def test_arm_swing_is_graded_poor_by_the_quality_records():
    cfg = Config()
    f = extract(raw_window(60.0, hr=66.0, motion="arm_swing", seed=2), cfg, None, RecentPulses(cfg.pulse_quality))
    poor = sum(x["grade"] == "poor" for x in f.quality_records)
    assert poor >= 3 and f.minute_agrees is None
    assert {x["set_by"] for x in f.quality_records if x["grade"] == "poor"} <= {
        "too_few_beats", "rhythm_lock", "agreement", "likeness"}


def test_quality_records_do_not_set_the_grade_unless_asked():
    assert PulseQualityConfig().use_for_grade is False


# ---------------------------------------------------------------- Team 3: rise slope
def rows_from(hrs, t0=0.0, agrees=True):
    return [Minute(t0 + 60.0 * (i + 1), h, agrees) for i, h in enumerate(hrs)]


def slope(hrs, held_min=10, rest=65.0, floor=12.0, **kw):
    cfg = replace(ShapeConfig(rise_slope=True), **kw)
    rows = rows_from(hrs)
    t1 = rows[-1].t
    return rise_slope(rows, t1 - held_min * 60.0, t1, rest, floor, cfg)


def flat_then(ramp_min, amp, held=10, pre=45, base=65.0, jump=0):
    return [m.hr for m in inject_rise([base] * (pre + ramp_min + held), 0.0, ramp_min, amp, held, jump)]


def test_fast_rise_keeps_the_live_offer():
    v = slope(flat_then(4, 25.0))
    assert v.onset == FAST and v.action == LIVE and v.rise_s <= 600


def test_slow_rise_needs_the_extra_margin_for_a_live_offer():
    # a 30 min ramp: the 40 min pre-level gap sees the whole ramp
    big = slope(flat_then(30, 30.0))
    assert big.onset == SLOW and big.action == LIVE  # held 30 bpm over rest clears 12 + 5
    small = slope(flat_then(30, 14.0))
    assert small.onset == SLOW and small.action == EVENING


def test_late_jump_counts_as_fast():
    v = slope(flat_then(25, 30.0, jump=3))
    assert v.late_jump and v.onset == FAST and v.action == LIVE


def test_drift_guard_sends_hours_above_resting_to_the_evening_list():
    drift = slope([75.0] * 180)  # sat 10 bpm over resting for hours
    assert drift.onset == NOT_JUDGED and drift.action == EVENING and "drift" in drift.reason


def test_drift_window_ends_where_the_pre_level_starts():
    # Team 3 14.2 fix: 3 h of flat history, then a 30 min ramp of 30 bpm. The ramp sits after
    # the drift window, so it cannot trip the guard and is read as a slow rise
    v = slope(flat_then(30, 30.0, pre=180))
    assert v.onset == SLOW and v.action == LIVE and "drift" not in v.reason
    # with 1 h of history and a 40 bpm ramp, the old window (ending at the held window, which
    # holds the ramp) trips the guard; the new one has too few minutes to vote
    hrs = flat_then(30, 40.0, pre=60)
    assert slope(hrs).onset == SLOW
    old = slope(hrs, drift_ends_at_pre_level=False, drift_min_good_minutes=6, drift_stat="mean")
    assert old.onset == NOT_JUDGED and "drift" in old.reason


def test_drift_guard_has_no_vote_with_under_60_good_minutes():
    # 59 good minutes 10 bpm over resting before the pre-level: no vote, so it does not block
    # (190 minutes: the drift window is minutes 10-130, the pre-level 130-140, held 180-190)
    hrs = [None] * 61 + [75.0] * 59 + [None] * 10 + [65.0] * 60
    v = slope(hrs)
    assert "drift" not in v.reason
    hrs = [None] * 60 + [75.0] * 60 + [None] * 10 + [65.0] * 60
    assert "drift" in slope(hrs).reason


def test_missing_pre_level_takes_the_slow_rise_path():
    short = slope([None] * 50 + [80.0] * 10)  # 80 is under 65 + 12 + 5
    assert short.onset == NOT_JUDGED and short.action == EVENING
    high = slope([None] * 50 + [85.0] * 10)  # clears the gate by the extra 5 bpm
    assert high.onset == NOT_JUDGED and high.action == LIVE
    old = slope([None] * 50 + [85.0] * 10, no_pre_level="evening")
    assert old.action == EVENING


def test_pre_level_gap_must_cover_the_per_person_cap():
    with pytest.raises(ValueError):
        ShapeRules(ShapeConfig(rise_slope=True, pre_gap_s=900))
    ShapeRules(ShapeConfig(rise_slope=True))  # 40 min gap, 40 min cap
    ShapeRules(ShapeConfig(pre_gap_s=900))  # rule off: not checked


def test_no_rise_takes_the_slow_rise_path_as_a_plateau():
    # Team 3 15.2 (Jan 1): PR 8 gave a rise of 0 a live offer; a rise under 5 bpm is now a
    # plateau and takes the slow-rise path: live only with the extra margin
    v = slope([65.0] * 80)
    assert v.onset == PLATEAU and v.action == EVENING and "plateau" in v.reason
    high = slope([90.0] * 80)  # stepped up long ago and stayed: 25 over rest clears 12 + 5
    assert high.onset == PLATEAU and high.action == LIVE


def test_team_3_pre_gap_reads_long_ramps_as_fast():
    # Day 5 finding, fixed by Team 3's 40 min gap: with the old 15 min gap, a 30 min ramp
    # starts before the pre-level ends, so only its last part is timed and it reads as fast
    v = slope(flat_then(30, 30.0), pre_gap_s=900, drift_max_above_rest_bpm=99, t20_rule="last_below")
    assert v.onset == FAST
    # Team 3 16.2 N1 searches for the 20% minute from the start of the pre-level stretch, so the
    # same ramp is timed whole and reads slow even with the old 15 min gap
    assert slope(flat_then(30, 30.0), pre_gap_s=900, drift_max_above_rest_bpm=99).onset != FAST


def test_per_person_limit_after_three_episode_days_capped_at_40_min():
    sh = ShapeRules(ShapeConfig(rise_slope=True))
    assert sh.limit_s() == 600
    sh.confirmed += [(0, 600.0), (1, 800.0)]
    assert sh.limit_s() == 600  # two days: not yet
    sh.confirmed.append((2, 1000.0))
    assert sh.limit_s() == 1.5 * 1000.0
    sh.confirmed.append((3, 2400.0))
    assert sh.limit_s() == 2400.0  # 1.5 x 40 min is capped at 40 min


# ---------------------------------------------------------------- Team 3: two signals
def test_part_a_needs_80_percent_of_held_minutes_to_agree():
    rows = rows_from([70.0] * 10)
    assert part_a(rows, 0.0, 600.0, ShapeConfig())[0]
    rows = rows_from([70.0] * 7) + [Minute(60.0 * (8 + i), 70.0, None) for i in range(3)]
    ok, share = part_a(rows, 0.0, 600.0, ShapeConfig())
    assert not ok and share == pytest.approx(0.7)


def test_part_b_missing_skin_conductance_never_blocks():
    c = ShapeConfig(eda_mode="veto")
    assert part_b(rows_from([70.0] * 10), 0.0, 600.0, c) == (False, "EDA missing or poor: never blocks")
    # Team 3 M4: H is compared with the pre-level stretch P; the level not above P and no
    # responses vetoes (small wobble so the stuck-sensor check does not mark it poor)
    flat = [Minute(60.0 * (i + 1), 70.0, True, 2.0 + 0.001 * (i % 2), 0.0) for i in range(60)]
    assert part_b(flat, 3000.0, 3600.0, c)[0]
    assert not part_b(flat, 3000.0, 3600.0, ShapeConfig(eda_mode="off"))[0]


def test_unknown_beats_evening_beats_live():
    sh = ShapeRules(ShapeConfig(rise_slope=True, two_signal=True))
    for i in range(150):
        sh.log.add(60.0 * (i + 1), 75.0, None)  # drifted and no agreement
    v = sh.check(150 * 60.0, 600.0, 65.0, 12.0)
    assert v["action"] == UNKNOWN and any("Part A" in r for r in v["reasons"])


def test_shape_rules_are_off_by_default():
    assert not ShapeRules(ShapeConfig()).active


# ---------------------------------------------------------------- wiring
def test_held_opening_goes_to_the_evening_list_not_a_live_offer():
    cfg = replace(Config(), shape=replace(Config().shape, rise_slope=True))
    loop = ClosedLoop(cfg)
    loop.actions.resting_hr = 65.0
    for i in range(150):
        loop.shape.log.add(60.0 * (i + 1), 75.0, True)  # drift guard
    f = type("F", (), {"as_dict": lambda self: {}, "hr": 80.0})()
    tc = loop._shape_check(150 * 60.0, f, {"hr": 2.0}, {"passed": True})
    assert tc["passed"] is False and tc["shape"]["action"] == EVENING
    assert loop.surges.surges[-1].source == "slope_hold" and loop.shape_holds[-1]["action"] == EVENING


# ---------------------------------------------------------------- Team 1: label record
def test_label_record_carries_team_1_fields():
    log = LabelLog(Config().labels)
    lab = log.add(1000.0, 1000.0 + 5 * 3600.0, "sudden_fear", "evening_check")
    d = lab.as_dict()
    for k in ("delay_h", "live", "stated_start_t", "built_fast", "symptom_count", "strength",
              "low_confidence", "episode_id", "level_note"):
        assert k in d
    assert d["delay_h"] == 5.0 and d["live"] is False


def test_live_tap_and_evening_moment_within_30_min_are_one_episode():
    log = LabelLog(Config().labels)
    a = log.add(1000.0, 1100.0, "sudden_fear", "after_episode")
    b = log.add(1000.0 + 1500.0, 20 * 3600.0, "sudden_fear", "evening_check")
    c = log.add(1000.0 + 4000.0, 20 * 3600.0, "stress", "evening_check")
    assert a.episode_id == b.episode_id != c.episode_id


def test_chest_pain_or_breathing_tap_shows_the_911_line():
    log = LabelLog(Config().labels)
    lab = log.add(0.0, 0.0, "sudden_fear", "after_episode")
    log.add_symptoms(lab.id, {"symptoms": ["chest", "dizzy"]})
    acts = log.safety_line(lab)
    assert acts and acts[0].params["message_id"] == "symptom_safety_line"
    assert "9-1-1" in MESSAGES["symptom_safety_line"]
    other = log.add(0.0, 0.0, "sudden_fear", "after_episode")
    log.add_symptoms(other.id, {"symptoms": ["dizzy", "shaking"]})
    assert log.safety_line(other) == []


# ---------------------------------------------------------------- Team 1 + Team 3 14.5: level rules
def lab(choice, *, live=True, day=0, built_fast=None, n_sym=None, delay_h=0.0, low=False, i=[0]):
    i[0] += 1
    t = day * DAY + 12 * 3600.0
    x = Label(i[0], t, t + delay_h * 3600.0, choice, "after_episode" if live else "evening_check")
    x.day, x.built_fast, x.symptom_count, x.low_confidence = day, built_fast, n_sym, low
    return x


def rules(**kw):
    return LevelRules(TwoLevels(AdaptiveConfig(**kw)))


def test_episode_level_moves_only_on_full_symptom_panic():
    r = rules()
    limited = lab("sudden_fear", built_fast=True, n_sym=3)
    r.consider(limited, 30.0)
    assert r.levels.episode is None and not limited.confirmed and "fewer than 4" in limited.level_note
    # Team 1 and Team 3 (Jan 1): a slow-building full-symptom episode now counts; with the
    # setting off it moves nothing, as on day 5
    off = rules(slow_building_counts=False)
    slow = lab("sudden_fear", built_fast=False, n_sym=6)
    off.consider(slow, 30.0)
    assert off.levels.episode is None and not slow.confirmed
    full = lab("sudden_fear", built_fast=True, n_sym=4, day=1)
    r.consider(full, 30.0)
    assert full.confirmed and r.levels.episode == 30.0 and r.levels.episode_days == {1}


def test_stress_and_dont_remember_move_nothing():
    r = rules()
    r.levels.episode = 25.0
    s = lab("stress")
    r.consider(s, 30.0)
    assert "panic-sized" in s.level_note and r.levels.episode == 25.0 and r.levels.ordinary is None
    d = lab("dont_remember")
    r.consider(d, 5.0)
    assert "not a calm day" in d.level_note and not r.pending


def test_weights_are_an_eighth_live_and_a_sixteenth_evening():
    r = rules(one_move_per_day=False)
    r.consider(lab("sudden_fear", built_fast=True, n_sym=5), 40.0)
    r.consider(lab("sudden_fear", built_fast=True, n_sym=5), 48.0)
    assert r.levels.episode == 40.0 + 8.0 / 8
    r.consider(lab("sudden_fear", live=False, built_fast=True, n_sym=5), 57.0)
    assert r.levels.episode == pytest.approx(41.0 + 16.0 / 16)


def test_one_move_per_day_and_episode_days_counted_once():
    r = rules()
    r.consider(lab("sudden_fear", built_fast=True, n_sym=5, day=4), 40.0)
    second = lab("sudden_fear", built_fast=True, n_sym=5, day=4)
    r.consider(second, 60.0)
    assert r.levels.episode == 40.0 and second.confirmed and "already moved today" in second.level_note
    assert r.levels.confirmed_count == 1


def test_ordinary_level_learns_only_from_closed_days_with_no_episode():
    r = rules()
    r.consider(lab("body", day=0), 10.0)
    r.consider(lab("nothing", day=0), 6.0)
    assert r.levels.ordinary is None  # waits for the day to close
    r.close_days_before(1)
    assert r.levels.ordinary is not None and r.levels.n_ordinary == 1  # one move for the day
    r.consider(lab("body", day=2), 10.0)
    r.consider(lab("sudden_fear", day=2, built_fast=True, n_sym=2), 30.0)  # any panic label that day
    r.close_days_before(3)
    assert r.levels.n_ordinary == 1


def test_late_fast_and_passive_answers_move_nothing():
    r = rules()
    old = lab("sudden_fear", built_fast=True, n_sym=6, delay_h=40.0)
    r.consider(old, 30.0)
    assert "36 h" in old.level_note and r.levels.episode is None
    quick = lab("sudden_fear", built_fast=True, n_sym=6, low=True)
    r.consider(quick, 30.0)
    assert "too fast" in quick.level_note
    auto = lab("body")
    r.consider(auto, 10.0, auto=True)
    assert "passive" in auto.level_note and not r.pending
    two = lab("sudden_fear", built_fast=True, n_sym=6)
    r.consider(two, 30.0, two_candidates=True)
    assert "two rises" in two.level_note and r.levels.episode is None


def test_stated_start_picks_one_rise_or_records_only():
    hist = [(t, 70.0, 0.2, {}) for t in range(0, 600, 60)]
    hist += [(t, 85.0, 1.6, {}) for t in range(600, 900, 60)]
    hist += [(t, 70.0, 0.2, {}) for t in range(900, 1300, 60)]
    hist += [(t, 88.0, 1.8, {}) for t in range(1300, 1700, 60)]
    spans = rise_stretches(hist, 1700.0, 1800.0, 1.0, 120.0)
    assert len(spans) == 2
    assert len(match_stated_start(spans, 1400.0, False, 120.0)) == 1
    assert len(match_stated_start(spans, 100.0, True, 120.0)) == 0
    assert len(match_stated_start(spans, 1700.0 - 1800.0 + 900.0, True, 900.0)) == 2


# ---------------------------------------------------------------- pipeline: Team 1 flow
def test_panic_tap_offers_the_pacer_and_asks_symptoms_in_the_evening():
    loop = ClosedLoop()
    acts = loop.label("sudden_fear", 1000.0, started="5_min")
    assert [a.command for a in acts] == [Command.PHONE_MESSAGE, Command.PHONE_OFFER_BREATHING]
    lab0 = loop.label_log.labels[-1]
    assert lab0.stated_start_t == 700.0
    ev = loop.evening.build(20.5 * 3600.0, 20.5, loop.surges, loop.symptoms_for_evening)
    keys = [q["key"] for q in ev.params["symptom_questions"]]
    assert keys == ["built_fast", "symptoms", "strength"] and ev.params["surges"] == []
    with pytest.raises(ValueError):
        loop.label("sudden_fear", 1000.0, started="yesterday")


def test_symptom_answers_confirm_the_label_and_return_the_safety_line():
    loop = ClosedLoop()
    loop.actions.resting_hr = 65.0
    loop.history.extend([(900.0 + 10 * i, 95.0, 2.0, {}) for i in range(10)])
    loop.label("sudden_fear", 1000.0)
    lab0 = loop.label_log.labels[-1]
    out = loop.label_symptoms(lab0.id, {"built_fast": True, "symptoms": ["heart", "breath", "shaking", "chest"],
                                         "strength": 8})
    assert lab0.confirmed and lab0.strength == 8 and loop.levels.episode == pytest.approx(30.0)
    assert out and out[0].params["message_id"] == "symptom_safety_line"


def test_too_fast_answer_is_low_confidence():
    loop = ClosedLoop()
    loop.label("stress", 1000.0, answer_s=0.4)
    assert loop.label_log.labels[-1].low_confidence


# ---------------------------------------------------------------- shape round (T11)
def fake_rows(n, event_at=None, two_check_at=(), flags_at=(), shape_at=None):
    out = []
    for i in range(n):
        t = 10.0 * i
        out.append({"t": t, "hr": 66.0, "grade": "good", "motion": "still", "asleep": False, "armed": True,
                    "event": "during" if event_at and event_at[0] <= t < event_at[1] else None,
                    "two_check": t in two_check_at, "flags": ["x"] if t in flags_at else [],
                    "shape": shape_at.get(t) if shape_at else None, "minute_agrees": True, "hr_ok": True})
    return out


def test_openings_split_inside_and_outside_the_stress_task():
    rows = fake_rows(100, event_at=(300.0, 600.0), two_check_at=(100.0, 400.0, 500.0), shape_at={700.0: EVENING})
    assert sr._openings(rows) == {"during": 2, "outside": 1, "evening": 1, "unknown": 0}
    assert sr._events(rows) == [(300.0, 590.0)]


def test_r5_injections_on_quiet_minutes():
    rows = fake_rows(6 * 150)  # flat quiet minutes
    cfg = Config()
    for gap in (900, 2400):
        r5 = sr.r5_injections(rows, cfg, 20.0, 100, gap)
        bk = r5["by_kind"]
        assert r5["quiet_stretches"] == 1 and all(bk[k]["n"] == 100 for k in sr.KINDS)
        assert bk["fast"]["pass"] == 100
        assert bk["slow"]["evening"] + bk["slow"]["live"] == 100
    # with the 40 min gap, no slow rise gets a live offer without the margin
    assert sr.r5_injections(rows, cfg, 20.0, 100, 2400)["by_kind"]["slow"]["live_without_margin"] == 0


def test_team_3_gap_can_give_slow_rises_a_live_offer_without_the_margin():
    # Day 5 finding (OPEN_QUESTIONS): with only 37 quiet minutes of history (so the drift guard
    # has little to go on) and the 15 min gap, a 30 min ramp is timed from inside the ramp and
    # read as fast
    cfg = replace(ShapeConfig(rise_slope=True), pre_gap_s=900, drift_max_above_rest_bpm=99,
                  t20_rule="last_below")  # the PR 9 reading; the Jan 2 median rule is tested below
    quiet = [66.0] * 37
    rows = inject_rise(quiet, 0.0, 26, 22.0, 10)
    t1 = rows[-1].t
    v = rise_slope(rows, t1 - 600, t1, 66.0, 20.0, cfg)
    assert v.onset == FAST and v.action == LIVE  # 22 bpm held is under 20 + 5 over rest: no margin


def test_shape_round_plumbing(monkeypatch):
    calls = []

    def fake_replay(rec, cfg, **kw):
        calls.append(cfg.shape.rise_slope)
        on = cfg.shape.rise_slope
        rows = fake_rows(6 * 120, event_at=(3000.0, 4000.0), two_check_at=(3500.0,) + (() if on else (100.0,)))
        loop = type("L", (), {"actions": type("A", (), {"resting_hr": 66.0})()})()
        return {"rows": rows, "loop": loop}

    monkeypatch.setattr(runner, "replay", fake_replay)
    lim = runner.DEFAULT_LIMITS
    out = sr.shape_round([object()], Config(), {"one_a_week": {}, "one_a_day": {}}, lim)
    assert len(calls) == 3 + 1 + 3  # off, on, veto per preset; 4 of 6 once
    week, day = out
    assert week["R2"]["openings_outside_stress"] == 0 and week["R2"]["pass"]
    assert day["R1"]["pass"] and week["R3"]["kept_on"] == 1.0 and week["R6"]["pass"]
    assert week["unknown_4_vs_5"]["keep_5_of_6"] is True
    v = runner.judge(out, lim)["T11_shape"]
    assert set(v) == {"one_a_week", "one_a_day"}


def test_run_all_can_run_the_shape_round(monkeypatch):
    seen = {}
    monkeypatch.setattr(sr.ShapeRun, "add", lambda self, rec: seen.setdefault("added", True))
    monkeypatch.setattr(sr.ShapeRun, "results", lambda self: [])
    import inspect
    assert "shape" in inspect.signature(runner.run_all).parameters


def test_r5_late_jumps_keep_their_offer_with_the_40_min_gap():
    # a jump of exactly half the rise counts as late, despite float rounding (found on day 5)
    rows = fake_rows(6 * 240)
    bk = sr.r5_injections(rows, Config(), 20.0, 200, 2400)["by_kind"]
    assert bk["late_jump"]["pass"] == 200 and bk["slow"]["read_slow"] == 200 and bk["slow"]["pass"] == 200


# ---------------------------------------------------------------- Team 3 16.2 N1 (Jan 2)
def _fast_share(rule, ramp, amp, sd, n=300, seed=7):
    import numpy as np
    from dataclasses import replace as _r
    from closed_loop.config import Config as _C
    from closed_loop.shape_rules import FAST, inject_rise as _inj, rise_slope as _rs
    c = _r(_C().shape, t20_rule=rule)
    rng = np.random.default_rng(seed)
    held = 10
    total = int((c.pre_len_s + c.pre_gap_s) / 60) + held + 5
    k = 0
    for _ in range(n):
        rows = _inj(list(70 + rng.normal(0, sd, total)), 0.0, ramp, amp, held)
        t1 = rows[-1].t
        k += _rs(rows, t1 - 60 * held, t1, None, 0.0, c).onset == FAST
    return k / n


def test_noisy_minutes_no_longer_make_a_slow_rise_read_fast():
    """Team 3 16.2 N1: 14 bpm over 40 min with 3 bpm minute-to-minute noise read fast 91% of the time."""
    assert _fast_share("last_below", 40, 14, 3.0) > 0.8           # the PR 9 reading, kept as a setting
    assert _fast_share("median", 40, 14, 3.0) < 0.45               # Team 3 measured 34%
    assert _fast_share("median", 40, 20, 3.0) < 0.2                # Team 3: 9%
    assert _fast_share("median", 40, 14, 1.5) < 0.05               # Team 3: 1%
    for ramp in (5, 8):                                            # fast rises still read fast
        assert _fast_share("median", ramp, 14, 3.0) >= 0.97
