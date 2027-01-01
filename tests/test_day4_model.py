"""Phase B day 4 (Dec 30): Team 3's gate rules, Team 1's labelling and Team 2's breathing cue.

Synthetic only. Every number is a modelled placeholder from the teams; these tests check that
the code does what the teams described, not that the numbers are right.
"""

from dataclasses import replace

import numpy as np
import pytest

from closed_loop.actions import ActionLayer, ramp_schedule
from closed_loop.config import PROVENANCE, ActionConfig, Config, LabelConfig, TwoCheckConfig
from closed_loop.labels import EveningCheck, LabelLog, SurgeTracker, canonical
from closed_loop.messages import LABEL_OPTIONS, MESSAGES
from closed_loop.pipeline import ClosedLoop
from closed_loop.records import Command, Features, MotionClass
from closed_loop.two_checks import TwoCheck

from synthetic import Person, features
from test_two_checks import BASE, NOW, feat, z_of

P = Person()
DAY = 86400.0


# ---------------------------------------------------------------- Team 3: gate rules
def feed_rest(tc, t0, hrs, resting=66.0, motions=None):
    """Feed one window every 10 s with the resting HR; returns how many windows had the gate open."""
    opened = 0
    for i, hr in enumerate(hrs):
        m = motions[i] if motions else MotionClass.STILL
        f = feat(t0 + i * 10.0, hr, motion=m)
        tc.push(f, z_of(hr), resting)
        tc.step(f.t_end, f, BASE)
        opened += int(tc.gate_open)
    return opened


def test_every_new_setting_has_a_source():
    for name in ("two_check.gate_min_rise_bpm", "two_check.gate_window_s", "two_check.gate_no_steps_before_s",
                 "action.vibration_strength", "action.wearer_pacer_button", "action.pacer_floor_bpm",
                 "action.pacer_turn_gap_ms", "action.pause_pulse_scoring_during_cue"):
        assert name in PROVENANCE, name
    for k in LabelConfig.__dataclass_fields__:
        assert f"labels.{k}" in PROVENANCE, k


def test_gate_needs_the_bpm_rise_above_resting():
    hrs = [66.0] * 60 + [82.0] * 60  # 16 bpm above resting: z is high, the rise is not 20
    assert feed_rest(TwoCheck(TwoCheckConfig(gate_min_rise_bpm=20.0)), NOW, hrs) == 0
    assert feed_rest(TwoCheck(TwoCheckConfig(gate_min_rise_bpm=12.0)), NOW, hrs) > 0
    # with a bpm floor but no resting HR yet, the gate stays shut
    tc = TwoCheck(TwoCheckConfig(gate_min_rise_bpm=12.0))
    for i, hr in enumerate(hrs):
        f = feat(NOW + i * 10.0, hr)
        tc.push(f, z_of(hr))
        tc.step(f.t_end, f, BASE)
        assert not tc.gate_open


def test_gate_window_needs_8_of_10_minutes():
    cfg = TwoCheckConfig(gate_window_s=600.0, gate_share=0.8)
    assert TwoCheck(cfg).gate_window_s == 600.0
    assert TwoCheck(TwoCheckConfig()).gate_window_s == TwoCheckConfig().short_window_s  # v0.2 default
    short = [66.0] * 60 + [86.0] * 36  # 6 minutes raised
    assert feed_rest(TwoCheck(cfg), NOW, short) == 0
    long = [66.0] * 60 + [86.0] * 60  # 10 minutes raised
    assert feed_rest(TwoCheck(cfg), NOW, long) > 0


def test_gate_needs_no_steps_before():
    cfg = TwoCheckConfig(gate_no_steps_before_s=600.0)
    hrs = [66.0] * 6 + [86.0] * 90
    walk = [MotionClass.ACTIVE] * 6 + [MotionClass.STILL] * 90
    tc = TwoCheck(cfg)
    first = None
    for i, hr in enumerate(hrs):
        f = feat(NOW + i * 10.0, hr, motion=walk[i])
        tc.push(f, z_of(hr), 66.0)
        tc.step(f.t_end, f, BASE)
        if tc.gate_open and first is None:
            first = i
    # the last step is at window 5; the gate cannot open until 10 min quiet + the 5 min window after it
    assert first is not None and (first - 5) * 10.0 >= 600.0 + tc.gate_window_s


# ---------------------------------------------------------------- Team 3: wearer's start button
def test_wearer_start_is_marked_and_not_an_offer():
    a = ActionLayer(ActionConfig())
    act = a.user_start(100.0, 12.0)
    assert act.command == Command.START_PACER and act.params["started_by"] == "wearer"
    assert a.offers_this_week(200.0) == 0
    with pytest.raises(RuntimeError):
        ActionLayer(ActionConfig(wearer_pacer_button=False)).user_start(100.0)


def test_model_pacer_count_leaves_out_wearer_starts():
    from closed_loop.harness import runner
    r = {"commands": [Command.START_PACER.value, Command.START_PACER.value], "wearer_pacer_starts": 1}
    assert runner._model_pacer(r) == 1


# ---------------------------------------------------------------- Team 1: vibration strength
def test_vibration_strength_is_kept_in_range_and_sent_with_every_cue():
    a = ActionLayer(ActionConfig())
    assert a.strength == pytest.approx(0.6)
    assert a.set_strength(5.0) == 1.0 and a.set_strength(-1.0) == pytest.approx(0.1)
    a.set_strength(0.4)
    assert a.pacer_params(12.0)["strength"] == pytest.approx(0.4)
    taps = [x for x in a.gentle_offer(1000.0) if x.command == Command.HAPTIC_TAP]
    assert taps and all(x.params["strength"] == pytest.approx(0.4) for x in taps)
    loop = ClosedLoop()
    assert loop.set_vibration_strength(0.3) == pytest.approx(0.3)


# ---------------------------------------------------------------- Team 2: breathing cue v0.1
RAMP = ActionConfig(pacer_mode="ramp")


def test_ramp_starts_30_percent_below_the_breathing_rate():
    a = ActionLayer(RAMP)
    p = a.pacer_params(15.0)
    assert p["mode"] == "ramp" and p["start_bpm"] == pytest.approx(10.5)
    assert p["inhale_exhale_ratio"] == 1.0 and p["hold_s"] == 0.0
    assert p["inhale"] == "rise" and p["exhale"] == "fall" and p["turn_gap_ms"] == 300.0
    assert p["lab_only"] is True and "DRV2605L" in p["motor"]
    assert a.pacer_params(None)["start_bpm"] == pytest.approx(10.0)  # no breathing rate: 10/min
    assert a.pacer_params(40.0)["start_bpm"] == pytest.approx(20.0)  # capped
    assert a.pacer_params(6.0)["start_bpm"] == pytest.approx(5.5)  # never below the floor


def test_ramp_schedule_steps_down_one_a_minute_to_six():
    sched = ramp_schedule(ActionLayer(RAMP).pacer_params(15.0))
    assert len(sched) == 5  # 5 minutes
    assert [m["bpm"] for m in sched] == [10.5, 9.5, 8.5, 7.5, 6.5]
    long = ramp_schedule({**ActionLayer(RAMP).pacer_params(10.0), "min_minutes": 8})
    assert [m["bpm"] for m in long][-3:] == [6.0, 6.0, 6.0]
    for m in sched:
        assert m["inhale_s"] == m["exhale_s"] and m["hold_s"] == 0.0
        assert m["inhale_s"] + m["exhale_s"] + 2 * m["gap_s"] == pytest.approx(60.0 / m["bpm"], abs=0.01)
    with pytest.raises(ValueError):
        ramp_schedule(ActionLayer(ActionConfig()).pacer_params(12.0))


def test_pulse_scoring_pauses_while_the_cue_motor_runs():
    cfg = Config()
    cfg = replace(cfg, action=replace(cfg.action, pause_pulse_scoring_during_cue=True))
    loop = ClosedLoop(cfg)
    rng = np.random.default_rng(0)
    loop.process_features(features(0.0, P, rng))
    loop.user_start_breathing(10.0)
    loop.process_features(features(20.0, P, rng))
    f = loop._last_features
    assert not f.hr_ok and not f.hrv_ok and f.hrv_blocked_reason == "cue motor running"
    assert f.safety_hr is not None  # safety rules still see the pulse
    off = ClosedLoop()
    off.process_features(features(0.0, P, rng))
    off.user_start_breathing(10.0)
    off.process_features(features(20.0, P, rng))
    assert off._last_features.hr_ok  # off by default: it would blind the stop-if-arousal-rises check


# ---------------------------------------------------------------- Team 1: one label format
def test_five_choices_and_old_keys_map_to_them():
    # Team 1 day 5 (Dec 31): five choices, fixed order, "Panic or sudden fear" first
    assert [k for k, _ in LABEL_OPTIONS] == ["sudden_fear", "stress", "body", "nothing", "dont_remember"]
    assert LABEL_OPTIONS[0][1] == "Panic or sudden fear"
    assert canonical("dizzy_or_short_of_air") == "sudden_fear" and canonical("exercise") == "body"
    assert canonical("stressed") == "stress" and canonical("fine") == "nothing"
    assert canonical("not_sure") == "dont_remember" and canonical("something_else") == "dont_remember"
    with pytest.raises(ValueError):
        canonical("happy")


def test_label_log_records_time_source_and_symptoms_after_fear_only():
    log = LabelLog(LabelConfig())
    fear = log.add(100.0, 160.0, "sudden_fear", "after_episode")
    stress = log.add(200.0, 260.0, "stress", "evening_check")
    assert fear.as_dict()["episode_t"] == 100.0 and fear.answered_t == 160.0 and fear.source == "after_episode"
    qs = log.symptom_questions(fear)
    assert [q.params["key"] for q in qs] == ["built_fast", "symptoms", "strength"]
    assert all(q.command == Command.PHONE_SYMPTOM_QUESTION and q.params["optional"] for q in qs)
    assert all(q.params["message_id"] in MESSAGES for q in qs)
    assert log.symptom_questions(stress) == []
    log.add_symptoms(fear.id, {"built_fast": True, "symptoms": ["heart", "breath"], "strength": None})
    got = log.get(fear.id)
    assert got.built_fast is True and got.symptom_count == 2 and got.strength is None
    with pytest.raises(ValueError):
        log.add_symptoms(stress.id, {"built_fast": True})
    with pytest.raises(ValueError):
        log.add_symptoms(fear.id, {"strength": 11})
    with pytest.raises(ValueError):
        log.add_symptoms(fear.id, {"symptoms": ["purple"]})
    with pytest.raises(ValueError):
        log.add(0.0, 0.0, "sleep", "after_episode")  # sleep is set automatically only
    with pytest.raises(ValueError):
        log.add(0.0, 0.0, "stress", "a_page")


def test_auto_labels_do_not_count_toward_the_ten_by_default():
    log = LabelLog(LabelConfig())
    for i in range(10):
        log.add(i, i, "body", "auto_motion")
    assert log.progress(10)["count"] == 0
    for i in range(9):
        log.add(i, i, "stress", "after_episode")
    log.add(0, 0, "dont_remember", "after_episode")  # don't remember does not train
    p = log.progress(10)
    assert p["count"] == 9 and not p["done"] and p["message_id"] == "label_progress"
    log.add(0, 0, "sudden_fear", "evening_check")
    assert log.progress(10)["done"] and log.progress(10)["message_id"] == "label_progress_done"
    assert LabelLog(LabelConfig(auto_labels_train=True)).cfg.auto_labels_train


def test_pipeline_label_returns_symptom_questions_and_logs_the_source():
    loop = ClosedLoop()
    rng = np.random.default_rng(2)
    loop.process_features(features(0.0, P, rng))
    acts = loop.label("sudden_fear", 50.0)
    # Team 1 day 5: a panic tap offers the pacer at once; its symptoms wait for the evening
    assert [a.params["message_id"] for a in acts] == ["live_tap_logged", "offer_breathing_tap"]
    assert loop.label_log.labels[-1].source == "after_episode" and loop.symptoms_for_evening
    now_cfg = replace(Config(), labels=replace(Config().labels, symptoms_in_evening=False))
    assert len(ClosedLoop(now_cfg).label("sudden_fear", 50.0)) == 3
    assert loop.label("exercise", 60.0) == [] and loop.label_log.labels[-1].choice == "body"
    assert loop.label_log.labels[-1].raw == "exercise"
    with pytest.raises(ValueError):
        loop.label("sleep", 70.0)
    assert loop.label_progress()["count"] == 2


# ---------------------------------------------------------------- Team 1: automatic labels
def run_surge(tr, t0, n, z=3.0, motion=MotionClass.STILL, asleep=False, moved_before=False):
    if moved_before:
        tr.push(t0 - 100.0, 0.0, MotionClass.ACTIVE, False)
    out = None
    for i in range(n):
        tr.push(t0 + i * 10.0, z, motion, asleep)
    out = tr.push(t0 + n * 10.0, 0.0, MotionClass.STILL, asleep)
    return out


def test_surges_after_movement_are_body_and_in_sleep_are_sleep():
    c = LabelConfig()
    assert run_surge(SurgeTracker(c), 1000.0, 10, moved_before=True).explained_by == "body"
    assert run_surge(SurgeTracker(c), 1000.0, 10, motion=MotionClass.LIGHT).explained_by == "body"
    assert run_surge(SurgeTracker(c), 1000.0, 10, asleep=True).explained_by == "sleep"
    s = run_surge(SurgeTracker(c), 1000.0, 10)
    assert s.explained_by is None and s.peak_z == 3.0
    assert run_surge(SurgeTracker(c), 1000.0, 3) is None  # under a minute: not a surge


# ---------------------------------------------------------------- Team 1: evening check
def tracker_with(peaks, t0=0.0):
    tr = SurgeTracker(LabelConfig())
    for i, z in enumerate(peaks):
        run_surge(tr, t0 + i * 3600.0, 10, z=z)
    return tr


def test_evening_check_asks_once_a_day_for_the_top_three_without_vibrating():
    ev = EveningCheck(LabelConfig())
    tr = tracker_with([2.5, 4.0, 3.0, 2.2, 3.5])
    now = 20.5 * 3600.0
    assert not ev.due(19.0 * 3600.0, 19.0, True)  # before the evening hour
    assert not ev.due(now, 20.5, False)  # asleep
    assert ev.due(now, 20.5, True)
    act = ev.build(now, 20.5, tr)
    assert act.command == Command.PHONE_EVENING_CHECK and act.params["vibrate"] is False
    assert sorted(tr.get(s["surge_id"]).peak_z for s in act.params["surges"]) == [3.0, 3.5, 4.0]
    assert act.params["options"] == ["sudden_fear", "stress", "body", "nothing", "dont_remember"]
    # Team 1 day 5: only a time and a length reach the phone
    for m in act.params["surges"]:
        assert set(m) == {"surge_id", "t0", "t1", "minutes", "message_id"}
    assert not ev.due(now + 600.0, 20.5 + 600.0 / 3600.0, True)  # once a day
    assert ev.build(now + DAY, 20.5, SurgeTracker(LabelConfig())) is None  # nothing to ask: no prompt


def test_evening_check_moves_to_every_other_day_after_a_drop():
    ev = EveningCheck(LabelConfig())
    t0 = 20.5 * 3600.0
    for d in range(14):
        tr = tracker_with([3.0], t0=t0 + d * DAY - 2 * 3600.0)
        act = ev.build(t0 + d * DAY, 20.5, tr)
        if d < 7 or d % 2 == 0:  # week 1 all answered, week 2 about half
            ev.answered(act.params["surges"][0]["surge_id"])
    assert ev.weekly_rates()[0] == 1.0 and ev.weekly_rates()[1] < 0.9
    assert ev.review(t0 + 14 * DAY)
    day = ev._local_day(t0 + 14 * DAY, 20.5)
    ev._last_prompt_day = day
    assert not ev.due(t0 + 15 * DAY, 20.5, True) and ev.due(t0 + 16 * DAY, 20.5, True)


def test_evening_check_is_not_an_offer_and_its_answer_becomes_a_label():
    loop = ClosedLoop()
    tr = loop.surges
    run_surge(tr, 1000.0, 10, z=3.0)
    act = loop.evening.build(20.5 * 3600.0, 20.5, tr)
    sid = act.params["surges"][0]["surge_id"]
    qs = loop.evening_answer(sid, "sudden_fear", 20.6 * 3600.0)
    assert len(qs) == 3 and loop.label_log.labels[-1].source == "evening_check"
    assert loop.actions.offers_this_week(21 * 3600.0) == 0
    assert loop.evening.prompts[-1]["answered"]


# ---------------------------------------------------------------- Team 2: datasets
def test_big_ideas_version_and_nurse_licence():
    from closed_loop.harness import datasets
    assert datasets.BIG_IDEAS_VERSION == "1.1.3"
    src = open(datasets.__file__).read()
    assert "CC0" in src
