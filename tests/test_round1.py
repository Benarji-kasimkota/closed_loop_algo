"""Test round 1 machinery (Team 3 15.6 and 15.7, Jan 1), on synthetic data only."""

import json
import pickle

import numpy as np
import pytest

from closed_loop.config import Config
from closed_loop.harness import loaders, round1
from closed_loop.harness.loaders import Recording
from test_harness import make_session

LIM = round1.ROUND1_LIMITS


def rec(ds, s, segments=(), hr_ref=None, dur=600.0):
    n = int(dur * 64)
    return Recording(ds, s, np.zeros(n), 64.0, np.tile([0, 0, 1.0], (int(dur * 32), 1)), 32.0,
                     segments=list(segments), hr_ref=hr_ref)


def row(t, **kw):
    base = {"t": t, "two_check": False, "condition": None, "motion": "still", "asleep": False, "shape": None,
            "flags": [], "commands": [], "grade": "good", "hr": 70.0, "minute_agrees": True}
    base.update(kw)
    return base


def test_split_is_fixed_and_eight_tune_seven_test():
    recs = [rec("WESAD", f"S{i}") for i in range(2, 17)] + [rec("PPG-DaLiA", f"S{i}") for i in range(1, 16)]
    a, b = round1.split_people(recs), round1.split_people(list(reversed(recs)))
    assert a == b
    for ds in ("WESAD", "PPG-DaLiA"):
        assert len(a[ds]["tune"]) == 8 and len(a[ds]["test"]) == 7
        assert not set(a[ds]["tune"]) & set(a[ds]["test"])
    # a set that isn't split is all test
    assert round1.split_people([rec("Stress-Predict", "S01")])["Stress-Predict"] == {"tune": [], "test": ["S01"]}


def test_label_groups_follow_team_3():
    g = round1.DEFAULT_LABEL_GROUPS
    assert round1.group_of("WESAD", "meditation", g) == "calm_rest"
    assert round1.group_of("WESAD", "amusement", g) == "known_arousal"
    assert round1.group_of("PPG-DaLiA", "lunch", g) == "known_arousal"
    assert round1.group_of("PPG-DaLiA", "driving", g) == "unknown"
    assert round1.group_of("PPG-DaLiA", "stairs", g) == "exercise"
    assert round1.group_of("Stress-Predict", "stress_task", g) == "lab_stress"
    assert round1.group_of("WESAD", None, g) == "unknown"


def test_groups_can_come_from_a_json_file(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps({"_note": "x", "WESAD": {"amusement": "unknown"}}))
    assert round1.group_of("WESAD", "amusement", round1.load_groups(p)) == "unknown"


def test_openings_less_than_30_min_apart_count_once():
    rows = [row(0, two_check=True), row(600, two_check=True), row(1700, two_check=True), row(4000, two_check=True)]
    # 600 and 1700 each follow the last opening by under 30 min, so they merge into the first
    assert [r["t"] for r in round1.openings(rows, 1800.0)] == [0, 4000]


def test_wilson_interval():
    assert round1.wilson(0, 0) is None
    lo, hi = round1.wilson(8, 10)
    assert 0.44 < lo < 0.5 and 0.94 < hi < 0.98


def test_choice_rule_needs_r3_and_r6_then_most_removed_then_fewer_held():
    def c(ov, r3, r6, removed, held):
        return {"overrides": ov, "judge": {"R3": {"pass": r3}, "R6": {"pass": r6}, "R4": {"removed": removed},
                                           "held_back": held}}
    cands = [c("a", True, True, 0.5, 9), c("b", True, True, 0.5, 3), c("c", False, True, 0.9, 0),
             c("d", True, False, 0.9, 0), c("e", None, True, 0.9, 0)]
    assert round1.choose(cands)["overrides"] == "b"
    assert round1.choose([c("x", None, True, 1.0, 0)]) is None


def test_r3_too_few_to_judge_and_limits():
    r = {"dataset": "WESAD", "subject": "S2", "open_off": {g: 0 for g in round1.GROUPS},
         "open_on": {g: 0 for g in round1.GROUPS}, "lunch_off": {}, "lunch_on": {}, "waking_open_on": 0,
         "held_on": 0, "r3_judged": {"tasks": 5, "caught_off": 5, "caught_on": 4},
         "r3_all": {"tasks": 5, "caught_off": 5, "caught_on": 4}, "safety_identical": True,
         "countdown": {"moved_without_cancel": 0}, "r7": {"trusted_minutes": 0, "off_minutes": 0}}
    j = round1.judge([r], LIM, veto=False)
    assert j["R3"]["too_few_to_judge"] and j["R3"]["pass"] is None
    r2 = json.loads(json.dumps(r))
    r2["r3_judged"] = {"tasks": 20, "caught_off": 20, "caught_on": 15}
    assert round1.judge([r2], LIM, veto=False)["R3"]["pass"] is False      # 75% < 80%
    assert round1.judge([r2], LIM, veto=True)["R3"]["pass"] is True        # 75% >= 70% with the veto


def test_one_person_with_most_openings_is_reported_without_them():
    def p(s, n):
        o = {g: 0 for g in round1.GROUPS}
        o["calm_rest"] = n
        return {"dataset": "WESAD", "subject": s, "open_off": dict(o), "open_on": o, "lunch_off": {}, "lunch_on": {},
                "waking_open_on": n, "held_on": 0, "r3_judged": {"tasks": 0, "caught_off": 0, "caught_on": 0},
                "r3_all": {"tasks": 0, "caught_off": 0, "caught_on": 0}, "safety_identical": True,
                "countdown": {"moved_without_cancel": 0}, "r7": {"trusted_minutes": 0, "off_minutes": 0}}
    j = round1.judge([p("S2", 9), p("S3", 1), p("S4", 1)], LIM, veto=False)
    assert j["one_person"]["subject"] == "S2" and j["one_person"]["without_them"]["offer_budget"]["counted"] == 2


def test_test_more_than_15_points_below_tuning_fails():
    v = round1.test_vs_tuning({"R3": {"kept_share": 0.7}, "R4": {"removed": 0.5}},
                              {"R3": {"kept_share": 0.9}, "R4": {"removed": 0.55}}, LIM)
    assert v["R3"]["pass"] is False and v["R4"]["pass"] is True


def test_r7_counts_trusted_minutes_off_the_ecg():
    ref_t = np.arange(0, 600, 1.0)
    ref_hr = np.full_like(ref_t, 70.0)
    r = rec("PPG-DaLiA", "S1", hr_ref=(ref_t, ref_hr))
    rows = [row(t, hr=70.0) for t in range(0, 300, 10)] + [row(t, hr=95.0) for t in range(300, 360, 10)]
    rows += [row(t, hr=95.0, minute_agrees=False) for t in range(360, 600, 10)]   # not trusted: not counted
    out = round1.r7_minutes(r, rows, 10.0)
    assert out["trusted_minutes"] == 6 and out["off_minutes"] == 1


def test_countdown_check_follows_the_day_7_response_rule():
    # Team 1 and Team 2 (Jan 2): a twist or steady walking cancels; other movement never does
    start = lambda: row(0, commands=["start_countdown"])
    twist_ok = [start(), row(5, motion="light", twist=True, commands=["stop_countdown"])]
    walk_ok = [start(), row(5, motion="walking", walking=True, commands=["stop_countdown"])]
    moved_only = [start(), row(5, motion="light"), row(10, motion="light")]
    assert round1.countdown_respects_movement(twist_ok)["pass"]
    assert round1.countdown_respects_movement(walk_ok)["pass"]
    m = round1.countdown_respects_movement(moved_only)
    assert m["pass"] and m["moved_not_a_response"] == 2
    missed = [start(), row(5, motion="light", twist=True)]
    assert round1.countdown_respects_movement(missed)["response_without_cancel"] == 1
    wrongly = [start(), row(5, motion="light", commands=["stop_countdown"])]
    c = round1.countdown_respects_movement(wrongly)
    assert not c["pass"] and c["cancel_without_response"] == 1
    # walking during a hard sign is not a response (replay rows carry the safety flags)
    hard = [start(), row(5, motion="walking", walking=True, flags=["sustained_hr"])]
    assert round1.countdown_respects_movement(hard)["pass"]


def test_freeze_then_test_once(tmp_path):
    p = tmp_path / "frozen.json"
    with pytest.raises(round1.NotFrozen):
        round1.load_frozen(p)
    ov = {"shape.fast_rise_s": 300.0, "shape.eda_mode": "veto"}
    round1.freeze(p, Config(), ov, {"WESAD": {"tune": ["S2"], "test": ["S3"]}}, LIM, round1.DEFAULT_LABEL_GROUPS)
    fz, cfg = round1.load_frozen(p, Config())
    assert cfg.shape.fast_rise_s == 300.0 and cfg.shape.eda_mode == "veto"
    round1.mark_tested(p)
    with pytest.raises(round1.NotFrozen):
        round1.load_frozen(p, Config())
    fz, _ = round1.load_frozen(p, Config(), retest=True)
    assert fz["tested_at"]
    # a changed model default means the frozen hash no longer matches
    changed = Config().__class__()
    changed = round1.with_overrides(changed, {"shape.slow_extra_bpm": 11.0})
    with pytest.raises(round1.NotFrozen):
        round1.load_frozen(p, changed, retest=True)


def test_grid_has_every_combination():
    assert len(round1.grid()) == 3 * 2 * 3 * 3


def test_wesad_stai_reverses_the_calm_items(tmp_path):
    q = tmp_path / "S2_quest.csv"
    q.write_text("# Subj;S2;;;;;\n# ORDER;Base;TSST;Medi 1;Fun;Medi 2;sRead\n"
                 "# STAI;4;1;1;4;1;1\n# STAI;1;4;4;1;4;4\n# STAI;4;1;1;4;1;1\n# STAI;3;2;2;3;2;2\n# STAI;4;1;1;4;1;1\n")
    s = round1.wesad_stai(q)
    # the calm items (1, 4, 6) are reversed, so the TSST row scores more anxious than the baseline row
    assert s["tsst"] > s["baseline"] and s["rose"]
    assert round1.wesad_anxiety(tmp_path, ["S2", "S9"])["S9"] is None


def test_stress_predict_loader_reads_tasks_and_fills_a_still_wrist(tmp_path):
    person = tmp_path / "Stress-Predict" / "S01"
    person.mkdir(parents=True)
    t0 = 1_600_000_000.0
    bvp = np.sin(np.arange(64 * 900) / 64 * 2 * np.pi * 1.2)
    (person / "BVP.csv").write_text(f"{t0}\n64.0\n" + "\n".join(f"{v:.4f}" for v in bvp))
    (person / "tags_S01.csv").write_text("\n".join(str(t0 + x) for x in (100, 250, 300, 480, 600, 700)) + "\n")
    from closed_loop.harness import datasets  # noqa: F401  (registers the loader)
    recs = loaders.LOADERS["stress_predict"](tmp_path)
    assert len(recs) == 1
    r = recs[0]
    assert r.dataset == "Stress-Predict" and r.subject == "S01"
    # Team 2 17.3: six presses, three named tasks; hyperventilation gets its own group
    tasks = [(a, b, c) for a, b, c in r.segments if c != "rest"]
    assert tasks == [(100.0, 250.0, "stroop"), (300.0, 480.0, "interview"), (600.0, 700.0, "hyperventilation")]
    assert any("still wrist" in n for n in r.notes)
    assert r.condition_at(50.0) == "rest" and r.condition_at(280.0) == "rest"
    g = round1.DEFAULT_LABEL_GROUPS
    assert [round1.group_of("Stress-Predict", c, g) for _, _, c in tasks] == ["lab_stress", "lab_stress", "hyperventilation"]
    assert [(a, b) for a, b in round1.tasks(r, g)] == [(100.0, 250.0), (300.0, 480.0)]


def test_stress_predict_without_six_presses_pairs_nothing(tmp_path):
    # a missed press would shift every task after it, so no task is labelled (Team 2 17.3)
    person = tmp_path / "Stress-Predict" / "S02"
    person.mkdir(parents=True)
    t0 = 1_600_000_000.0
    bvp = np.sin(np.arange(64 * 900) / 64 * 2 * np.pi * 1.2)
    (person / "BVP.csv").write_text(f"{t0}\n64.0\n" + "\n".join(f"{v:.4f}" for v in bvp))
    (person / "tags_S02.csv").write_text("\n".join(str(t0 + x) for x in (100, 250, 300, 480, 600)) + "\n")
    from closed_loop.harness import datasets  # noqa: F401
    r = loaders.LOADERS["stress_predict"](tmp_path)[0]
    assert r.segments == [] and any("found 5" in n for n in r.notes)


def test_round1_tune_runs_end_to_end_on_a_small_grid(tmp_path):
    rng = np.random.default_rng(3)
    recs = []
    for i in range(2):
        beats, ppg, acc, labels, ecg = make_session(rng, [(600, 66, 1, "still"), (300, 105, 2, "still")])
        n4 = int(len(ppg) / 64 * 4)
        d = {"subject": f"S{i + 2}", "signal": {"wrist": {"BVP": ppg[:, None], "ACC": np.round(acc * 64).astype(np.int8),
                                                          "EDA": np.full((n4, 1), 2.0), "TEMP": np.full((n4, 1), 33.0)},
                                                "chest": {"ECG": ecg[:, None]}}, "label": labels.astype(np.int64)}
        p = tmp_path / f"S{i + 2}.pkl"
        with open(p, "wb") as fh:
            pickle.dump(d, fh, protocol=2)
        recs.append(loaders.load_wesad(p))
    small = {k: v[:1] for k, v in round1.TUNING_GRID.items()}
    res = round1.tune(recs, Config(), round1.DEFAULT_LABEL_GROUPS, LIM, {}, small)
    assert len(res["candidates"]) == 1
    rowp = res["candidates"][0]["people"][0]
    assert rowp["safety_identical"] is True and rowp["r7"]["reference"] == "chest ECG R-peaks"
    # with no anxiety scores nobody is judged, so nothing can pass R3 and nothing is frozen
    assert res["choice"] is None


def quiet_rows(minutes, hr=65.0, t0=0.0):
    """Replay-like rows: one row every 10 s, still and awake, a steady heart rate."""
    return [row(t0 + 10.0 * i + 10.0, hr=hr) for i in range(int(minutes * 6))]


def test_rise_grid_keeps_fast_rises_at_the_spec_limit_and_not_at_five_minutes():
    from closed_loop.harness.shape_round import R5_GRID, r5_grid
    people = {f"P{i}": quiet_rows(80) for i in range(10)}
    g = dict(R5_GRID, per_cell=2, min_per_cell=20)
    cfg = Config()
    res = r5_grid(people, cfg, 12.0, g)   # the daily preset's 12 bpm gate floor
    assert res["judged"] and res["pass"] is True and res["fast_kept"] >= 0.9
    cell = next(c for c in res["cells"] if c["reach70_min"] == 40 and c["gap_s"] == 2400.0)
    assert cell["read_slow_share"] == 1.0                # a 40-min climb is read as slow
    # Team 3 15.9: the ramp is never cut; it is longer than the rule's window and reported on its own line
    assert cell["ramp_min"] == 58 and cell["longer_than_window"] is True
    assert [c["reach70_min"] for c in res["cells"] if c["gap_s"] == 2400.0 and c["longer_than_window"]
            and c["amp_bpm"] == 20.0 and c["held_min"] == 5] == [40]
    line = res["slow_rises"]["longer_than_the_rules_window"]
    assert line["n"] > 0 and line["slow_mark_share"] is not None
    # a 70-min stretch is too short for the whole 58-min ramp, so those cells are left out rather than cut
    short = r5_grid({f"P{i}": quiet_rows(70) for i in range(10)}, cfg, 12.0, g)
    assert not [c for c in short["cells"] if c["reach70_min"] == 40]
    five = round1.with_overrides(cfg, {"shape.fast_rise_s": 300.0})
    # a 5-min limit reads the 10-min climbs as slow, and a +12 bpm slow rise misses the extra margin
    assert r5_grid(people, five, 12.0, g)["pass"] is False
    # too few people: not judged
    assert r5_grid({"P0": quiet_rows(80)}, cfg, 12.0, g)["pass"] is None


def test_step_check_sends_an_earlier_step_to_the_evening_list():
    from closed_loop.harness.shape_round import R5B, r5b_step
    cfg = Config()
    res = r5b_step({f"P{i}": quiet_rows(200) for i in range(3)}, cfg, float(cfg.two_check.gate_min_rise_bpm),
                   dict(R5B, per_person=5))
    assert res["n"] == 15 and res["live"] == 0 and res["thin_guard_blocked"] == 0 and res["pass"] is True
    assert r5b_step({"P0": quiet_rows(60)}, cfg, 12.0)["pass"] is None   # no 3 h of quiet minutes


def test_choice_rule_never_takes_an_unjudged_r3():
    def c(ov, r3):
        return {"overrides": ov, "judge": {"R3": {"pass": r3}, "R6": {"pass": True}, "R4": {"removed": 0.5},
                                           "held_back": 0}}
    assert round1.choose([c("a", None)]) is None
    assert round1.choose([c("b", False)]) is None


def test_r3_is_reported_not_judged_with_the_flag():
    r = {"dataset": "WESAD", "subject": "S2", "open_off": {g: 0 for g in round1.GROUPS},
         "open_on": {g: 0 for g in round1.GROUPS}, "lunch_off": {}, "lunch_on": {}, "waking_open_on": 0,
         "held_on": 0, "r3_judged": {"tasks": 20, "caught_off": 20, "caught_on": 20},
         "r3_all": {"tasks": 20, "caught_off": 20, "caught_on": 20}, "safety_identical": True,
         "countdown": {"moved_without_cancel": 0}, "r7": {"trusted_minutes": 0, "off_minutes": 0}}
    j = round1.judge([r], LIM, veto=False, r3_not_judged=True)
    assert j["R3"]["pass"] is None and "not judged" in j["R3"]["status"]


def test_unjudged_fallback_keeps_spec_defaults_when_nothing_can_be_judged(tmp_path):
    rng = np.random.default_rng(5)
    recs = []
    for i in range(2):
        beats, ppg, acc, labels, ecg = make_session(rng, [(600, 66, 1, "still"), (300, 105, 2, "still")])
        n4 = int(len(ppg) / 64 * 4)
        d = {"subject": f"S{i + 2}", "signal": {"wrist": {"BVP": ppg[:, None], "ACC": np.round(acc * 64).astype(np.int8),
                                                          "EDA": np.full((n4, 1), 2.0), "TEMP": np.full((n4, 1), 33.0)},
                                                "chest": {"ECG": ecg[:, None]}}, "label": labels.astype(np.int64)}
        p = tmp_path / f"S{i + 2}.pkl"
        with open(p, "wb") as fh:
            pickle.dump(d, fh, protocol=2)
        recs.append(loaders.load_wesad(p))
    small = {"shape.fast_rise_s": [300.0, 600.0], "pulse_quality.minute_min_pass": [5], "shape.eda_mode": ["off"],
             "shape.slow_extra_bpm": [5.0]}
    res = round1.tune(recs, Config(), round1.DEFAULT_LABEL_GROUPS, LIM, {}, small, allow_unjudged_r3=True)
    assert res["r3_unjudged_choice"] is True
    # nobody's anxiety score is known and the recordings have no long quiet stretch, so both groups
    # keep the spec defaults, never the setting that removes the most openings
    assert res["choice"] == {"pulse_quality.minute_min_pass": 5, "shape.eda_mode": "off",
                             "shape.fast_rise_s": 600.0, "shape.slow_extra_bpm": 5.0}
    assert "spec defaults" in res["fallback"]["group_a"]["why"] and "spec defaults" in res["fallback"]["group_b"]["why"]


def test_both_presets_run_as_two_separate_runs_side_by_side(tmp_path):
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import run_round1 as rr
    assert rr._replace_opt(["plan", "--out", "x", "--stage", "tune"], "--out", "x/one_a_day") == \
        ["plan", "--stage", "tune", "--out", "x/one_a_day"]
    for name, mark in rr.PRESET_RUNS.items():
        d = tmp_path / name
        d.mkdir()
        (d / "frozen.json").write_text(json.dumps({"config_hash": name[:6]}))
    md = rr.side_by_side(tmp_path)
    assert "R1 (daily run only)" in md and "judged on the daily run" in md and "judged on the weekly run" in md
    assert "no recommendation" in md and md.count("not run") >= 2
    assert rr.PRESET_RUNS == {"one_a_day": "R1", "one_a_week": "R2"}


# ---------------------------------------------------------------- day 7: Team 3 section 16 (N2 to N7) and 16.4
def _judge_row(ds, subj, counted=0, hv=(0, 0), hours=1.0, coverage=None):
    o = {g: 0 for g in round1.GROUPS}
    o_on = dict(o, calm_rest=counted, hyperventilation=hv[1])
    return {"dataset": ds, "subject": subj, "open_off": dict(o, calm_rest=counted, hyperventilation=hv[0]), "open_on": o_on,
            "lunch_off": {}, "lunch_on": {}, "waking_open_on": counted, "held_on": 0, "hours": hours,
            "counted_on": counted, "r3_judged": {"tasks": 0, "caught_off": 0, "caught_on": 0},
            "r3_all": {"tasks": 0, "caught_off": 0, "caught_on": 0}, "safety_identical": True,
            "countdown": {"moved_without_cancel": 0}, "r7": {"trusted_minutes": 100, "off_minutes": 1},
            "coverage": coverage or {}}


def test_r1_is_judged_on_the_lab_people_and_any_counted_opening_fails():
    ok = round1.judge([_judge_row("WESAD", "S2"), _judge_row("PPG-DaLiA", "S3"),
                       _judge_row("BIG-IDEAS", "001", counted=4)], LIM, veto=False)
    # the long-wear person is left out of the lab R1 (it has its own rate per 16 waking hours)
    assert ok["R1_lab"]["people"] == 2 and ok["R1_lab"]["pass"] is True
    bad = round1.judge([_judge_row("WESAD", "S2"), _judge_row("PPG-DaLiA", "S3", counted=1)], LIM, veto=False)
    assert bad["R1_lab"]["pass"] is False and bad["R1_lab"]["people_with_any"] == 1
    assert bad["R1_lab"]["per_person"]["PPG-DaLiA/S3"] == 1


def test_poisson_interval_per_16_waking_hours():
    lo, hi = round1.poisson_interval(0, 16.0, 16.0)
    assert lo == 0.0 and 3.6 < hi < 3.7            # zero in 16 h: the upper bound is about 3.7 per 16 h
    lo, hi = round1.poisson_interval(10, 160.0, 16.0)
    assert lo < 1.0 < hi


def test_long_wear_r1_fails_only_above_one_per_16_waking_hours():
    from closed_loop.harness.shape_round import ShapeRun
    run = ShapeRun(Config(), {"one_a_day": {}}, None)
    a = run.acc["one_a_day"]
    a["waking_hours"] = 160.0
    a["open"]["on"]["outside"] = 10            # exactly 1 per 16 h: passes
    r1 = run.results()[0]["R1"]
    assert r1["per_16_waking_hours"] == 1.0 and r1["pass"] is True and r1["interval_95"][0] < 1.0
    a["open"]["on"]["outside"] = 12
    assert run.results()[0]["R1"]["pass"] is False


def test_fallback_group_a_uses_the_usual_rule_not_the_most_kept():
    # Team 3 16.2 N3: the old rule picked the setting that kept most stress openings, so always the loosest
    def c(ov, kept, removed, held):
        return {"overrides": ov, "judge": {"R3": {"pass": True, "kept_share": kept}, "R6": {"pass": True},
                                           "R4": {"removed": removed}, "held_back": held}}
    loose, tight, tight2 = c({"x": "loose"}, 1.0, 0.1, 0), c({"x": "tight"}, 0.85, 0.5, 9), c({"x": "tight2"}, 0.82, 0.5, 3)
    assert round1.choose([loose, tight, tight2])["overrides"] == {"x": "tight2"}


def test_fallback_slope_settings_keep_the_defaults_unless_they_fail():
    d = {"shape.fast_rise_s": 600.0, "shape.slow_extra_bpm": 5.0}

    def c(fast, fp, judged=True):
        return {"overrides": dict(d, **{"shape.fast_rise_s": fast}), "rise_grid": {"judged": judged, "fast_pass": fp}}
    assert round1.slope_choice(d, [c(600.0, True), c(900.0, True)])[0] == d
    # defaults fail: widen to the smallest value that passes
    ch, why = round1.slope_choice(d, [c(600.0, False), c(900.0, True), c(1200.0, True)])
    assert ch["shape.fast_rise_s"] == 900.0 and "widened" in why
    # a tighter value is never taken, even if it passes
    ch, _ = round1.slope_choice(d, [c(600.0, False), c(300.0, True)])
    assert ch == d
    assert round1.slope_choice(d, [c(600.0, None, judged=False)])[0] == d


def test_long_wear_people_are_split_with_the_same_seed():
    recs = [rec("BIG-IDEAS", f"{i:03d}") for i in range(1, 17)] + [rec("ADARP", f"P{i}") for i in range(1, 12)]
    sp = round1.split_people(recs)
    assert len(sp["BIG-IDEAS"]["tune"]) == 8 and len(sp["BIG-IDEAS"]["test"]) == 8
    assert len(sp["ADARP"]["tune"]) == 6 and len(sp["ADARP"]["test"]) == 5
    assert round1.split_people(recs) == sp
    assert not set(sp["ADARP"]["tune"]) & set(sp["ADARP"]["test"])


def test_rise_grid_amps_follow_the_floor_and_a_weak_slow_mark_fails():
    from closed_loop.harness.shape_round import R5_GRID, r5_grid
    people = {f"P{i}": quiet_rows(80) for i in range(10)}
    g = dict(R5_GRID, per_cell=2, min_per_cell=20)
    for floor in (12.0, 20.0):
        res = r5_grid(people, Config(), floor, g)
        assert res["amps_bpm"] == [floor + 2, floor + 8, floor + 18]
    # a ramp counts as longer than the rule's window only when it is longer than the gap (N5)
    res = r5_grid(people, Config(), 12.0, g)
    assert all(c["longer_than_window"] == (c["ramp_min"] > c["gap_s"] / 60.0) for c in res["cells"])
    assert res["slow_pass"] is True and res["pass"] is True
    strict = r5_grid(people, Config(), 12.0, dict(g, slow_mark_min=1.01))   # nothing can reach 101%
    assert strict["fast_pass"] is True and strict["slow_pass"] is False and strict["pass"] is False


def test_step_check_needs_quiet_minutes_only_near_the_held_window():
    from closed_loop.harness.shape_round import R5B, r5b_step
    cfg = Config()
    # 130 awake minutes of ordinary movement, then about an hour of quiet minutes: PR 9 needed 3 h of quiet
    def person():
        moving = [row(10.0 * i + 10.0, hr=72.0, motion="light") for i in range(130 * 6)]
        return moving + quiet_rows(64, t0=130 * 60.0)
    res = r5b_step({f"P{i}": person() for i in range(3)}, cfg, float(cfg.two_check.gate_min_rise_bpm),
                   dict(R5B, per_person=5))
    assert res["people"] == 3 and res["n"] == 15 and res["live"] == 0 and res["pass"] is True
    assert res["needs_minutes"]["quiet"] == 60
    # asleep minutes break the stretch
    sleepy = [row(10.0 * i + 10.0, hr=60.0, asleep=True) for i in range(130 * 6)] + quiet_rows(64, t0=130 * 60.0)
    assert r5b_step({"P0": sleepy}, cfg, 12.0)["pass"] is None


def test_recovery_minutes_after_stress_and_exercise_are_not_calm():
    g = round1.DEFAULT_LABEL_GROUPS
    r = rec("WESAD", "S2", segments=[(0.0, 300.0, "stress"), (300.0, 900.0, "meditation")], dur=900.0)
    spans = round1.recovery_spans(r, g, 300.0)
    assert spans == [(300.0, 600.0)]
    assert round1.group_at(r, 450.0, "meditation", g, spans) == "unknown_recovery"   # start of meditation
    assert round1.group_at(r, 700.0, "meditation", g, spans) == "calm_rest"
    assert round1.group_at(r, 100.0, "stress", g, spans) == "lab_stress"
    # an exercise segment straight after another keeps its own group
    d = rec("PPG-DaLiA", "S1", segments=[(0.0, 300.0, "walking"), (300.0, 600.0, "stairs")])
    assert round1.group_at(d, 350.0, "stairs", g, round1.recovery_spans(d, g, 300.0)) == "exercise"


def test_an_opening_in_recovery_is_listed_not_counted():
    g = round1.DEFAULT_LABEL_GROUPS
    r = rec("WESAD", "S2", segments=[(0.0, 300.0, "stress"), (300.0, 900.0, "meditation")], dur=900.0)
    rows = [row(t, condition="stress" if t < 300 else "meditation") for t in range(0, 900, 10)]
    for x in rows:
        x["two_check"] = x["t"] in (400, 800)
    lim = dict(LIM, merge_openings_s=60.0)          # two separate openings, not merged into one
    s = round1.score(r, rows, rows, g, lim, judged=False)
    assert s["open_on"]["unknown_recovery"] == 1 and s["open_on"]["calm_rest"] == 1 and s["counted_on"] == 1
    j = round1.judge([s], lim, veto=False)
    assert j["offer_budget"]["listed_not_counted"]["unknown_recovery"] == 1


def test_r7_shows_coverage_and_marks_a_low_exercise_coverage_pass():
    cov = {"exercise": {"minutes": 100, "trusted": 30}, "calm_rest": {"minutes": 50, "trusted": 50}}
    j = round1.judge([_judge_row("PPG-DaLiA", "S1", coverage=cov)], LIM, veto=False)
    assert j["R7"]["pass"] is True and j["R7"]["status"] == "pass, low coverage"
    assert j["R7"]["exercise_coverage"] == 0.3 and j["R7"]["per_person_coverage"]["PPG-DaLiA/S1"]["calm_rest"] == 1.0
    cov["exercise"]["trusted"] = 80
    assert round1.judge([_judge_row("PPG-DaLiA", "S1", coverage=cov)], LIM, veto=False)["R7"]["status"] == "pass"


def test_hyperventilation_has_its_own_line_off_and_on():
    j = round1.judge([_judge_row("Stress-Predict", "S01", hv=(3, 2))], LIM, veto=False)
    assert j["hyperventilation"]["openings_off"] == 3 and j["hyperventilation"]["openings_on"] == 2
    assert j["R4"]["lookalike_off"] == 0 and j["offer_budget"]["listed_not_counted"]["hyperventilation"] == 2
