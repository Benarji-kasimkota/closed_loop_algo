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


def test_countdown_check_catches_movement_without_a_cancel():
    ok = [row(0, commands=["start_countdown"]), row(5, motion="light"), ]
    ok[1]["commands"] = ["stop_countdown"]
    bad = [row(0, commands=["start_countdown"]), row(5, motion="light")]
    assert round1.countdown_respects_movement(ok)["pass"]
    assert not round1.countdown_respects_movement(bad)["pass"]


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
    (person / "tags_S01.csv").write_text(f"{t0 + 300}\n{t0 + 480}\n{t0 + 600}\n{t0 + 700}\n")
    from closed_loop.harness import datasets  # noqa: F401  (registers the loader)
    recs = loaders.LOADERS["stress_predict"](tmp_path)
    assert len(recs) == 1
    r = recs[0]
    assert r.dataset == "Stress-Predict" and r.subject == "S01"
    tasks = [(a, b) for a, b, c in r.segments if c == "stress_task"]
    assert tasks == [(300.0, 480.0), (600.0, 700.0)]
    assert any("still wrist" in n for n in r.notes)
    assert r.condition_at(100.0) == "rest"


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
