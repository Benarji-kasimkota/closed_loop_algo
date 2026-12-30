"""Gate presets (Phase B day 4): 1 unneeded offer a week vs 1 a day, scored side by side.

Synthetic only. Team 3's settings are modelled and untested, so these tests check the
plumbing (applying, loading, scoring, reporting) and that the numbers are Team 3's.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from closed_loop.config import Config
from closed_loop.harness import loaders, runner
from closed_loop.presets import GATE_PRESETS, apply_preset, get_preset, hours_needed_for, load_presets
from synthetic import accelerometer, beat_times, ppg_from_beats


def rec(rng, dur, hr=62.0, subject="p1", dataset="X", events=()):
    b = beat_times(dur, hr, rng=rng)
    ppg = ppg_from_beats(dur, b, rng=rng)
    acc = accelerometer(dur, "still", fs=32.0, rng=rng)
    r = loaders.Recording(dataset, subject, ppg, 64.0, acc, 32.0)
    r.events = list(events)
    return r


def row(t, commands=(), armed=True, asleep=False, gate=False):
    return {"t": float(t), "condition": None, "level": 0, "scored": True, "commands": list(commands),
            "messages": [], "two_check": None, "asleep": asleep, "armed": armed, "gate_open": gate, "event": None}


def blank_rec(events, dataset="X", subject="p"):
    r = loaders.Recording(dataset, subject, np.zeros(10), 64.0, np.zeros((10, 3)), 32.0)
    r.events = list(events)
    return r


# ---------------------------------------------------------------- presets
def test_both_presets_exist_with_their_targets():
    assert set(GATE_PRESETS) == {"one_a_week", "one_a_day"}
    assert GATE_PRESETS["one_a_week"]["target_offers_per_week"] == 1.0
    assert GATE_PRESETS["one_a_day"]["target_offers_per_week"] == 7.0
    for p in GATE_PRESETS.values():
        assert "untested" in p["status"] and p["settings"]["action.wearer_pacer_button"] is True
    assert GATE_PRESETS["one_a_week"]["startup_week_max_gate_openings"] == 0
    assert GATE_PRESETS["one_a_day"]["startup_week_max_gate_openings"] == 7


def test_presets_hold_team3s_day4_numbers():
    cfg = Config()
    wk = apply_preset(cfg, GATE_PRESETS["one_a_week"]).two_check
    assert (wk.gate_min_rise_bpm, wk.gate_hr_z, wk.gate_window_s, wk.gate_share, wk.gate_no_steps_before_s) == \
        (20.0, 3.0, 600.0, 0.8, 900.0)  # 8 of 10 minutes
    day = apply_preset(cfg, GATE_PRESETS["one_a_day"]).two_check
    assert (day.gate_min_rise_bpm, day.gate_hr_z, day.gate_window_s, day.gate_share, day.gate_no_steps_before_s) == \
        (12.0, 2.0, 300.0, 0.8, 600.0)  # 4 of 5 minutes
    assert wk.gate_needs_awake and day.gate_needs_awake


def test_a_preset_changes_only_its_settings():
    cfg = Config()
    day = apply_preset(cfg, GATE_PRESETS["one_a_day"])
    assert day.two_check.offers_per_week_for_alpha == 7.0 and isinstance(day.two_check.offers_per_week_for_alpha, float)
    assert day.action.max_gentle_offers_per_week == 7
    assert day.two_check.short_window_s == cfg.two_check.short_window_s
    assert day.safety == cfg.safety and day.escalation == cfg.escalation
    assert cfg.two_check.gate_min_rise_bpm == 0.0 and cfg.two_check.gate_window_s is None  # the original is untouched


def test_hours_needed_follow_the_rule_of_three():
    assert hours_needed_for(1.0) == pytest.approx(336.0)
    assert hours_needed_for(7.0) == pytest.approx(48.0)


@pytest.mark.parametrize("bad", [
    {"target_offers_per_week": 1.0, "settings": {"two_check.no_such": 1}},
    {"target_offers_per_week": 1.0, "settings": {"two_check.gate_hr_z": "high"}},
    {"target_offers_per_week": 1.0, "settings": {"two_check.enabled": 1}},
    {"target_offers_per_week": 0, "settings": {}},
    {"settings": {}},
    {"target_offers_per_week": 1.0},
])
def test_bad_presets_are_refused(bad):
    with pytest.raises(ValueError):
        apply_preset(Config(), bad)


def test_unknown_preset_name_is_refused():
    with pytest.raises(KeyError):
        get_preset("one_an_hour")


def test_team3_numbers_can_come_from_a_json_file(tmp_path):
    f = tmp_path / "presets.json"
    f.write_text(json.dumps({
        "_note": "Team 3, day 4",
        "one_a_day": {"label": "1 a day", "target_offers_per_week": 7,
                      "settings": {"two_check.gate_hr_z": 1.2, "two_check.gate_share": 0.7,
                                   "two_check.gate_window_s": None}},
    }))
    p = load_presets(f)
    assert set(p) == {"one_a_week", "one_a_day"}
    assert p["one_a_day"]["settings"]["two_check.gate_hr_z"] == 1.2
    assert p["one_a_week"] == GATE_PRESETS["one_a_week"]
    assert GATE_PRESETS["one_a_day"]["settings"]["two_check.gate_hr_z"] == 2.0  # built-ins untouched
    f.write_text(json.dumps({"x": {"target_offers_per_week": 1, "settings": {"nope.nope": 1}}}))
    with pytest.raises(ValueError):
        load_presets(f)


# ---------------------------------------------------------------- missed episodes
def test_an_offer_during_or_soon_after_an_episode_catches_it():
    rows = [row(t) for t in range(0, 4000, 10)]
    rows[110]["commands"] = ["haptic_tap"]  # t = 1100, inside the first episode
    rows[260]["commands"] = ["start_pacer"]  # t = 2600, 500 s after the second ends
    r = blank_rec([(1000, 1200, "button_press"), (1900, 2100, "confirmed_stress"), (3000, 3100, "exam")])
    e = runner.t4_missed_episodes(r, {"rows": rows})
    assert e["labelled_episodes"] == 3 and e["countable_episodes"] == 3
    assert e["caught"] == 2 and e["missed"] == 1
    assert e["episodes"][0]["first_offer_s_after_start"] == 100
    assert e["episodes"][2]["kind"] == "exam" and not e["episodes"][2]["caught"]


def test_offer_after_the_match_window_does_not_count():
    rows = [row(t) for t in range(0, 4000, 10)]
    rows[250]["commands"] = ["haptic_tap"]  # t = 2500, 1300 s after the episode ends
    e = runner.t4_missed_episodes(blank_rec([(1000, 1200, "button_press")]), {"rows": rows})
    assert e["missed"] == 1
    lim = {"T4": {"episode_match_before_s": 0, "episode_match_after_s": 1800}}
    assert runner.t4_missed_episodes(blank_rec([(1000, 1200, "button_press")]), {"rows": rows}, lim)["caught"] == 1


def test_episodes_while_asleep_or_not_armed_are_not_countable():
    rows = [row(t, armed=t >= 2000, asleep=3000 <= t < 3500) for t in range(0, 4000, 10)]
    r = blank_rec([(500, 600, "button_press"), (3100, 3200, "button_press"), (2200, 2300, "button_press")])
    e = runner.t4_missed_episodes(r, {"rows": rows}, {"T4": {"episode_match_after_s": 0}})
    assert e["not_countable"] == 2 and e["countable_episodes"] == 1 and e["missed"] == 1


def test_missed_episodes_say_whether_the_gate_opened():
    rows = [row(t, gate=1000 <= t <= 1100) for t in range(0, 4000, 10)]
    r = blank_rec([(1000, 1200, "button_press"), (2500, 2600, "button_press")])
    e = runner.t4_missed_episodes(r, {"rows": rows})
    assert e["missed_gate_opened"] == 1 and e["missed_gate_never_opened"] == 1


def test_only_stress_events_are_episodes():
    rows = [row(t) for t in range(0, 2000, 10)]
    r = blank_rec([(100, 200, "not_stress"), (300, 400, "button_press")])
    assert runner.t4_missed_episodes(r, {"rows": rows})["labelled_episodes"] == 1


# ---------------------------------------------------------------- preset report
def test_preset_report_gives_offers_per_waking_week_and_misses_for_each(monkeypatch):
    cfg = Config()
    hop = cfg.signal.hop_s
    seen = []

    def fake_replay(r, pcfg, **k):
        seen.append(pcfg.two_check.gate_hr_z)
        n = int(16 * 3600 / hop)  # 16 waking hours
        rows = [row(i * hop) for i in range(n)]
        if pcfg.two_check.gate_hr_z < 3.0:  # the looser preset makes two offers, one during the episode
            rows[10]["commands"] = ["haptic_tap"]
            rows[400]["commands"] = ["haptic_tap"]
            rows[400]["event"] = "during"
        return {"rows": rows, "mode": runner.LONG_WEAR}
    monkeypatch.setattr(runner, "replay", fake_replay)
    r = blank_rec([(400 * hop - 5, 400 * hop + 60, "button_press")])
    out = runner.t4_presets([r], cfg)
    summ = {x["preset"]: x for x in out if x["test"] == "T4_presets"}
    assert set(summ) == {"one_a_week", "one_a_day"} and sorted(seen) == [2.0, 3.0]
    wk, day = summ["one_a_week"], summ["one_a_day"]
    assert wk["gentle_offers"] == 0 and wk["offers_per_waking_week"] == 0.0
    assert wk["missed_episodes"] == 1 and wk["countable_episodes"] == 1 and wk["missed_share"] == 1.0
    assert day["gentle_offers"] == 1  # the offer during the labelled episode is not unneeded
    assert day["offers_per_waking_week"] == pytest.approx(1 / 16 * 112, rel=1e-3)
    assert day["missed_episodes"] == 0
    assert wk["hours_needed_at_zero_offers"] == pytest.approx(336) and not wk["enough_hours"]
    assert day["hours_needed_at_zero_offers"] == pytest.approx(48)
    assert not wk["shows_under_target"]  # 16 hours with zero offers is too few to show under 1 a week
    assert wk["by_dataset"]["X"]["missed_episodes"] == 1
    eps = [x for x in out if x["test"] == "T4_episodes"]
    assert {x["preset"] for x in eps} == {"one_a_week", "one_a_day"}


def test_run_all_reuses_the_main_replay_for_a_preset_equal_to_the_config(monkeypatch):
    calls = []
    real = runner.replay

    def counting(r, c, **k):
        calls.append(c.two_check.gate_hr_z)
        return real(r, c, **k)
    monkeypatch.setattr(runner, "replay", counting)
    rng = np.random.default_rng(3)
    r = rec(rng, 600, events=[(200.0, 300.0, "button_press")])
    cfg = apply_preset(Config(), GATE_PRESETS["one_a_week"])
    res = runner.run_all([r], cfg, quick=True, presets=GATE_PRESETS)
    assert calls == [3.0, 2.0]  # main run (= one_a_week), then only the one_a_day preset
    summ = [x for x in res["results"] if x.get("test") == "T4_presets"]
    assert [x["preset"] for x in summ] == ["one_a_week", "one_a_day"]
    assert set(res["header"]["gate_presets"]) == {"one_a_week", "one_a_day"}
    assert set(res["pass"]["T4_presets"]) == {"one_a_week", "one_a_day"}
    assert summ[0]["labelled_episodes"] == 1


def test_run_all_without_presets_adds_no_preset_rows():
    rng = np.random.default_rng(4)
    res = runner.run_all([rec(rng, 300)], Config(), quick=True)
    assert not any(x.get("test") in ("T4_presets", "T4_episodes") for x in res["results"])
    assert "gate_presets" not in res["header"]


def test_summary_has_a_presets_table():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import run_public_tests as cli
    rng = np.random.default_rng(5)
    res = runner.run_all([rec(rng, 300, events=[(100.0, 200.0, "button_press")])], Config(), quick=True,
                         presets=GATE_PRESETS)
    md = cli.summary_md(res)
    assert "## Gate presets (T4_presets)" in md
    assert "| one_a_week | 1 |" in md and "| one_a_day | 7 |" in md
    assert "## T4_episodes" not in md
    assert "two_check.gate_min_rise_bpm = 12.0" in md
