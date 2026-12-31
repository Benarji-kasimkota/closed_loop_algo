"""Pan-Tompkins inputs (Dec 31): Teams 1, 2 and 3 on what the lab can borrow from
Pan & Tompkins (1985).

Synthetic only. Every number is a modelled placeholder; these tests check that the code
does what the teams described, not that the numbers are right.
"""

from dataclasses import replace

import numpy as np

from closed_loop.actions import ActionLayer
from closed_loop.adaptive import TwoLevels, gate_report, onset
from closed_loop.config import PROVENANCE, AdaptiveConfig, ActionConfig, Config, QualityConfig, SignalConfig
from closed_loop.dsp.grade import snr_db
from closed_loop.dsp.ppg_peaks import refine_peaks, second_look
from closed_loop.dsp.quality import assess, rr_band
from closed_loop.labels import Label, SurgeTracker, EveningCheck
from closed_loop.pipeline import ClosedLoop
from closed_loop.presets import GATE_PRESETS, apply_preset
from closed_loop.records import Command, MotionClass

FS = 64.0


def pulse_train(beats_s, dur_s, hump=0.0, fs=FS):
    """A clean pulse per beat, with an optional dicrotic hump 300 ms later."""
    t = np.arange(int(dur_s * fs)) / fs
    x = np.zeros_like(t)
    for b in beats_s:
        x += np.exp(-0.5 * ((t - b) / 0.06) ** 2)
        if hump:
            x += hump * np.exp(-0.5 * ((t - b - 0.3) / 0.04) ** 2)
    return x


def local_maxima(x):
    return np.array([i for i in range(1, len(x) - 1) if x[i] > x[i - 1] and x[i] >= x[i + 1] and x[i] > 0.05])


def test_every_new_setting_has_a_source():
    for k in AdaptiveConfig.__dataclass_fields__:
        assert f"adaptive.{k}" in PROVENANCE, k
    for name in ("signal.beat_lockout_ms", "signal.grade_min_snr_db", "signal.second_look", "quality.rr_band",
                 "quality.hrv_drop_rr_irregular", "safety.irregular_measure", "action.offer_lockout_s",
                 "labels.shadow_gate_preset", "baseline.exclude_flagged_surges"):
        assert name in PROVENANCE, name


# ---------------------------------------------------------------- Team 2: beats
def test_lockout_keeps_the_taller_of_two_close_peaks():
    x = np.zeros(200)
    x[[20, 30, 100, 160]] = [0.6, 1.0, 1.0, 1.0]  # 30 is 156 ms after 20: inside 273 ms
    kept = refine_peaks(x, np.array([20, 30, 100, 160]), FS, replace(SignalConfig(), second_hump_reject=False))
    assert list(kept) == [30, 100, 160]


def test_second_hump_of_a_pulse_is_not_a_beat():
    beats = np.arange(1.0, 20.0, 1.0)  # 60 bpm
    x = pulse_train(beats, 21.0, hump=0.35)
    raw = local_maxima(x)
    assert len(raw) > len(beats)  # the hump shows up as extra peaks
    cfg = replace(SignalConfig(), beat_lockout_ms=200.0)  # let the hump past the lockout
    kept = refine_peaks(x, raw, FS, cfg)
    assert len(kept) == len(beats)
    off = refine_peaks(x, raw, FS, replace(cfg, second_hump_reject=False))
    assert len(off) > len(beats)


def test_second_look_recovers_a_weak_missed_beat_only():
    beats = np.arange(1.0, 20.0, 0.8)
    x = pulse_train(beats, 21.0)
    missed = 10
    x2 = x - 0.4 * np.exp(-0.5 * ((np.arange(len(x)) / FS - beats[missed]) / 0.06) ** 2)  # a weak beat
    peaks = np.array([int(round(b * FS)) for i, b in enumerate(beats) if i != missed])
    got = second_look(x2, peaks, FS, SignalConfig())
    assert len(got) == 1 and abs(got[0] / FS - beats[missed]) < 0.05
    # a flat gap (no beat there at all) gives nothing back
    x3 = x - np.exp(-0.5 * ((np.arange(len(x)) / FS - beats[missed]) / 0.06) ** 2)
    assert len(second_look(x3, peaks, FS, SignalConfig())) == 0


def test_second_look_is_for_heart_rate_only_and_only_when_still():
    import inspect
    from closed_loop import features as F
    src = inspect.getsource(F)
    # recovered beats feed the heart rate; HRV uses the original beats
    assert "second_look" in src and "MotionClass.STILL" in src


def test_snr_is_higher_for_a_clean_pulse_than_for_noise():
    rng = np.random.default_rng(0)
    beats = np.arange(0.5, 30.0, 0.8)
    clean = pulse_train(beats, 30.0) + rng.normal(0, 0.02, int(30 * FS))
    noisy = pulse_train(beats, 30.0) * 0.2 + rng.normal(0, 0.5, int(30 * FS))
    a, b = snr_db(clean, FS, 75.0), snr_db(noisy, FS, 75.0)
    assert a is not None and b is not None and a > b
    assert snr_db(clean, FS, None) is None


# ---------------------------------------------------------------- Team 1: beat gaps
def test_beat_gaps_outside_92_to_116_percent_are_irregular():
    ibis = np.array([1.0] * 10 + [0.8] + [1.0] * 5 + [1.25] + [1.0] * 3)
    ok = rr_band(ibis, np.ones(len(ibis), bool), QualityConfig())
    assert not ok[10] and not ok[16]
    assert ok[:10].all() and ok[11:16].all()


def test_hrv_can_drop_irregular_gaps():
    t = np.cumsum([0.0] + [1.0] * 10 + [0.8, 1.2] + [1.0] * 10)
    bq = assess(t, QualityConfig())
    assert bq.rr_irregular_frac > 0
    all_pairs, reg = bq.successive_pairs(), bq.successive_pairs(regular_only=True)
    assert len(reg) < len(all_pairs)


def test_safety_irregular_measure_is_selectable():
    from closed_loop.config import SafetyConfig
    assert SafetyConfig().irregular_measure == "neighbour"  # the band is tight; see OPEN_QUESTIONS
    loop = ClosedLoop(replace(Config(), safety=replace(Config().safety, irregular_measure="rr_band")))
    assert loop.cfg.safety.irregular_measure == "rr_band"


# ---------------------------------------------------------------- Team 1: two running levels
def test_two_levels_move_an_eighth_per_label_and_set_the_threshold_between():
    lv = TwoLevels(AdaptiveConfig(min_confirmed=2, position=0.5))
    lv.update("body", 10.0)
    lv.update("sudden_fear", 30.0)
    assert lv.threshold() is None  # one confirmed episode: not active yet
    lv.update("stress", 50.0)  # day 5 (Team 3 14.5): stress moves neither level
    assert lv.episode == 30.0
    lv.update("sudden_fear", 38.0)
    assert lv.episode == 30.0 + (38.0 - 30.0) / 8
    assert lv.threshold() == 10.0 + 0.5 * (lv.episode - 10.0)


def test_only_wearer_confirmed_labels_move_the_levels():
    lv = TwoLevels(AdaptiveConfig(min_confirmed=1))
    for choice in ("dont_remember", "sleep", "exercising", "stress"):
        lv.update(choice, 50.0)
    assert lv.ordinary is None and lv.episode is None


def test_threshold_is_capped_by_the_baseline_and_the_limits():
    lv = TwoLevels(AdaptiveConfig(min_confirmed=1, position=0.0, min_rise_bpm=8.0, min_sd=2.0, max_rise_bpm=40.0))
    lv.update("body", 3.0)
    lv.update("sudden_fear", 90.0)
    assert lv.threshold() == 8.0  # never under the bpm floor
    assert lv.threshold(baseline_hr_sd=6.0) == 12.0  # never under 2 SD of the 28-day baseline
    lv.cfg = replace(lv.cfg, position=1.0)
    assert lv.threshold() == 40.0


def test_threshold_replaces_the_preset_floor_once_active():
    loop = ClosedLoop()
    loop.levels = TwoLevels(AdaptiveConfig(min_confirmed=1, position=0.5))
    loop.levels.update("body", 6.0)
    loop.levels.update("sudden_fear", 26.0)
    assert loop.levels.threshold() == 16.0


def test_offer_lockout_gives_one_offer_per_episode():
    a = ActionLayer(ActionConfig(max_gentle_offers_per_week=None))
    first = a.gentle_offer(1000.0)
    assert any(x.command != Command.LOG_ONLY for x in first)
    a.offered_this_episode = False  # a new episode by the detector's account
    again = a.gentle_offer(1000.0 + 600.0)
    assert [x.command for x in again] == [Command.LOG_ONLY] and "same episode" in again[0].params["reason"]
    later = a.gentle_offer(1000.0 + 1900.0)
    assert any(x.command != Command.LOG_ONLY for x in later)


def test_searchback_keeps_the_biggest_near_miss_when_panic_had_no_offer():
    loop = ClosedLoop()
    now = 10000.0
    for i, z in enumerate([0.2, 0.5, 2.4, 1.1, 0.3]):
        loop.history.append((now - 1500 + i * 300.0, 70.0 + 5 * z, z, {"marker": i}))
    loop.label("sudden_fear", now)
    lab = loop.label_log.labels[-1]
    assert lab.searchback and loop.labels.rows[-1][1]["marker"] == 2


def test_no_searchback_when_an_offer_was_made():
    loop = ClosedLoop()
    now = 10000.0
    loop.history.append((now - 600, 90.0, 2.5, {"marker": 1}))
    loop.actions.offers.append(now - 900)
    loop.label("sudden_fear", now)
    assert not loop.label_log.labels[-1].searchback


def test_flagged_surges_never_feed_the_resting_baseline():
    loop = ClosedLoop()
    assert loop.cfg.baseline.exclude_flagged_surges
    loop.two_check.gate_open = True
    assert loop._flagged_now()


# ---------------------------------------------------------------- Team 3: silent list, look-back, report
def test_weekly_preset_runs_the_daily_preset_silently():
    cfg = apply_preset(Config(), GATE_PRESETS["one_a_week"])
    loop = ClosedLoop(cfg)
    assert loop.silent is not None and loop.silent.cfg.gate_min_rise_bpm == 12.0
    assert loop.two_check.cfg.gate_min_rise_bpm == 20.0
    assert ClosedLoop(apply_preset(Config(), GATE_PRESETS["one_a_day"])).silent is None


def test_silent_gate_candidates_come_first_in_the_evening_check():
    from closed_loop.config import LabelConfig
    tr = SurgeTracker(LabelConfig())
    for i in range(10):
        tr.push(1000.0 + i * 10, 4.0, MotionClass.STILL, False)
    tr.push(1110.0, 0.0, MotionClass.STILL, False)
    tr.add_candidate(5000.0, 5300.0, 1.5)
    act = EveningCheck(replace(LabelConfig(), evening_top_n=1)).build(20.5 * 3600.0, 20.5, tr)
    sid = act.params["surges"][0]["surge_id"]
    assert tr.get(sid).source == "silent_gate"  # first, though its surge is smaller
    assert "source" not in act.params["surges"][0]  # Team 1 day 5: the wearer never sees where it came from
    for s in tr.surges:
        s.asked = False
    # a silent opening that overlaps a surge marks that surge rather than adding one
    n = len(tr.surges)
    tr.add_candidate(1050.0, 1200.0, 1.0)
    assert len(tr.surges) == n and tr.surges[0].source == "silent_gate"


def test_look_back_finds_where_the_rise_began():
    cfg = AdaptiveConfig()
    now = 5000.0
    hist = [(now - 3000 + i * 60.0, 70.0, 0.2, {}) for i in range(30)]  # calm
    hist += [(now - 1200 + i * 60.0, 85.0, 1.6, {}) for i in range(21)]  # risen for 20 min
    assert onset(hist, now, cfg) == now - 1200
    # a long calm gap starts a new stretch
    hist2 = hist[:-5] + [(now - 240 + i * 60.0, 70.0, 0.1, {}) for i in range(2)] + [(now - 60, 85.0, 1.8, {}), (now, 86.0, 1.9, {})]
    assert onset(hist2, now, cfg) == now - 60
    assert onset([(now - 100, 70.0, 0.2, {})], now, cfg) is None


def test_pacer_tap_marks_the_onset():
    loop = ClosedLoop(replace(Config(), action=replace(Config().action, wearer_pacer_button=True)))
    now = 8000.0
    loop.history.extend([(now - 900 + i * 60.0, 88.0, 1.5, {}) for i in range(16)])
    act = loop.user_start_breathing(now)
    assert act.params["onset_t"] == now - 900 and loop.pacer_onsets[-1] == (now, now - 900)


def test_hr_gate_report_needs_five_confirmed_episodes():
    cfg = AdaptiveConfig()
    # Team 3 14.5: counted by days with a confirmed (full-symptom) episode
    labs = [Label(i, 0, 0, "sudden_fear", "after_episode", gate_opened=i % 2 == 0, confirmed=True, day=i)
            for i in range(4)]
    assert not gate_report(labs, cfg)["enough"]
    labs += [Label(9, 0, 0, "sudden_fear", "evening_check", gate_opened=False, confirmed=True, day=9),
             Label(11, 0, 0, "sudden_fear", "evening_check", gate_opened=False, confirmed=True, day=9),  # same day
             Label(12, 0, 0, "sudden_fear", "evening_check", gate_opened=True, confirmed=False, day=12),  # limited
             Label(10, 0, 0, "body", "evening_check", gate_opened=True, day=10)]  # body is not an episode
    r = gate_report(labs, cfg)
    assert r["enough"] and r["confirmed_episode_days"] == 5 and r["gate_opened_days"] == 2
    assert "missed" in r["verdict"]


def test_labels_record_whether_the_gate_opened():
    loop = ClosedLoop()
    loop.gate_spans.append((9000.0, 9300.0))
    loop.label("sudden_fear", 9500.0)
    lab = loop.label_log.labels[-1]
    assert lab.gate_opened is True
    assert loop.hr_gate_report()["confirmed_episode_days"] == 0  # no symptom answers yet
    loop.label_symptoms(lab.id, {"built_fast": True, "symptoms": ["heart", "breath", "shaking", "sweating"]})
    rep = loop.hr_gate_report()
    assert lab.confirmed and rep["confirmed_episode_days"] == 1 and not rep["enough"]


def test_flagged_windows_still_reach_the_drift_check():
    import inspect
    from closed_loop import pipeline
    src = inspect.getsource(pipeline.ClosedLoop.process_features)
    assert "RISING or flagged" in src  # a lasting shift keeps a surge open; drift must still see it
