"""Phase B day 3 model changes (Teams 1 and 3, Dec 29): synthetic checks only.

Team 1: settled check (tap first, then a heart-rate trend), watching the cue,
pacer defaults, the 30-minute recovery log, personalizing in three steps and
optional scaling from unlabelled wear. Team 3: correlated readings and the
long check against the baseline's top 1%.
"""

from dataclasses import replace

import numpy as np
import pytest

from closed_loop.config import PROVENANCE, ActionConfig, Config, PersonalizeConfig, TwoCheckConfig
from closed_loop.escalation import Escalation, Stage
from closed_loop.messages import MESSAGES
from closed_loop.personalize import Personalizer, balanced_accuracy
from closed_loop.pipeline import ClosedLoop
from closed_loop.recovery import CueMonitor, RecoveryLog
from closed_loop.records import Command, Features, MotionClass, UserProfile
from closed_loop.two_checks import (TwoCheck, effective_n, lag1_autocorr, pooled_autocorr, spaced,
                                    top_percentile_p, welch_one_sided_p)

from synthetic import Person, features
from test_two_checks import BASE, NOW, feed, z_of

P = Person()


def f_at(t, hr, motion=MotionClass.STILL, grade="good", ln_rmssd=3.8):
    return Features(t_end=t, motion=motion, motion_intensity=0.005, rhythmic_motion=False, hr=hr, safety_hr=hr,
                    ln_rmssd=ln_rmssd, hr_ok=True, hrv_ok=True, hour_of_day=10.0, signal_grade=grade)


def cmds(acts):
    return [a.command for a in acts]


def test_every_new_setting_has_a_source():
    for name in [f"personalize.{k}" for k in PersonalizeConfig.__dataclass_fields__]:
        assert name in PROVENANCE, name


# ---------------------------------------------------------------- Team 1 (1): settled check
def esc(**kw):
    cfg = Config()
    return Escalation(replace(cfg.escalation, **kw), cfg.safety, UserProfile(trusted_contact_consented=True))


def test_settled_needs_the_tap_first():
    e = esc()
    e.start_session(0.0, f_at(0.0, 110.0))
    e.session_ended(300.0, f_at(300.0, 90.0), 65.0)
    acts = e.answer(False, 310.0, f_at(310.0, 66.0), 65.0)  # heart rate is back, but the person says no
    assert e.state.stage == Stage.OFFERED and Command.OFFER_SECOND_SESSION in cmds(acts)


def test_settled_when_trending_down_though_still_well_above_baseline():
    """Team 1: heart rate doesn't need to be back within 10 minutes, only heading there."""
    e = esc()
    e.start_session(0.0, f_at(0.0, 110.0))
    for i in range(31):
        t = 300.0 + 10 * i
        e.tick(t, f_at(t, 108.0 - 0.1 * i), 65.0, True)  # falling slowly, still about 40 above baseline
    e.session_ended(610.0, f_at(610.0, 105.0), 65.0)
    assert e.answer(True, 620.0, f_at(620.0, 105.0), 65.0) == [] and e.state.stage == Stage.IDLE
    old = esc(settle_rule="fraction")  # v0.2 rule: half the rise must be gone
    old.start_session(0.0, f_at(0.0, 110.0))
    old.session_ended(300.0, f_at(300.0, 105.0), 65.0)
    assert Command.OFFER_SECOND_SESSION in cmds(old.answer(True, 310.0, f_at(310.0, 105.0), 65.0))


def test_not_settled_when_heart_rate_is_climbing():
    e = esc()
    e.start_session(0.0, f_at(0.0, 100.0))
    for i in range(31):
        t = 300.0 + 10 * i
        e.tick(t, f_at(t, 90.0 + 0.3 * i), 65.0, True)  # below the start but climbing
    acts = e.answer(True, 620.0, f_at(620.0, 99.0), 65.0)
    assert Command.OFFER_SECOND_SESSION in cmds(acts)  # says better: optional second round, no pressure


# ---------------------------------------------------------------- Team 1 (2): watch the cue
def drive_cue(mode, hrs, start_hr=90.0):
    cm = CueMonitor(replace(ActionConfig(), cue_monitor=mode))
    cm.start(0.0, f_at(0.0, start_hr))
    out = []
    for i, hr in enumerate(hrs, start=1):
        out += cm.step(i * 10.0, f_at(i * 10.0, hr))
    return cm, out


def test_cue_switches_when_arousal_rises_and_holds():
    cm, out = drive_cue("switch", [90.0] * 6 + [100.0] * 8)
    assert cmds(out) == [Command.STOP_PACER, Command.PHONE_MESSAGE]
    assert out[1].params["message_id"] == "cue_switch_offer" and cm.stopped_for_rise
    _, out = drive_cue("stop", [90.0] * 6 + [100.0] * 8)
    assert out[1].params["message_id"] == "cue_stopped"


def test_cue_keeps_running_for_a_short_blip_or_in_the_first_minute():
    _, out = drive_cue("switch", [100.0] * 5 + [90.0] * 20)  # first minute only
    assert out == []
    _, out = drive_cue("switch", [90.0] * 6 + [100.0] * 4 + [90.0] * 10)  # 40 s blip
    assert out == []
    _, out = drive_cue("off", [90.0] * 6 + [110.0] * 20)
    assert out == []


def test_cue_messages_follow_the_wording_rules():
    for k in ("cue_stopped", "cue_switch_offer", "recovery_tap", "recovery_tap_later"):
        t = MESSAGES[k].lower()
        assert "panic" not in t and "deep" not in t and "heart" not in t


# ---------------------------------------------------------------- Team 1 (3): pacer defaults
def test_pacer_defaults_pulse_below_resting_six_breaths_five_minutes():
    loop = ClosedLoop()
    loop.actions.resting_hr = 65.0
    p = loop.actions.pacer_params(breathing_rate=None)
    assert p["pulse_bpm"] == pytest.approx(52.0)  # about 20% below resting
    assert 60.0 / (p["inhale_s"] + p["exhale_s"]) == pytest.approx(6.0)
    assert p["min_minutes"] == 5.0 and "never deep" in p["breathing_wording"]


# ---------------------------------------------------------------- Team 1 (4): recovery log
def test_recovery_log_rows_every_minute_for_30_min_and_two_taps():
    log = RecoveryLog(ActionConfig(), 0.0, 300.0)
    out = []
    for i in range(0, 181):
        t = 300.0 + 10.0 * i
        out += log.step(t, f_at(t, 80.0 - i * 0.05), escalation_prompting=False)
    taps = [a for a in out if a.command == Command.PHONE_CHECK_IN]
    assert [a.params["message_id"] for a in taps] == ["recovery_tap", "recovery_tap_later"]
    assert taps[1].params["recovery_at_s"] == 600.0
    assert log.done and len(log.rows) == 31 and log.rows[0]["minute"] == 0
    assert all(r["hr"] is not None and r["ln_rmssd"] is not None and r["motion"] == "still" for r in log.rows)
    assert out[-1].command == Command.LOG_ONLY and out[-1].params["event"] == "recovery_log"
    log.answer(1000.0, "calmer")
    assert log.taps == [(1000.0, 600.0, "calmer")]
    with pytest.raises(ValueError):
        log.answer(1000.0, "panicky")


def test_recovery_taps_stay_quiet_while_the_after_session_check_in_runs():
    log = RecoveryLog(ActionConfig(), 0.0, 300.0)
    out = log.step(300.0, f_at(300.0, 90.0), escalation_prompting=False, merged_prompt=True)
    out += log.step(900.0, f_at(900.0, 90.0), escalation_prompting=True)
    assert [a for a in out if a.command == Command.PHONE_CHECK_IN] == []
    assert [h for _, _, h in log.taps_sent] == ["merged with the after-session check-in",
                                                "skipped: the after-session check-in is running"]


def test_loop_logs_recovery_after_the_wearer_stops_the_pacer():
    loop = ClosedLoop()
    rng = np.random.default_rng(0)
    loop.process_features(features(0.0, P, rng))
    loop.user_start_breathing(10.0)
    for i in range(2, 30):
        loop.process_features(features(i * 10.0, P, rng))
    loop.user_stop_breathing(300.0)
    acts = []
    for i in range(31, 31 + 185):
        acts += loop.process_features(features(i * 10.0, P, rng)).actions
    assert [a.params["message_id"] for a in acts if a.command == Command.PHONE_CHECK_IN][:2] == ["recovery_tap", "recovery_tap_later"]
    assert len(loop.recovery_logs) == 1 and loop.recovery_logs[0].done
    assert loop.recovery_logs[0].cue_started_at == 10.0
    loop.recovery_answer("about_the_same", 2300.0)
    assert loop.recovery_logs[0].taps[-1][2] == "about_the_same"


def test_loop_stops_the_cue_when_arousal_rises_during_it():
    loop = ClosedLoop()
    rng = np.random.default_rng(1)
    loop.process_features(features(0.0, P, rng, hr_add=20.0))
    loop.user_start_breathing(10.0)
    acts = []
    for i in range(2, 40):
        acts += loop.process_features(features(i * 10.0, P, rng, hr_add=20.0 if i < 10 else 40.0)).actions
    assert Command.STOP_PACER in cmds(acts) and not loop.actions.pacer.running
    assert any(a.params.get("message_id") == "cue_switch_offer" for a in acts)
    assert loop.recovery is not None and loop.recovery.stopped_for_rise


# ---------------------------------------------------------------- Team 1 (5), (6): personalize
def labels(n_pos, n_neg, t0=0.0, seed=0):
    """Arousal labels with high EDA, exercise labels with movement: a person-specific pattern."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_pos + n_neg):
        pos = (i % 2 == 0 and n_pos > 0) or n_neg == 0
        if pos and sum(1 for r in rows if r[2] == "stress") >= n_pos:
            pos = False
        if not pos and sum(1 for r in rows if r[2] == "exercise") >= n_neg:
            pos = True
        f = {"hr": 95 + rng.normal(0, 3), "eda_tonic": (6.0 if pos else 2.0) + rng.normal(0, 0.3),
             "motion_intensity": (0.005 if pos else 0.06) + abs(rng.normal(0, 0.003)), "ln_rmssd": 3.2}
        rows.append((t0 + i * 1000.0, f, "stress" if pos else "exercise"))
    return rows


def test_no_personal_model_before_ten_labelled_events():
    pz = Personalizer(PersonalizeConfig())
    r = pz.update(labels(4, 5))
    assert not r["tested"] and r["needed"] == 10 and pz.prob_arousal({"hr": 90}) is None
    assert pz.stage == "personal baseline"


def test_personal_model_switches_only_when_it_beats_generic_on_held_out_labels():
    pz = Personalizer(PersonalizeConfig())
    r = pz.update(labels(6, 6))
    assert r["tested"] and r["held_out"] == 4
    assert r["personal_balanced_accuracy"] > r["generic_balanced_accuracy"] and r["switched"]
    assert pz.stage.startswith("personal model")
    assert pz.prob_arousal({"hr": 95, "eda_tonic": 6.0, "motion_intensity": 0.005}) > 0.5
    assert pz.prob_arousal({"hr": 95, "eda_tonic": 2.0, "motion_intensity": 0.06}) < 0.5


def test_personal_model_does_not_switch_on_noise():
    rng = np.random.default_rng(5)
    rows = [(i * 1000.0, {"hr": 95 + rng.normal(0, 3), "eda_tonic": 3 + rng.normal(0, 1)},
             "stress" if rng.random() < 0.5 else "exercise") for i in range(14)]
    pz = Personalizer(PersonalizeConfig(min_gain=0.3))
    r = pz.update(rows)
    assert r["tested"] and not r["switched"] and pz.prob_arousal({"hr": 95}) is None
    assert "not better yet" in pz.stage


def test_panic_weighting_starts_later():
    pz = Personalizer(PersonalizeConfig(panic_weighting_after=3))
    rows = labels(6, 6)
    pz.update(rows)
    assert not pz.panic_weighting
    rows += [(1e6 + i, {"hr": 120, "eda_tonic": 7.0, "motion_intensity": 0.005}, "sudden_fear") for i in range(3)]
    pz.update(rows)
    assert pz.panic_weighting


def test_unlabelled_wear_sets_the_scaling_when_turned_on():
    pz = Personalizer(PersonalizeConfig(pretrain_on_unlabelled=True, min_unlabelled=50))
    rng = np.random.default_rng(2)
    for _ in range(60):
        pz.observe_unlabelled({k: 1.0 + rng.normal() for k in ("hr", "ln_rmssd", "breathing_rate", "eda_tonic",
                                                            "eda_scr_per_min", "skin_temp_c", "motion_intensity")})
    mu, sd = pz._scaling(np.zeros((3, 7)))
    assert np.allclose(mu, 1.0, atol=0.4) and np.all(sd > 0.5)
    off = Personalizer(PersonalizeConfig())
    off.observe_unlabelled({"hr": 1.0})
    assert off.unlabelled.n.sum() == 0


def test_balanced_accuracy():
    assert balanced_accuracy([1, 1, 0, 0], [1, 1, 1, 1]) == 0.5
    assert balanced_accuracy([1, 0], [1, 0]) == 1.0


def test_labels_keep_the_features_from_the_episode_start():
    loop = ClosedLoop()
    loop._episode_features = {"hr": 101.0}
    loop.label("stress", 5.0)
    assert loop.labels.rows[-1][1] == {"hr": 101.0}


# ---------------------------------------------------------------- Team 3 (3): correlated readings
def test_effective_n_shrinks_with_autocorrelation():
    assert effective_n(10, 0.0) == 10 and effective_n(10, 0.5) == pytest.approx(10 / 3)
    rng = np.random.default_rng(3)
    ar = [0.0]
    for _ in range(199):
        ar.append(0.8 * ar[-1] + rng.normal())
    assert lag1_autocorr(ar) == pytest.approx(0.8, abs=0.1)
    assert lag1_autocorr(rng.normal(size=200)) < 0.2
    assert pooled_autocorr([70, 70.1, 70], [80, 80.1, 80]) < 0.5  # a step between stretches is not correlation


def test_correlated_drift_is_not_read_as_a_sudden_change():
    """Team 3: a slow wander shared by neighbouring minutes looks significant if each minute counts as independent."""
    before = [70.0, 70.6, 71.1, 71.7, 72.2]
    new = [72.8, 73.3, 73.9, 74.4, 75.0]  # one smooth drift, no step
    from closed_loop.two_checks import _one_sided_rank_p
    naive = _one_sided_rank_p(new, before)
    r = pooled_autocorr(new, before)
    adjusted = welch_one_sided_p(new, before, effective_n(5, r), effective_n(5, r))
    assert naive < 0.01 and adjusted > naive


def test_spaced_keeps_every_kth_reading_from_the_newest():
    assert spaced([1, 2, 3, 4, 5], 2) == [1, 3, 5] and spaced([1, 2, 3, 4], 2) == [2, 4]


def test_spaced_mode_runs():
    res = feed(TwoCheck(TwoCheckConfig(reading_spacing="spaced", min_readings=4)), BASE, NOW, [66.0] * 60 + [82.0] * 40, z_of)
    assert len(res) == 1 and res[0].n_new <= 5


# ---------------------------------------------------------------- Team 3 (4): top 1% of the baseline
def test_long_check_compares_with_the_top_percent_not_the_middle():
    rng = np.random.default_rng(4)
    base = 66 + rng.normal(0, 3, 3000)  # 99th percentile about 73
    p_mid, q = top_percentile_p([71, 71, 72, 71, 72], base, 99.0)  # above the middle, below the top 1%
    assert q == pytest.approx(73.0, abs=0.8) and p_mid == 1.0
    p_top, _ = top_percentile_p([80, 81, 80, 82, 81], base, 99.0)
    assert p_top < 1e-8
    p_one, _ = top_percentile_p([80, 66, 66, 66, 66], base, 99.0)
    assert p_one == pytest.approx(1 - 0.99 ** 5, rel=1e-6)
    p_eff, _ = top_percentile_p([80, 81, 80, 82, 81], base, 99.0, n_eff=2.0)
    assert p_eff == pytest.approx(1e-4, rel=1e-6)  # correlated readings count as two


def test_top_percentile_needs_a_baseline_big_enough_for_its_top_1_percent():
    from test_two_checks import baseline_with
    small = baseline_with([66.0] * 300, NOW - 4 * 86400.0)  # about 50 minute readings
    res = feed(TwoCheck(TwoCheckConfig()), small, NOW, [66.0] * 60 + [82.0] * 40, z_of)
    assert res and res[0].long_p is None and "100 needed" in res[0].reason
