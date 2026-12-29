"""Long-wear harness support (Phase B day 3): real clock, sleep, gaps, waking hours.

Synthetic only. A full multi-day replay takes minutes per day of data, so these tests
check each piece on short recordings and on hand-made replay rows.
"""

import csv

import numpy as np
import pytest

from closed_loop.config import Config
from closed_loop.harness import loaders, runner
from synthetic import accelerometer, beat_times, ppg_from_beats



def rec(rng, dur, hr=62.0, start_unix=None, subject="p1", dataset="X", acc_fs=32.0):
    b = beat_times(dur, hr, rng=rng)
    ppg = ppg_from_beats(dur, b, rng=rng)
    acc = accelerometer(dur, "still", fs=acc_fs, rng=rng)
    return loaders.Recording(dataset, subject, ppg, 64.0, acc, acc_fs, start_unix=start_unix)


def write_e4(folder, start, dur, rng, hr=62.0):
    folder.mkdir(parents=True)
    b = beat_times(dur, hr, rng=rng)
    ppg = ppg_from_beats(dur, b, rng=rng)
    acc = np.round(accelerometer(dur, "still", fs=32.0, rng=rng) * 64)
    with open(folder / "BVP.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow([start]); w.writerow([64.0]); w.writerows([[v] for v in ppg])
    with open(folder / "ACC.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow([start] * 3); w.writerow([32.0] * 3); w.writerows(acc.tolist())


# ---------------------------------------------------------------- stitch
def test_stitch_puts_sessions_in_order_with_nan_over_the_gap():
    rng = np.random.default_rng(1)
    a = rec(rng, 600, start_unix=1_000_000.0)
    b = rec(rng, 600, start_unix=1_000_000.0 + 1800)
    b.segments = [(0.0, 300.0, "sitting")]
    b.sleep = [(300.0, 600.0)]
    s = loaders.stitch([b, a])
    assert s.start_unix == 1_000_000.0
    assert s.duration_s == pytest.approx(2400.0)
    assert np.isnan(s.bvp[int(700 * 64)])  # inside the gap
    assert np.isfinite(s.bvp[:600 * 64]).all() and np.isfinite(s.bvp[1800 * 64:]).all()
    assert s.segments == [(1800.0, 2100.0, "sitting")]
    assert s.sleep == [(2100.0, 2400.0)]
    assert s.ecg is None


def test_stitch_refuses_mixed_people_rates_missing_start_and_long_gaps():
    rng = np.random.default_rng(2)
    a = rec(rng, 120, start_unix=0.0)
    with pytest.raises(ValueError, match="one person"):
        loaders.stitch([a, rec(rng, 120, start_unix=500.0, subject="p2")])
    with pytest.raises(ValueError, match="acc_fs"):
        loaders.stitch([a, rec(rng, 120, start_unix=500.0, acc_fs=64.0)])
    with pytest.raises(ValueError, match="no start time"):
        loaders.stitch([a, rec(rng, 120)])
    with pytest.raises(ValueError, match="over the limit"):
        loaders.stitch([a, rec(rng, 120, start_unix=4 * 86400.0)])


# ---------------------------------------------------------------- windows
def test_windows_skip_gaps_and_carry_the_local_clock_and_sleep():
    rng = np.random.default_rng(3)
    s = loaders.stitch([rec(rng, 600, start_unix=0.0), rec(rng, 600, start_unix=1200.0)])
    s.local_start_s = 23 * 3600.0  # starts at 11 PM local
    s.sleep = [(1200.0, 1800.0)]
    cfg = runner._cfg_for(s, Config())
    got = list(runner.windows(s, cfg))
    ends = [t for t, _ in got]
    # no window may overlap the gap from 600 s to 1200 s
    assert not any(600.0 < t and t - cfg.signal.window_s < 1200.0 for t in ends)
    t, w = got[-1]
    assert w.t_end == pytest.approx(23 * 3600.0 + t)  # model time crosses local midnight
    assert w.hour_of_day is None  # features take the hour from the clock
    assert w.asleep
    assert not got[0][1].asleep


def test_without_a_clock_windows_keep_the_lab_defaults():
    rng = np.random.default_rng(4)
    r = rec(rng, 300)
    t, w = next(iter(runner.windows(r, runner._cfg_for(r, Config()))))
    assert w.t_end == t and w.hour_of_day == 10.0 and not w.asleep


# ---------------------------------------------------------------- replay mode
def test_long_wear_replay_builds_its_own_baseline_and_is_not_armed_early(monkeypatch):
    monkeypatch.setattr(runner, "LONG_WEAR_MIN_DAYS", 0.005)
    rng = np.random.default_rng(5)
    r = rec(rng, 900, start_unix=0.0)
    r.local_start_s = 9 * 3600.0
    assert runner.is_long_wear(r)
    rep = runner.replay(r, Config())
    assert not rep["seeded"] and rep["n_seed"] == 0 and rep["mode"] == runner.LONG_WEAR
    assert rep["rows"] and not any(x["armed"] for x in rep["rows"])  # 15 minutes is far short of 7 days
    t4 = [x for x in runner.t4_t5_false_alarms(r, Config(), rep) if x["test"] == "T4"]
    assert sum(x["waking_armed_hours"] for x in t4) == 0.0
    assert t4[0]["shortcut"] == runner.LONG_WEAR


def test_lab_recording_is_seeded_and_armed_from_the_start():
    rng = np.random.default_rng(6)
    r = rec(rng, 900)
    rep = runner.replay(r, Config())
    assert rep["seeded"] and all(x["armed"] for x in rep["rows"])
    t4 = [x for x in runner.t4_t5_false_alarms(r, Config(), rep) if x["test"] == "T4"]
    assert sum(x["waking_armed_hours"] for x in t4) == pytest.approx(sum(x["hours"] for x in t4))


# ---------------------------------------------------------------- proof hours
def fake_rep(rows):
    return {"rows": rows, "mode": runner.LONG_WEAR}


def row(asleep=False, armed=True, commands=()):
    return {"t": 0.0, "condition": None, "level": 0, "scored": True, "commands": list(commands), "messages": [],
            "two_check": None, "asleep": asleep, "armed": armed}


def test_proof_counts_waking_armed_hours_but_every_offer():
    cfg = Config()
    hop = cfg.signal.hop_s
    per_h = int(3600 / hop)
    rows = ([row(armed=False)] * (24 * per_h)          # first day: baseline still building
            + [row(asleep=True)] * (8 * per_h)          # a night asleep
            + [row()] * (16 * per_h - 1)                # a waking day
            + [row(asleep=True, commands=["haptic_tap"])])  # an offer made while asleep
    r = loaders.Recording("X", "p", np.zeros(10), 64.0, np.zeros((10, 3)), 32.0)
    t4 = runner.t4_t5_false_alarms(r, cfg, fake_rep(rows))
    assert t4[0]["waking_armed_hours"] == pytest.approx(16 - 1 / per_h, abs=1e-3)
    assert t4[0]["asleep_hours"] == pytest.approx(8 + 1 / per_h, abs=1e-3)
    proof = runner.t4_offer_rate_proof(t4, runner.DEFAULT_LIMITS)
    assert proof["hours"] == pytest.approx(16.0, abs=0.01)
    assert proof["gentle_offers"] == 1  # the offer made while asleep still counts
    assert proof["hours_counted"].startswith("waking hours")


def test_proof_still_reads_rows_without_the_new_keys():
    old = [{"test": "T4", "dataset": "X", "hours": 10.0, "gentle_offers": 0, "pacer_starts": 0}]
    assert runner.t4_offer_rate_proof(old, runner.DEFAULT_LIMITS)["hours"] == 10.0


# ---------------------------------------------------------------- loaders
def test_registry_has_the_existing_loaders_and_the_session_loader():
    assert {"wesad", "dalia", "e4", "e4_sessions"} <= set(loaders.LOADERS)


def test_register_adds_a_loader_by_name(monkeypatch):
    monkeypatch.setattr(loaders, "LOADERS", dict(loaders.LOADERS))

    @loaders.register("made_up")
    def load_made_up(path):
        return []
    assert loaders.LOADERS["made_up"] is load_made_up


def test_e4_sessions_stitches_each_person_and_sets_the_clock(tmp_path):
    rng = np.random.default_rng(7)
    day = 86400.0
    start = 1_700_000_000.0  # 2023-11-14 22:13:20 UTC
    write_e4(tmp_path / "A" / "day1", start, 300, rng)
    write_e4(tmp_path / "A" / "day2", start + day, 300, rng)
    write_e4(tmp_path / "B" / "s1", start, 240, rng)
    recs = loaders.load_e4_sessions(tmp_path, utc_offset_h=-5)
    by = {r.subject: r for r in recs}
    assert set(by) == {"A", "B"}
    a = by["A"]
    assert a.duration_s == pytest.approx(day + 300, abs=1.0)
    assert np.isnan(a.bvp[int(3600 * 64)])
    assert a.local_start_s == pytest.approx(loaders.local_seconds(start, -5))
    assert a.local_start_s == pytest.approx((22 - 5) * 3600 + 13 * 60 + 20)
    assert "no sleep labels in an E4 export" in a.notes
    assert np.nanmax(np.abs(a.acc)) < 3.0  # converted to g


def test_e4_sessions_without_offset_runs_as_a_lab_session(tmp_path):
    rng = np.random.default_rng(8)
    write_e4(tmp_path / "A" / "s1", 1_700_000_000.0, 120, rng)
    (r,) = loaders.load_e4_sessions(tmp_path)
    assert r.local_start_s is None and not runner.is_long_wear(r)
    assert any("clock unknown" in n for n in r.notes)


def test_long_wear_run_all_skips_t7_and_reuses_the_replay_for_t10(monkeypatch):
    monkeypatch.setattr(runner, "LONG_WEAR_MIN_DAYS", 0.005)
    calls = {"n": 0}
    real = runner.replay

    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)
    monkeypatch.setattr(runner, "replay", counting)
    rng = np.random.default_rng(9)
    r = rec(rng, 600, start_unix=0.0)
    r.local_start_s = 12 * 3600.0
    res = runner.run_all([r], Config())
    assert calls["n"] == 1
    t7 = [x for x in res["results"] if x.get("test") == "T7"]
    assert t7 and "skipped" in t7[0]["status"]
    t10 = [x for x in res["results"] if x.get("test") == "T10"]
    assert t10[0]["shortcut"] == runner.LONG_WEAR
