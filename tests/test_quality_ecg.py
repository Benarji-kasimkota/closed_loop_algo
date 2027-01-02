"""Team 2's chest-ECG comparison of each quality step (harness/quality_ecg.py)."""

import numpy as np

from closed_loop.config import Config
from closed_loop.harness.quality_ecg import STEPS, add, compare, step_keeps


def part(t0, beat_hr, **kw):
    d = {"t_start": 0.0, "t0": t0, "t1": t0 + 10.0, "grade": "good", "agree": True, "motion": "still",
         "likeness": 0.95, "beat_hr": beat_hr, "spectral_hr": beat_hr}
    d.update(kw)
    return d


def ref_at(hr, span=120.0):
    t = np.arange(0.5, span, 1.0)
    return t, np.full(len(t), hr)


def test_each_step_counts_kept_and_dropped_against_the_ecg():
    cfg = Config()
    rows = [{"parts": [part(0, 70.0), part(10, 95.0, likeness=0.5, grade="poor", agree=False, motion="active"),
                       part(20, 71.0, motion="light")], "snr_parts": [5.0, -10.0, None]}]
    res = compare(rows, ref_at(70.0), cfg, 10.0)
    assert res["parts"] == 3
    lk = res["steps"]["likeness"]
    assert lk["kept"] == 2 and lk["kept_off"] == 0 and lk["dropped"] == 1 and lk["dropped_off"] == 1
    acc = res["steps"]["accelerometer_still"]
    assert acc["kept"] == 1 and acc["dropped"] == 2 and acc["dropped_off_share"] == 0.5
    assert res["steps"]["old_snr"]["cant_tell"] == 1
    assert res["steps"]["combined_grade"]["kept_off_share"] == 0.0


def test_overlapping_windows_read_a_part_once_and_skip_parts_without_ecg():
    cfg = Config()
    rows = [{"parts": [part(0, 70.0)]}, {"parts": [part(0, 70.0)]}, {"parts": [part(500, 70.0)]},
            {"parts": [part(30, None)]}]
    res = compare(rows, ref_at(70.0), cfg)
    assert res["parts"] == 1
    assert compare(rows, None, cfg)["reference"] is None


def test_totals_add_up_and_the_steps_are_fixed():
    cfg = Config()
    one = compare([{"parts": [part(0, 90.0)]}], ref_at(70.0), cfg)
    tot = add(add(None, one), one)
    assert tot["parts"] == 2 and tot["steps"]["combined_grade"]["kept_off_share"] == 1.0
    assert set(step_keeps(part(0, 70.0), 1.0, cfg)) == set(STEPS)


def test_replay_keeps_part_records_only_when_asked_and_the_whole_path_runs():
    from closed_loop.harness.loaders import Recording
    from closed_loop.harness.quality_ecg import quality_vs_ecg
    from closed_loop.harness.runner import replay
    from synthetic import ACC_FS, PPG_FS, accelerometer, beat_times, ppg_from_beats
    dur = 240.0
    beats = beat_times(dur, 70.0, rng=np.random.default_rng(1))
    rec = Recording("WESAD", "S2", ppg_from_beats(dur, beats, rng=np.random.default_rng(2)), PPG_FS,
                    accelerometer(dur, "still", rng=np.random.default_rng(3)), ACC_FS,
                    hr_ref=(beats[1:], 60.0 / np.diff(beats)))
    cfg = Config()
    plain = replay(rec, cfg)["rows"]
    assert plain and "parts" not in plain[-1]
    kept = replay(rec, cfg, parts=True)["rows"]
    assert any(r["parts"] for r in kept) and all("t_start" in p for r in kept for p in r["parts"])
    res = quality_vs_ecg([rec], cfg)
    assert res["all"]["reference"] == "ECG" and res["all"]["parts"] > 0
    # a clean still recording: the combined grade keeps parts that match the ECG
    assert res["all"]["steps"]["combined_grade"]["kept_off_share"] in (None, 0.0) or \
        res["all"]["steps"]["combined_grade"]["kept_off_share"] < 0.1


def test_the_accelerometer_step_alone_drops_arm_swing_parts():
    from closed_loop.harness.loaders import Recording
    from closed_loop.harness.quality_ecg import quality_vs_ecg
    from synthetic import ACC_FS, PPG_FS, accelerometer, beat_times, ppg_from_beats
    dur = 240.0
    beats = beat_times(dur, 75.0, rng=np.random.default_rng(1))
    rec = Recording("WESAD", "S3", ppg_from_beats(dur, beats, rng=np.random.default_rng(2)), PPG_FS,
                    accelerometer(dur, "arm_swing", rng=np.random.default_rng(3)), ACC_FS,
                    hr_ref=(beats[1:], 60.0 / np.diff(beats)))
    st = quality_vs_ecg([rec], Config())["all"]["steps"]["accelerometer_still"]
    assert st["kept"] == 0 and st["dropped"] > 0
