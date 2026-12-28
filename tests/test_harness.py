"""Harness tests on synthetic files written in the public datasets' own formats.

No real data here: the files are made by tests/synthetic.py. These check the
loaders, the ECG reference, the scoring and that every test runs end to end.
"""

import os
import pickle

import numpy as np
import pytest

from closed_loop.config import Config
from closed_loop.harness import loaders, runner
from closed_loop.harness.ecg import r_peaks
from closed_loop.harness.metrics import match_beats, rule_of_three
from synthetic import accelerometer, beat_times, ppg_from_beats

ECG_FS = 700.0


def ecg_from_beats(duration_s, beats, rng):
    n = int(duration_s * ECG_FS)
    t = np.arange(n) / ECG_FS
    x = rng.normal(0, 0.02, n)
    for b in beats:
        i0, i1 = int((b - 0.05) * ECG_FS), int((b + 0.05) * ECG_FS)
        if 0 <= i0 and i1 < n:
            tt = t[i0:i1] - b
            x[i0:i1] += np.exp(-tt**2 / (2 * 0.008**2)) - 0.2 * np.exp(-(tt - 0.03)**2 / (2 * 0.01**2))
    return x


def make_session(rng, parts):
    """parts: list of (seconds, hr, label, motion)."""
    beats_all, ppg, acc, labels = [], [], [], []
    t0 = 0.0
    for dur, hr, lab, motion in parts:
        b = beat_times(dur, hr, rng=rng) + t0
        beats_all.append(b)
        ppg.append(ppg_from_beats(dur, b - t0 + 0.25, rng=rng))  # wrist pulse arrives ~0.25 s after the R peak
        a = accelerometer(dur, motion, rng=rng)
        acc.append(a)
        labels.append(np.full(int(dur * ECG_FS), lab))
        t0 += dur
    beats = np.concatenate(beats_all)
    dur = t0
    return beats, np.concatenate(ppg), np.concatenate(acc), np.concatenate(labels), ecg_from_beats(dur, beats, rng)


@pytest.fixture(scope="module")
def wesad_file(tmp_path_factory):
    rng = np.random.default_rng(0)
    beats, ppg, acc, labels, ecg = make_session(rng, [(480, 66, 1, "still"), (360, 100, 2, "still"), (240, 72, 3, "still")])
    n4 = int(len(ppg) / 64 * 4)
    d = {"subject": "S99",
         "signal": {"wrist": {"BVP": ppg[:, None], "ACC": np.round(acc * 64).astype(np.int8),
                              "EDA": np.full((n4, 1), 2.0), "TEMP": np.full((n4, 1), 33.0)},
                    "chest": {"ECG": ecg[:, None]}},
         "label": labels.astype(np.int64)}
    p = tmp_path_factory.mktemp("wesad") / "S99.pkl"
    with open(p, "wb") as fh:
        pickle.dump(d, fh, protocol=2)
    return p, beats


def test_wesad_loader_reads_format_and_converts_units(wesad_file):
    p, _ = wesad_file
    rec = loaders.load_wesad(p)
    assert rec.subject == "S99" and rec.bvp_fs == 64.0
    assert [c for _, _, c in rec.segments] == ["baseline", "stress", "amusement"]
    assert abs(np.median(np.linalg.norm(rec.acc, axis=1)) - 1.0) < 0.05  # 1/64 g -> g


def test_unpickler_refuses_code(tmp_path):
    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))
    p = tmp_path / "evil.pkl"
    with open(p, "wb") as fh:
        pickle.dump({"x": Evil()}, fh)
    with pytest.raises(pickle.UnpicklingError):
        loaders.safe_load_pickle(p)


def test_ecg_reference_finds_the_beats(wesad_file):
    p, beats = wesad_file
    rec = loaders.load_wesad(p)
    m = match_beats(beats, r_peaks(rec.ecg, rec.ecg_fs), tol_s=0.05, delay_s=0.0)
    assert m["f1"] > 98


def test_beat_matching_aligns_the_wrist_delay():
    ref = np.arange(0, 60, 0.9)
    m = match_beats(ref, ref + 0.27)
    assert m["f1"] == 100.0 and abs(m["delay_s"] - 0.27) < 1e-6


def test_rule_of_three():
    assert rule_of_three(0, 100.0) == pytest.approx(0.03)
    assert rule_of_three(1, 100.0) is None


def test_all_runnable_tests_run_end_to_end(wesad_file):
    p, _ = wesad_file
    rec = loaders.load_wesad(p)
    res = runner.run_all([rec], Config(), quick=True)
    assert res["header"]["model_version"] and len(res["header"]["config_hash"]) == 16
    tests = {r["test"] for r in res["results"]}
    assert {"T1", "T2", "T4", "T10", "T3", "T6", "T8", "T9"} <= tests
    t1 = [r for r in res["results"] if r["test"] == "T1" and r.get("condition") == "baseline"][0]
    assert t1["f1"] > 90
    t10 = [r for r in res["results"] if r["test"] == "T10"][0]
    assert t10["countdown_starts"] == 0 and t10["emergency_calls"] == 0
    t4 = {r["condition"]: r for r in res["results"] if r["test"] == "T4"}
    assert set(t4) >= {"baseline", "stress", "amusement"}


def test_e4_folder_loader(tmp_path):
    rng = np.random.default_rng(1)
    dur = 120
    b = beat_times(dur, 70, rng=rng)
    ppg = ppg_from_beats(dur, b, rng=rng)
    acc = np.round(accelerometer(dur, "still", rng=rng) * 64)
    start = 1_700_000_000.0
    with open(tmp_path / "BVP.csv", "w") as fh:
        fh.write(f"{start}\n64.000000\n" + "\n".join(f"{v:.4f}" for v in ppg) + "\n")
    with open(tmp_path / "ACC.csv", "w") as fh:
        fh.write(f"{start}, {start}, {start}\n32.000000, 32.000000, 32.000000\n" +
                 "\n".join(f"{int(a)},{int(c)},{int(d)}" for a, c, d in acc) + "\n")
    rec = loaders.load_e4_folder(tmp_path, dataset="Hongn2025", subject="p1")
    assert rec.acc.shape[1] == 3 and abs(rec.duration_s - dur) < 1
    feats = list(runner.windows(rec, Config()))
    assert len(feats) == int((dur - 60) // 10) + 1


def _write_wesad(path, parts, seed=0):
    rng = np.random.default_rng(seed)
    beats, ppg, acc, labels, ecg = make_session(rng, parts)
    n4 = int(len(ppg) / 64 * 4)
    d = {"subject": path.stem, "signal": {"wrist": {"BVP": ppg[:, None], "ACC": np.round(acc * 64).astype(np.int8),
                                                    "EDA": np.full((n4, 1), 2.0), "TEMP": np.full((n4, 1), 33.0)},
                                          "chest": {"ECG": ecg[:, None]}}, "label": labels.astype(np.int64)}
    with open(path, "wb") as fh:
        pickle.dump(d, fh, protocol=2)
    return path


def test_t2_ceiling_fires_on_an_ecg_confirmed_fast_still_stretch(tmp_path):
    p = _write_wesad(tmp_path / "S98.pkl", [(480, 66, 1, "still"), (240, 160, 2, "still")])
    rec = loaders.load_wesad(p)
    rows = runner.t2_safety_under_motion(rec, Config())
    ceiling = [r for r in rows if ">=150" in r["rule"]][0]
    assert ceiling["qualifying_stretches"] >= 1 and ceiling["missed"] == 0
    assert ceiling["median_delay_s"] is not None and ceiling["median_delay_s"] <= 10.0


def test_t5_counts_offers_during_exercise_as_errors():
    rows = [{"test": "T5", "dataset": "d", "subject": "s", "condition": "cycling", "offers_during_exercise": 2}]
    assert runner.judge(rows, runner.DEFAULT_LIMITS)["T5_errors"] == [("d", "s", "cycling", 2)]


def test_offer_rate_proof_needs_336_hours_with_no_offers():
    from closed_loop.harness.runner import DEFAULT_LIMITS, t4_offer_rate_proof
    short = [{"test": "T4", "dataset": "WESAD", "hours": 30.0, "gentle_offers": 0, "pacer_starts": 0}]
    r = t4_offer_rate_proof(short, DEFAULT_LIMITS)
    assert not r["enough_hours"] and not r["shows_under_1_per_week"]
    long = [{"test": "T4", "dataset": d, "hours": 170.0, "gentle_offers": 0, "pacer_starts": 0} for d in ("A", "B")]
    r = t4_offer_rate_proof(long, DEFAULT_LIMITS)
    assert r["enough_hours"] and r["shows_under_1_per_week"] and r["upper95_offers_per_week"] < 1.0
    one = [{"test": "T4", "dataset": "A", "hours": 340.0, "gentle_offers": 1, "pacer_starts": 0}]
    assert not t4_offer_rate_proof(one, DEFAULT_LIMITS)["shows_under_1_per_week"]
