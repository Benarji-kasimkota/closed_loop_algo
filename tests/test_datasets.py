"""Loaders for Team 2's long-wear datasets (section 13), on synthetic files in each layout.

No real data: every file here is made by the test. The layouts follow each dataset's own
page as read on Dec 29, 2026; ADARP's zip layout is assumed (standard E4 exports).
"""

import csv
import io
import sys
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from closed_loop.config import Config
from closed_loop.harness import datasets, loaders, runner
from closed_loop.records import Command
from synthetic import accelerometer, beat_times, ppg_from_beats

START = 1_700_000_000.0  # 2023-11-14 22:13:20 UTC


def e4_files(dur, start, rng, acc_scale=64.0, bvp_fs=64.0, tags=()):
    """The text of an E4 export: {name: csv text}. acc_scale: 64 for 1/64 g, 9.80665 for m/s^2."""
    b = beat_times(dur, 62.0, rng=rng)
    ppg = ppg_from_beats(dur, b, fs=bvp_fs, rng=rng) if bvp_fs != 64.0 else ppg_from_beats(dur, b, rng=rng)
    acc = accelerometer(dur, "still", fs=32.0, rng=rng) * acc_scale

    def one(rate, rows, cols=1):
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow([start] * cols); w.writerow([rate] * cols)
        w.writerows(rows)
        return out.getvalue()
    files = {"BVP.csv": one(bvp_fs, [[v] for v in ppg]), "ACC.csv": one(32.0, np.round(acc, 3).tolist(), 3),
             "EDA.csv": one(4.0, [[2.0]] * int(dur * 4)), "TEMP.csv": one(4.0, [[33.0]] * int(dur * 4))}
    files["tags.csv"] = "".join(f"{t}\n" for t in tags)
    return files


def write_folder(folder: Path, files):
    folder.mkdir(parents=True)
    for k, v in files.items():
        (folder / k).write_text(v)


def write_zip(path: Path, files, inner="session/"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        for k, v in files.items():
            zf.writestr(inner + k, v)


# ---------------------------------------------------------------- shared pieces
def test_accelerometer_units_are_read_from_the_data():
    g = np.tile([0.0, 0.0, 1.0], (100, 1))
    assert datasets.acc_to_g(g * 64)[1] == "1/64 g"
    assert datasets.acc_to_g(g * 9.80665)[1] == "m/s^2"
    assert datasets.acc_to_g(g)[1] == "g"
    assert np.allclose(datasets.acc_to_g(g * 9.80665)[0], g)


def test_resample_to_the_model_rate():
    x = np.sin(np.arange(1280) / 128.0 * 2 * np.pi)
    y = datasets.resample(x, 128.0, 64.0)
    assert len(y) == 640
    assert np.allclose(y, np.sin(np.arange(640) / 64.0 * 2 * np.pi), atol=1e-3)


def test_e4_session_from_a_zip_reads_by_name_without_extracting(tmp_path):
    rng = np.random.default_rng(0)
    write_zip(tmp_path / "s.zip", e4_files(120, START, rng, tags=[START + 60]), inner="../../evil/")
    rec, tags, notes = datasets.read_e4_session(tmp_path / "s.zip", "X", "p")
    assert rec is not None and rec.duration_s == pytest.approx(120.0)
    assert tags == [START + 60]
    assert not (tmp_path.parent / "evil").exists()


def test_session_with_128_hz_pulse_is_resampled(tmp_path):
    rng = np.random.default_rng(1)
    write_folder(tmp_path / "s", e4_files(60, START, rng, bvp_fs=128.0))
    rec, _, notes = datasets.read_e4_session(tmp_path / "s", "X", "p")
    assert rec.bvp_fs == 64.0 and len(rec.bvp) == pytest.approx(60 * 64, abs=2)
    assert any("resampled" in n for n in notes)


def test_guess_sleep_marks_still_night_hours_only():
    n = int(8 * 3600 * 32)
    acc = np.tile([0.0, 0.0, 1.0], (n, 1)) + np.random.default_rng(2).normal(0, 0.001, (n, 3))
    acc[: int(2 * 3600 * 32)] += np.random.default_rng(3).normal(0, 0.2, (int(2 * 3600 * 32), 3))  # awake 9-11 PM
    r = loaders.Recording("X", "p", np.zeros(8 * 3600 * 64), 64.0, acc, 32.0, local_start_s=21 * 3600.0)
    spans = datasets.guess_sleep(r)
    assert len(spans) == 1
    assert spans[0][0] == pytest.approx(2 * 3600.0, abs=120) and spans[0][1] == pytest.approx(8 * 3600.0, abs=120)


# ---------------------------------------------------------------- ADARP
def test_adarp_stitches_sessions_and_marks_button_presses(tmp_path):
    rng = np.random.default_rng(4)
    write_folder(tmp_path / "P01" / "day1", e4_files(300, START, rng, tags=[START + 200]))
    write_zip(tmp_path / "P01" / "day2.zip", e4_files(300, START + 3600, rng))
    write_folder(tmp_path / "P02" / "a", e4_files(120, START, rng))
    recs = {r.subject: r for r in datasets.load_adarp(tmp_path, utc_offset_h=-6)}
    assert set(recs) == {"P01", "P02"}
    r = recs["P01"]
    assert r.duration_s == pytest.approx(3900.0, abs=1)
    assert r.events == [(200.0 - 1800.0, 200.0, "button_press")]
    assert r.stress_event_at(100.0) and not r.stress_event_at(1000.0)
    assert r.local_start_s == pytest.approx(loaders.local_seconds(START, -6))
    assert any("assumed" in n for n in r.notes)
    assert "accelerometer read as 1/64 g" in r.notes


def test_adarp_without_offset_is_a_lab_session(tmp_path):
    rng = np.random.default_rng(5)
    write_folder(tmp_path / "P01" / "s", e4_files(60, START, rng))
    (r,) = datasets.load_adarp(tmp_path)
    assert r.local_start_s is None and not runner.is_long_wear(r)


# ---------------------------------------------------------------- nurse
def survey_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["ID", "Start time", "End time", "duration", "date", "Stress level"])
        w.writeheader(); w.writerows(rows)


def test_nurse_reads_zips_in_m_per_s2_and_confirmed_events(tmp_path):
    rng = np.random.default_rng(6)
    write_zip(tmp_path / "5C" / "5C_1700000000.zip", e4_files(1800, START, rng, acc_scale=9.80665))
    local = datetime.utcfromtimestamp(START) + timedelta(hours=-6)  # CST
    day = local.strftime("%Y-%m-%d")

    def hm(m):
        return (local + timedelta(minutes=m)).strftime("%H:%M")
    survey_csv(tmp_path / "SurveyResults.csv", [
        {"ID": "5C", "Start time": hm(5), "End time": hm(10), "duration": "5", "date": day, "Stress level": "2"},
        {"ID": "5C", "Start time": hm(15), "End time": hm(20), "duration": "5", "date": day, "Stress level": "0"},
        {"ID": "5C", "Start time": hm(22), "End time": hm(25), "duration": "3", "date": day, "Stress level": "na"},
        {"ID": "15", "Start time": hm(1), "End time": hm(2), "duration": "1", "date": day, "Stress level": "1"}])
    (r,) = datasets.load_nurse(tmp_path)
    assert r.subject == "5C"
    kinds = [k for _, _, k in r.events]
    assert kinds == ["confirmed_stress", "confirmed_calm"]
    a, b, _ = r.events[0]
    assert a == pytest.approx(300.0, abs=60) and b == pytest.approx(600.0, abs=60)
    assert r.stress_event_at(400.0) and not r.stress_event_at(1000.0)  # calm spans are never stress
    assert "accelerometer read as m/s^2" in r.notes
    assert np.nanmax(np.abs(r.acc)) < 3.0
    assert r.local_start_s == pytest.approx(loaders.local_seconds(START, -6))


def test_nurse_without_survey_says_so(tmp_path):
    rng = np.random.default_rng(7)
    write_folder(tmp_path / "15" / "s", e4_files(60, START, rng))
    (r,) = datasets.load_nurse(tmp_path)
    assert r.events == [] and any("no survey" in n for n in r.notes)


# ---------------------------------------------------------------- BIG IDEAS
def write_timestamp_csv(path, t0, fs, values, gap=None):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        cols = values.shape[1] if values.ndim == 2 else 1
        w.writerow(["Timestamp"] + (["X", "Y", "Z"] if cols == 3 else ["Value"]))
        for i, v in enumerate(values):
            t = i / fs
            if gap and gap[0] <= t < gap[1]:
                continue
            ts = (t0 + timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M:%S.%f")
            w.writerow([ts] + (list(v) if cols == 3 else [float(v)]))


def test_big_ideas_places_samples_by_time_and_leaves_gaps_empty(tmp_path):
    rng = np.random.default_rng(8)
    dur = 600
    t0 = datetime(2020, 2, 13, 15, 28, 50)
    b = beat_times(dur, 62.0, rng=rng)
    d = tmp_path / "001"
    d.mkdir()
    write_timestamp_csv(d / "BVP.csv", t0, 64.0, ppg_from_beats(dur, b, rng=rng), gap=(200, 300))
    write_timestamp_csv(d / "ACC.csv", t0, 32.0, accelerometer(dur, "still", fs=32.0, rng=rng) * 64)
    write_timestamp_csv(d / "EDA.csv", t0, 4.0, np.full(dur * 4, 2.0))
    (r,) = datasets.load_big_ideas(tmp_path, sleep_rule=False)
    assert r.subject == "001" and r.bvp_fs == 64.0
    assert np.isnan(r.bvp[int(250 * 64)]) and np.isfinite(r.bvp[int(100 * 64)])
    assert r.local_start_s == pytest.approx(15 * 3600 + 28 * 60 + 50)
    assert r.events == [] and any("no stress labels" in n for n in r.notes)
    assert r.eda is not None and r.temp is None
    assert np.nanmax(np.abs(r.acc)) < 3.0


def test_timestamp_reader_works_in_chunks(tmp_path):
    t0 = datetime(2020, 1, 1)
    write_timestamp_csv(tmp_path / "x.csv", t0, 4.0, np.arange(25, dtype=float))
    t, v = datasets._read_timestamp_csv(tmp_path / "x.csv", 1, chunk=7)
    assert len(t) == 25 and np.allclose(np.diff(t), 0.25) and v[-1, 0] == 24.0


# ---------------------------------------------------------------- exam
def test_exam_sessions_are_short_marked_and_on_central_time(tmp_path):
    rng = np.random.default_rng(9)
    write_folder(tmp_path / "S1" / "Midterm 1", e4_files(120, START, rng))
    write_folder(tmp_path / "S1" / "Final", e4_files(60, START + 86400, rng))
    write_folder(tmp_path / "notes", {"x.txt": "not a person"})
    recs = datasets.load_exam(tmp_path)
    assert sorted(r.subject for r in recs) == ["S1-Final", "S1-Midterm_1"]
    r = [x for x in recs if x.subject == "S1-Midterm_1"][0]
    assert r.events == [(0.0, r.duration_s, "exam")] and r.segments[0][2] == "exam"
    assert not runner.is_long_wear(r)
    assert r.local_start_s == pytest.approx(loaders.local_seconds(START, -6))  # Nov 14: CST


# ---------------------------------------------------------------- harness scoring
def ev_row(event=None, cmd=()):
    return {"t": 0.0, "condition": None, "level": 0, "scored": True, "commands": list(cmd), "messages": [],
            "two_check": None, "asleep": False, "armed": True, "gate_open": False, "event": event}


def test_only_offers_more_than_an_hour_from_any_marked_event_are_false_alarms():
    """Team 2 14 (Dec 30): inside, near and rejected-event offers are reported, not counted."""
    cfg = Config()
    per_h = int(3600 / cfg.signal.hop_s)
    tap = Command.HAPTIC_TAP.value
    rows = ([ev_row("during", [tap])] + [ev_row("during")] * (per_h - 1)
            + [ev_row("near", [tap])] + [ev_row("near")] * (per_h - 1)
            + [ev_row("rejected", [tap])] + [ev_row("rejected")] * (per_h - 1)
            + [ev_row(None, [tap])] + [ev_row()] * (per_h - 1))
    r = loaders.Recording("X", "p", np.zeros(10), 64.0, np.zeros((10, 3)), 32.0)
    (t4,) = [x for x in runner.t4_t5_false_alarms(r, cfg, {"rows": rows, "mode": runner.LONG_WEAR}) if x["test"] == "T4"]
    assert t4["offers_and_pacer_by_event"] == {"during": 1, "near": 1, "rejected": 1, "far": 1}
    assert t4["gentle_offers"] == 4 and t4["gentle_offers_far"] == 1
    assert t4["waking_far_hours"] == pytest.approx(1.0, abs=0.01)  # only the far hour counts
    assert t4["waking_hours_all"] == pytest.approx(4.0, abs=0.01)
    proof = runner.t4_offer_rate_proof([t4], runner.DEFAULT_LIMITS)
    assert proof["gentle_offers"] == 1 and proof["hours"] == pytest.approx(1.0, abs=0.01)
    assert proof["offers_and_pacer_by_event"] == {"during": 1, "near": 1, "rejected": 1, "far": 1}
    assert proof["false_alarm_min_distance_s"] == 3600.0


def test_event_class_marks_inside_near_rejected_and_far():
    r = loaders.Recording("X", "p", np.zeros(10), 64.0, np.zeros((10, 3)), 32.0)
    r.events = [(10000.0, 11000.0, "confirmed_stress"), (30000.0, 31000.0, "confirmed_calm")]
    assert r.event_class(10500.0, 3600.0) == "during"
    assert r.event_class(13000.0, 3600.0) == "near"
    assert r.event_class(30500.0, 3600.0) == "rejected"
    assert r.event_class(20000.0, 3600.0) is None
    assert r.event_class(15000.0, 3600.0) is None  # 4000 s after the stress event ends


def test_gate_openings_are_counted_per_waking_hour():
    cfg = Config()
    per_h = int(3600 / cfg.signal.hop_s)
    rows = [ev_row() for _ in range(per_h)]
    for i in (10, 11, 12, 100, 200, 201):
        rows[i]["gate_open"] = True
    r = loaders.Recording("X", "p", np.zeros(10), 64.0, np.zeros((10, 3)), 32.0)
    (t4,) = [x for x in runner.t4_t5_false_alarms(r, cfg, {"rows": rows}) if x["test"] == "T4"]
    assert t4["gate_openings"] == 3
    assert t4["gate_openings_per_waking_hour"] == pytest.approx(3.0, abs=0.01)


def proof_rows(hours_by_person):
    return [{"test": "T4", "dataset": "X", "subject": f"p{i}", "hours": h, "waking_armed_hours": h,
             "gentle_offers": 0, "pacer_starts": 0} for i, h in enumerate(hours_by_person)]


def test_proof_needs_ten_people_and_no_one_over_a_fifth_of_the_hours():
    ok = runner.t4_offer_rate_proof(proof_rows([34.0] * 10), runner.DEFAULT_LIMITS)
    assert ok["people"] == 10 and ok["spread_ok"] and ok["enough_hours"] and ok["shows_under_1_per_week"]
    few = runner.t4_offer_rate_proof(proof_rows([40.0] * 9), runner.DEFAULT_LIMITS)
    assert few["enough_hours"] and not few["spread_ok"]
    lopsided = runner.t4_offer_rate_proof(proof_rows([200.0] + [16.0] * 10), runner.DEFAULT_LIMITS)
    assert not lopsided["spread_ok"] and lopsided["largest_share_of_hours"] > 0.5


def test_proof_one_a_day_needs_48_hours():
    p = runner.t4_offer_rate_proof(proof_rows([5.0] * 10), runner.DEFAULT_LIMITS)
    assert p["enough_hours_1_per_day"] and p["shows_under_1_per_day"] and not p["shows_under_1_per_week"]
    q = runner.t4_offer_rate_proof(proof_rows([4.0] * 10), runner.DEFAULT_LIMITS)
    assert not q["enough_hours_1_per_day"] and not q["shows_under_1_per_day"]


# ---------------------------------------------------------------- command line
def test_command_line_loads_a_registered_dataset_with_an_offset(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import run_public_tests as cli
    rng = np.random.default_rng(10)
    write_folder(tmp_path / "P01" / "s", e4_files(60, START, rng))
    (r,) = cli.load_named("adarp", tmp_path, -6.0)
    assert r.local_start_s is not None
    assert {"adarp", "nurse", "big_ideas", "exam"} <= set(loaders.LOADERS)
    with pytest.raises(SystemExit):
        cli.load_named("nope", tmp_path)
