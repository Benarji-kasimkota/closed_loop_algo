"""Signal grade per 10 s window (Team 2 sensing doc, section 12). Synthetic raw signals."""

from closed_loop.config import Config
from closed_loop.features import extract
from closed_loop.records import MotionClass
from synthetic import raw_window

CFG = Config()


def test_clean_still_window_is_good_and_gives_hrv():
    f = extract(raw_window(60.0, hr=65, seed=1), CFG)
    assert f.signal_grade == "good" and len(f.grades) == 6
    assert f.hrv_ok and f.ln_rmssd is not None


def test_trembling_is_marked_but_not_rejected_alone():
    f = extract(raw_window(60.0, hr=90, motion="tremor", seed=2), CFG)
    assert f.trembling
    assert f.hr_ok and f.hr is not None and abs(f.hr - 90) < 8
    assert f.signal_grade in ("good", "fair")


def test_pulse_locked_to_arm_swing_is_poor_and_unknown():
    f = extract(raw_window(60.0, hr=95, motion="arm_swing", seed=3), CFG)
    assert f.motion != MotionClass.STILL
    assert f.signal_grade == "poor" or f.rhythm_locked
    assert not f.hrv_ok and f.ln_rmssd is None


def test_running_window_never_reads_good():
    f = extract(raw_window(60.0, hr=150, motion="run", seed=4), CFG)
    assert f.signal_grade != "good"
    assert not f.hrv_ok
