"""Team 2 sensing 17.3 (Jan 2): the double wrist twist that answers "are you there?"."""
import numpy as np

from closed_loop.dsp import motion

FS = 50.0


def roll_path(segments):
    """Accelerometer from a roll path: segments of (seconds, end angle), linear between."""
    ang = [0.0]
    for dur, end in segments:
        n = max(int(round(dur * FS)), 1)
        ang += list(np.linspace(ang[-1], end, n + 1)[1:])
    th = np.radians(np.asarray(ang))
    return np.column_stack([np.zeros_like(th), np.sin(th), np.cos(th)])


def check(acc, **kw):
    return motion.twist_check(acc, FS, **kw)


def test_a_deliberate_double_twist_counts():
    end, tremor = check(roll_path([(1.5, 0), (0.4, 80), (0.2, 80), (0.4, 0), (1.5, 0)]))
    assert end is not None and not tremor
    assert 2.4 < end < 3.0


def test_three_and_four_turns_count_five_do_not():
    three = [(1.5, 0), (0.4, 80), (0.4, 0), (0.4, 80), (1.5, 80)]
    four = [(1.5, 0), (0.35, 80), (0.35, 0), (0.35, 80), (0.35, 0), (1.5, 0)]
    five = [(1.5, 0), (0.3, 80), (0.3, 0), (0.3, 80), (0.3, 0), (0.3, 80), (1.5, 80)]
    assert check(roll_path(three))[0] is not None
    assert check(roll_path(four))[0] is not None
    # five turns: a 2-to-4-turn stretch inside it never has a steady wrist on both sides
    assert check(roll_path(five))[0] is None


def test_needs_a_steady_wrist_before_and_after():
    moving_before = [(0.3, 0), (0.3, 30), (0.3, -20), (0.3, 20), (0.4, 80), (0.4, 0), (1.5, 0)]
    moving_after = [(1.5, 0), (0.4, 80), (0.4, 0), (0.3, 25), (0.3, -20), (0.3, 20), (0.3, 0)]
    assert check(roll_path(moving_before))[0] is None
    assert check(roll_path(moving_after))[0] is None
    assert check(roll_path([(0.2, 0), (0.4, 80), (0.4, 0), (1.5, 0)]))[0] is None  # no second before


def test_small_short_single_or_slow_turns_do_not_count():
    assert check(roll_path([(1.5, 0), (0.4, 40), (0.4, 0), (1.5, 0)]))[0] is None   # under 60 degrees
    assert check(roll_path([(1.5, 0), (0.5, 80), (1.5, 80)]))[0] is None            # one turn
    assert check(roll_path([(1.5, 0), (2.0, 80), (2.0, 0), (1.5, 0)]))[0] is None   # over 3 s
    assert check(roll_path([(1.5, 0), (0.06, 80), (0.06, 0), (1.5, 0)]))[0] is None # jerks under 0.1 s


def test_fast_steady_repeats_are_tremor_and_never_count():
    segs = [(1.5, 0)]
    for _ in range(8):  # 4 repeats a second, 80 degrees
        segs += [(0.125, 80), (0.125, 0)]
    segs += [(1.5, 0)]
    end, tremor = check(roll_path(segs))
    assert end is None and tremor


def test_severe_tremor_of_half_a_degree_is_not_a_turn_at_all():
    t = np.arange(0, 6, 1 / FS)
    th = np.radians(0.4 * np.sin(2 * np.pi * 5 * t))
    acc = np.column_stack([np.zeros_like(th), np.sin(th), np.cos(th)])
    assert check(acc) == (None, False)


def test_settings_change_the_rule():
    two_slow = roll_path([(1.5, 0), (2.0, 80), (2.0, 0), (1.5, 0)])
    assert check(two_slow)[0] is None
    assert check(two_slow, within_s=4.0)[0] is not None
    assert check(roll_path([(1.5, 0), (0.4, 50), (0.4, 0), (1.5, 0)]), min_deg=45.0)[0] is not None
