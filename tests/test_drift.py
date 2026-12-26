import numpy as np

from closed_loop.drift import kernel_landmarks_test


def test_same_distribution_is_not_flagged():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (80, 3))
    Y = rng.normal(0, 1, (60, 3))
    assert kernel_landmarks_test(X, Y, n_permutations=100).p_value > 0.05


def test_shifted_week_is_flagged():
    rng = np.random.default_rng(1)
    X = rng.normal([66, 3.8, 2.0], [2, 0.12, 0.15], (80, 3))
    Y = rng.normal([74, 3.5, 2.0], [2, 0.12, 0.15], (60, 3))  # resting HR up 8 bpm, HRV down
    assert kernel_landmarks_test(X, Y, n_permutations=100).p_value < 0.05
