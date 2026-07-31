import numpy as np

from src.pi_estimator import estimate_pi, convergence_series


def test_estimate_pi_converges_within_tolerance():
    rng = np.random.default_rng(42)
    estimate = estimate_pi(200_000, rng=rng)
    assert abs(estimate - np.pi) < 0.02


def test_estimate_pi_bounds():
    rng = np.random.default_rng(0)
    estimate = estimate_pi(1_000, rng=rng)
    assert 0.0 <= estimate <= 4.0


def test_convergence_series_shape_and_monotone_sample_sizes():
    rng = np.random.default_rng(1)
    sizes, estimates = convergence_series(50_000, n_points=20, rng=rng)
    assert len(sizes) == len(estimates)
    assert np.all(np.diff(sizes) > 0)
    assert sizes[-1] <= 50_000


def test_convergence_series_final_estimate_reasonable():
    rng = np.random.default_rng(7)
    sizes, estimates = convergence_series(300_000, n_points=30, rng=rng)
    assert abs(estimates[-1] - np.pi) < 0.03
