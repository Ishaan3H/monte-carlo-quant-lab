"""
Monte Carlo estimation of pi.

The idea: throw random darts at the unit square [-1, 1] x [-1, 1] and count
how many land inside the inscribed unit circle. The ratio of hits to total
throws approximates the ratio of the circle's area to the square's area:

    area(circle) / area(square) = pi * r^2 / (2r)^2 = pi / 4

so pi ~= 4 * (points inside circle) / (total points).

This is the simplest possible demonstration of Monte Carlo simulation and of
the law of large numbers: the estimate's error shrinks roughly as 1/sqrt(N),
regardless of the dimensionality of the problem being sampled.
"""

from __future__ import annotations

import numpy as np


def estimate_pi(n_samples: int, rng: np.random.Generator | None = None) -> float:
    """Estimate pi using n_samples uniform random points in [-1, 1]^2.

    Parameters
    ----------
    n_samples : number of random (x, y) points to draw.
    rng : optional numpy Generator for reproducibility.

    Returns
    -------
    Estimated value of pi.
    """
    if rng is None:
        rng = np.random.default_rng()

    x = rng.uniform(-1.0, 1.0, size=n_samples)
    y = rng.uniform(-1.0, 1.0, size=n_samples)
    inside = (x**2 + y**2) <= 1.0
    return 4.0 * np.count_nonzero(inside) / n_samples


def convergence_series(max_samples: int, n_points: int = 50,
                        rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Track the running pi estimate as sample size grows from small to max_samples.

    Draws max_samples points once, then reports the cumulative estimate at
    n_points log-spaced checkpoints. This shows a single simulation's
    trajectory converging, rather than independent estimates at each size.

    Returns
    -------
    (sample_sizes, running_estimates) as parallel arrays.
    """
    if rng is None:
        rng = np.random.default_rng()

    x = rng.uniform(-1.0, 1.0, size=max_samples)
    y = rng.uniform(-1.0, 1.0, size=max_samples)
    inside = ((x**2 + y**2) <= 1.0).astype(np.float64)

    cumulative_hits = np.cumsum(inside)
    sample_sizes = np.unique(
        np.logspace(1, np.log10(max_samples), num=n_points).astype(int)
    )
    running_estimates = 4.0 * cumulative_hits[sample_sizes - 1] / sample_sizes

    return sample_sizes, running_estimates
