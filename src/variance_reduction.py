"""
Antithetic variates: a variance reduction technique for Monte Carlo.

Plain Monte Carlo draws N independent standard normals Z_1, ..., Z_N and
averages the resulting payoffs. Antithetic variates instead draw N/2
independent normals Z_1, ..., Z_{N/2} and pair each with its negation -Z_i,
using both to build a path. Since the terminal GBM price is a monotonic
(increasing) function of Z, and a call/put payoff is a monotonic function of
the terminal price, the payoff from +Z_i and the payoff from -Z_i are
negatively correlated. Averaging each such pair before it enters the overall
mean cancels out some of that sampling noise "for free" -- for the same total
number of simulated paths (N), the resulting estimator has lower variance
than plain Monte Carlo.

This module reuses the same GBM/Black-Scholes setup as option_pricing.py so
the only difference between the two estimators is how the random draws are
organized, isolating the effect of the variance reduction technique itself.
"""

from __future__ import annotations

import numpy as np


def _payoff(s_T: np.ndarray, K: float, option_type: str) -> np.ndarray:
    if option_type == "call":
        return np.maximum(s_T - K, 0.0)
    elif option_type == "put":
        return np.maximum(K - s_T, 0.0)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


def mc_price_plain(S0: float, K: float, T: float, r: float, sigma: float,
                    n_paths: int, option_type: str = "call",
                    rng: np.random.Generator | None = None) -> tuple[float, float]:
    """Standard (non-variance-reduced) Monte Carlo European option price."""
    if rng is None:
        rng = np.random.default_rng()

    z = rng.standard_normal(n_paths)
    s_T = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)
    discounted = np.exp(-r * T) * _payoff(s_T, K, option_type)

    price = discounted.mean()
    standard_error = discounted.std(ddof=1) / np.sqrt(n_paths)
    return price, standard_error


def mc_price_antithetic(S0: float, K: float, T: float, r: float, sigma: float,
                         n_paths: int, option_type: str = "call",
                         rng: np.random.Generator | None = None) -> tuple[float, float]:
    """Antithetic-variate Monte Carlo European option price.

    Uses n_paths total simulated GBM paths, organized as n_paths // 2
    antithetic pairs (Z, -Z), so it is directly comparable to
    mc_price_plain at the same total simulation budget. Each pair's averaged
    payoff is treated as a single sample when computing the standard error,
    since the two payoffs within a pair are correlated, not independent.
    """
    if rng is None:
        rng = np.random.default_rng()

    n_pairs = n_paths // 2
    z = rng.standard_normal(n_pairs)

    drift = (r - 0.5 * sigma**2) * T
    diffusion = sigma * np.sqrt(T)

    s_T_plus = S0 * np.exp(drift + diffusion * z)
    s_T_minus = S0 * np.exp(drift - diffusion * z)

    payoff_plus = _payoff(s_T_plus, K, option_type)
    payoff_minus = _payoff(s_T_minus, K, option_type)
    pair_average = 0.5 * (payoff_plus + payoff_minus)

    discounted_pairs = np.exp(-r * T) * pair_average
    price = discounted_pairs.mean()
    standard_error = discounted_pairs.std(ddof=1) / np.sqrt(n_pairs)
    return price, standard_error


def compare_at_equal_budget(S0: float, K: float, T: float, r: float, sigma: float,
                             n_paths: int, option_type: str = "call",
                             rng: np.random.Generator | None = None) -> dict:
    """Run both estimators at the same total simulated-path budget and compare.

    Returns a dict with each estimator's price and standard error, plus the
    variance reduction factor (plain_se / antithetic_se)^2, which is the
    factor by which antithetic variates cuts the number of paths needed to
    reach the same precision as plain Monte Carlo.
    """
    if rng is None:
        rng = np.random.default_rng()

    plain_price, plain_se = mc_price_plain(S0, K, T, r, sigma, n_paths,
                                            option_type=option_type, rng=rng)
    anti_price, anti_se = mc_price_antithetic(S0, K, T, r, sigma, n_paths,
                                               option_type=option_type, rng=rng)

    variance_reduction_factor = (plain_se / anti_se) ** 2 if anti_se > 0 else np.inf

    return {
        "n_paths": n_paths,
        "plain_price": plain_price,
        "plain_se": plain_se,
        "antithetic_price": anti_price,
        "antithetic_se": anti_se,
        "variance_reduction_factor": variance_reduction_factor,
    }
