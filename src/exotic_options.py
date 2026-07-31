"""
Monte Carlo pricing of Asian (average price) options.

An Asian call pays max(A - K, 0) at maturity, where A is the average of the
underlying's price over a set of monitoring dates, rather than just its
terminal value. Averaging is common in commodity and FX markets because it
reduces the payoff's sensitivity to a single-day price spike near expiry.

Unlike the European option in option_pricing.py, pricing this payoff requires
simulating the *entire path* of the asset (at each monitoring date), not just
its terminal value, because the payoff depends on the whole trajectory.

Crucially: the arithmetic average of a set of lognormal random variables is
NOT itself lognormal (a sum of lognormals has no simple closed-form
distribution), so there is no Black-Scholes-style formula for the arithmetic
Asian option. This is precisely the situation Monte Carlo is built for --
it prices path-dependent payoffs with no known closed form just as easily as
it prices vanilla ones.

For validation, this module also implements the *geometric* average Asian
option, which does have a closed-form price (Kemna & Vorst, 1990) because the
geometric average of lognormals is itself lognormal. We use the geometric
closed form to sanity-check the simulation engine, then trust the same engine
for the arithmetic case where no such check is possible.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def simulate_gbm_paths(S0: float, r: float, sigma: float, T: float,
                        n_steps: int, n_paths: int,
                        rng: np.random.Generator | None = None) -> np.ndarray:
    """Simulate GBM price paths at n_steps equally spaced monitoring dates.

    Returns
    -------
    Array of shape (n_paths, n_steps + 1): column 0 is S0, columns 1..n_steps
    are the simulated prices at each monitoring date t_1, ..., t_n = T.
    """
    if rng is None:
        rng = np.random.default_rng()

    dt = T / n_steps
    z = rng.standard_normal((n_paths, n_steps))
    log_increments = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_paths = np.log(S0) + np.cumsum(log_increments, axis=1)

    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = S0
    paths[:, 1:] = np.exp(log_paths)
    return paths


def asian_payoffs(paths: np.ndarray, K: float, option_type: str = "call",
                   average_type: str = "arithmetic") -> np.ndarray:
    """Compute Asian option payoffs from simulated paths (undiscounted).

    Averages over the monitoring dates only (excludes the initial S0 at
    column 0), matching standard Asian option conventions.
    """
    monitored = paths[:, 1:]

    if average_type == "arithmetic":
        average = monitored.mean(axis=1)
    elif average_type == "geometric":
        average = np.exp(np.log(monitored).mean(axis=1))
    else:
        raise ValueError(f"average_type must be 'arithmetic' or 'geometric', got {average_type!r}")

    if option_type == "call":
        return np.maximum(average - K, 0.0)
    elif option_type == "put":
        return np.maximum(K - average, 0.0)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


def asian_option_price_mc(S0: float, K: float, T: float, r: float, sigma: float,
                           n_steps: int, n_paths: int, option_type: str = "call",
                           average_type: str = "arithmetic",
                           rng: np.random.Generator | None = None) -> tuple[float, float]:
    """Monte Carlo price of an Asian option, with its standard error."""
    if rng is None:
        rng = np.random.default_rng()

    paths = simulate_gbm_paths(S0, r, sigma, T, n_steps, n_paths, rng=rng)
    payoffs = asian_payoffs(paths, K, option_type=option_type, average_type=average_type)
    discounted = np.exp(-r * T) * payoffs

    price = discounted.mean()
    standard_error = discounted.std(ddof=1) / np.sqrt(n_paths)
    return price, standard_error


def geometric_asian_closed_form(S0: float, K: float, T: float, r: float, sigma: float,
                                 n_steps: int, option_type: str = "call") -> float:
    """Closed-form price of a discretely-monitored geometric average Asian option.

    Kemna & Vorst (1990): the geometric average of lognormal prices is
    itself lognormal, so the payoff can be priced with a Black-Scholes-style
    formula. This is the only Asian variant with an exact closed form, and
    only because the geometric (not arithmetic) average of lognormals stays
    lognormal.

    This version matches the *discrete* monitoring dates used by the
    simulator exactly (n_steps equally spaced observations on [0, T]), rather
    than assuming continuous monitoring, so it validates the simulator
    without introducing its own discretization error. For ln S_t = ln S0 +
    (r - sigma^2/2) t + sigma W_t, the log geometric average
        ln G = ln S0 + (r - sigma^2/2) * t_bar + sigma * (1/n) sum_i W_{t_i}
    is normal with mean mu_G and variance var_G computed below (using
    Cov(W_{t_i}, W_{t_j}) = min(t_i, t_j)); as n_steps -> infinity these
    reduce to the classic continuous-time formula (effective vol sigma/sqrt(3)).
    """
    n = n_steps
    t_bar = T * (n + 1) / (2 * n)
    var_G = sigma**2 * T * (n + 1) * (2 * n + 1) / (6 * n**2)
    v = np.sqrt(var_G)
    mu_G = np.log(S0) + (r - 0.5 * sigma**2) * t_bar

    d1 = (mu_G - np.log(K) + var_G) / v
    d2 = d1 - v
    forward = np.exp(mu_G + 0.5 * var_G)

    if option_type == "call":
        undiscounted = forward * norm.cdf(d1) - K * norm.cdf(d2)
    elif option_type == "put":
        undiscounted = K * norm.cdf(-d2) - forward * norm.cdf(-d1)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")

    return np.exp(-r * T) * undiscounted
