"""
Monte Carlo pricing of European options via geometric Brownian motion (GBM),
validated against the closed-form Black-Scholes formula.

Model: under the risk-neutral measure, the underlying asset price follows

    dS_t = r * S_t * dt + sigma * S_t * dW_t

which has the exact (no discretization error) solution at maturity T:

    S_T = S_0 * exp((r - 0.5 * sigma^2) * T + sigma * sqrt(T) * Z),   Z ~ N(0, 1)

Because we can sample S_T exactly in one step, there's no need to simulate
intermediate path points for a European option -- only the terminal value
matters. Monte Carlo pricing then means:

  1. Draw many independent terminal prices S_T.
  2. Compute the discounted payoff for each: payoff = max(S_T - K, 0) for a
     call, max(K - S_T, 0) for a put.
  3. Average the discounted payoffs. By risk-neutral valuation, this average
     converges to the option's fair price as the number of paths grows.

This module exists to validate the Monte Carlo *method* itself: if the MC
price does not converge to the known Black-Scholes answer as N grows, the
simulation has a bug. Later modules (exotic_options.py) apply the same
machinery to payoffs with no closed-form solution.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def black_scholes_price(S0: float, K: float, T: float, r: float, sigma: float,
                         option_type: str = "call") -> float:
    """Closed-form Black-Scholes price for a European call or put.

    Parameters
    ----------
    S0 : spot price of the underlying.
    K : strike price.
    T : time to maturity in years.
    r : risk-free interest rate (annualized, continuously compounded).
    sigma : volatility of the underlying (annualized).
    option_type : "call" or "put".
    """
    if T <= 0:
        intrinsic = max(S0 - K, 0.0) if option_type == "call" else max(K - S0, 0.0)
        return intrinsic

    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == "put":
        return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


def simulate_terminal_prices(S0: float, r: float, sigma: float, T: float,
                              n_paths: int,
                              rng: np.random.Generator | None = None) -> np.ndarray:
    """Simulate terminal asset prices S_T under risk-neutral GBM.

    Uses the exact lognormal solution, so a single random draw per path is
    sufficient -- no time-stepping/discretization is needed for a European
    (path-independent) payoff.
    """
    if rng is None:
        rng = np.random.default_rng()

    z = rng.standard_normal(n_paths)
    drift = (r - 0.5 * sigma**2) * T
    diffusion = sigma * np.sqrt(T) * z
    return S0 * np.exp(drift + diffusion)


def mc_option_price(S0: float, K: float, T: float, r: float, sigma: float,
                     n_paths: int, option_type: str = "call",
                     rng: np.random.Generator | None = None) -> tuple[float, float]:
    """Monte Carlo price of a European option, with its standard error.

    Returns
    -------
    (price, standard_error) : the discounted mean payoff and the standard
    error of that mean (sample std of discounted payoffs / sqrt(n_paths)).
    """
    if rng is None:
        rng = np.random.default_rng()

    s_T = simulate_terminal_prices(S0, r, sigma, T, n_paths, rng=rng)

    if option_type == "call":
        payoffs = np.maximum(s_T - K, 0.0)
    elif option_type == "put":
        payoffs = np.maximum(K - s_T, 0.0)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")

    discounted = np.exp(-r * T) * payoffs
    price = discounted.mean()
    standard_error = discounted.std(ddof=1) / np.sqrt(n_paths)
    return price, standard_error


def convergence_series(S0: float, K: float, T: float, r: float, sigma: float,
                        max_paths: int, option_type: str = "call",
                        n_points: int = 40,
                        rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Track the running MC price estimate as sample size grows to max_paths.

    Simulates max_paths terminal prices once, then reports the cumulative
    mean discounted payoff at n_points log-spaced checkpoints -- showing a
    single simulation's trajectory converging toward the Black-Scholes price.

    Returns
    -------
    (sample_sizes, running_prices) as parallel arrays.
    """
    if rng is None:
        rng = np.random.default_rng()

    s_T = simulate_terminal_prices(S0, r, sigma, T, max_paths, rng=rng)

    if option_type == "call":
        payoffs = np.maximum(s_T - K, 0.0)
    elif option_type == "put":
        payoffs = np.maximum(K - s_T, 0.0)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")

    discounted = np.exp(-r * T) * payoffs
    cumulative_sum = np.cumsum(discounted)

    sample_sizes = np.unique(
        np.logspace(1, np.log10(max_paths), num=n_points).astype(int)
    )
    running_prices = cumulative_sum[sample_sizes - 1] / sample_sizes

    return sample_sizes, running_prices
