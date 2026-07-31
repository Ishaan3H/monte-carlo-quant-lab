import numpy as np

from src.exotic_options import (
    simulate_gbm_paths,
    asian_payoffs,
    asian_option_price_mc,
    geometric_asian_closed_form,
)
from src.option_pricing import black_scholes_price

S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
N_STEPS = 50


def test_geometric_asian_mc_matches_closed_form_within_1_percent():
    rng = np.random.default_rng(42)
    closed_form = geometric_asian_closed_form(S0, K, T, r, sigma, n_steps=N_STEPS, option_type="call")
    mc_price, se = asian_option_price_mc(S0, K, T, r, sigma, n_steps=N_STEPS,
                                          n_paths=100_000, option_type="call",
                                          average_type="geometric", rng=rng)
    assert abs(mc_price - closed_form) / closed_form < 0.01


def test_geometric_asian_put_mc_matches_closed_form_within_1_percent():
    rng = np.random.default_rng(7)
    closed_form = geometric_asian_closed_form(S0, K, T, r, sigma, n_steps=N_STEPS, option_type="put")
    mc_price, se = asian_option_price_mc(S0, K, T, r, sigma, n_steps=N_STEPS,
                                          n_paths=100_000, option_type="put",
                                          average_type="geometric", rng=rng)
    assert abs(mc_price - closed_form) / closed_form < 0.01


def test_arithmetic_payoff_never_below_geometric_payoff_per_path():
    # AM-GM inequality: the arithmetic mean of positive numbers is always >=
    # their geometric mean, so on every single simulated path (not just on
    # average) the arithmetic call payoff must be >= the geometric call
    # payoff. This holds path-by-path, so it's an exact check, not statistical.
    rng = np.random.default_rng(1)
    paths = simulate_gbm_paths(S0, r, sigma, T, N_STEPS, n_paths=5_000, rng=rng)
    arithmetic_payoffs = asian_payoffs(paths, K, option_type="call", average_type="arithmetic")
    geometric_payoffs = asian_payoffs(paths, K, option_type="call", average_type="geometric")
    assert np.all(arithmetic_payoffs >= geometric_payoffs - 1e-10)


def test_arithmetic_asian_call_cheaper_than_vanilla_european_call():
    # Averaging reduces variance relative to the terminal price alone, so an
    # arithmetic Asian call should be worth less than a vanilla European call
    # with the same strike/maturity. Allow generous slack for MC noise.
    rng = np.random.default_rng(2)
    european_price = black_scholes_price(S0, K, T, r, sigma, option_type="call")
    asian_price, se = asian_option_price_mc(S0, K, T, r, sigma, n_steps=N_STEPS,
                                             n_paths=100_000, option_type="call",
                                             average_type="arithmetic", rng=rng)
    assert asian_price < european_price


def test_asian_price_is_positive_and_finite():
    rng = np.random.default_rng(3)
    price, se = asian_option_price_mc(S0, K, T, r, sigma, n_steps=N_STEPS,
                                       n_paths=10_000, option_type="call",
                                       average_type="arithmetic", rng=rng)
    assert np.isfinite(price)
    assert price > 0


def test_invalid_average_type_raises():
    rng = np.random.default_rng(4)
    paths = simulate_gbm_paths(S0, r, sigma, T, N_STEPS, n_paths=100, rng=rng)
    try:
        asian_payoffs(paths, K, option_type="call", average_type="harmonic")
        assert False, "expected ValueError"
    except ValueError:
        pass
