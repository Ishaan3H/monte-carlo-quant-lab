import pytest

wp = pytest.importorskip("warp")

from src.exotic_options import geometric_asian_closed_form
from src.option_pricing import black_scholes_price
from src.warp_pricing import (
    asian_option_price_warp,
    mc_option_price_warp,
    mc_price_antithetic_warp,
)

S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
N_STEPS = 50


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_european_matches_black_scholes(option_type):
    exact = black_scholes_price(S0, K, T, r, sigma, option_type)
    price, se = mc_option_price_warp(S0, K, T, r, sigma, n_paths=400_000,
                                     option_type=option_type, seed=11)
    assert abs(price - exact) < 4 * se


def test_same_seed_gives_same_price():
    a = mc_option_price_warp(S0, K, T, r, sigma, n_paths=50_000, seed=3)
    b = mc_option_price_warp(S0, K, T, r, sigma, n_paths=50_000, seed=3)
    c = mc_option_price_warp(S0, K, T, r, sigma, n_paths=50_000, seed=4)
    assert a == b
    assert a != c


def test_antithetic_matches_black_scholes_with_smaller_error():
    exact = black_scholes_price(S0, K, T, r, sigma, "call")
    plain_price, plain_se = mc_option_price_warp(S0, K, T, r, sigma, n_paths=200_000, seed=5)
    anti_price, anti_se = mc_price_antithetic_warp(S0, K, T, r, sigma, n_paths=200_000, seed=5)
    assert abs(anti_price - exact) < 4 * anti_se
    assert anti_se < plain_se


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_geometric_asian_matches_closed_form(option_type):
    exact = geometric_asian_closed_form(S0, K, T, r, sigma, n_steps=N_STEPS,
                                        option_type=option_type)
    price, se = asian_option_price_warp(S0, K, T, r, sigma, n_steps=N_STEPS,
                                        n_paths=200_000, option_type=option_type,
                                        average_type="geometric", seed=21)
    assert abs(price - exact) < 4 * se


def test_arithmetic_asian_call_is_at_least_geometric():
    # Pathwise AM >= GM, and the same seed gives the same paths.
    arith, _ = asian_option_price_warp(S0, K, T, r, sigma, N_STEPS, 100_000,
                                       average_type="arithmetic", seed=8)
    geo, _ = asian_option_price_warp(S0, K, T, r, sigma, N_STEPS, 100_000,
                                     average_type="geometric", seed=8)
    assert arith >= geo


def test_bad_arguments_raise():
    with pytest.raises(ValueError):
        mc_option_price_warp(S0, K, T, r, sigma, 10, option_type="straddle")
    with pytest.raises(ValueError):
        asian_option_price_warp(S0, K, T, r, sigma, N_STEPS, 10, average_type="harmonic")
