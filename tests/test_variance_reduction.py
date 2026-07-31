import numpy as np

from src.variance_reduction import mc_price_plain, mc_price_antithetic, compare_at_equal_budget
from src.option_pricing import black_scholes_price

S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2


def test_antithetic_converges_to_black_scholes_within_1_percent():
    rng = np.random.default_rng(42)
    bs_price = black_scholes_price(S0, K, T, r, sigma, option_type="call")
    price, se = mc_price_antithetic(S0, K, T, r, sigma, n_paths=100_000,
                                     option_type="call", rng=rng)
    assert abs(price - bs_price) / bs_price < 0.01


def test_antithetic_has_lower_standard_error_than_plain_at_equal_budget():
    # The core claim of this module: at the SAME total path budget, antithetic
    # variates should produce a smaller standard error than plain MC, because
    # the payoff is a monotonic function of the underlying and the paired
    # draws (Z, -Z) induce negative correlation between the paired payoffs.
    rng = np.random.default_rng(1)
    result = compare_at_equal_budget(S0, K, T, r, sigma, n_paths=200_000,
                                      option_type="call", rng=rng)
    assert result["antithetic_se"] < result["plain_se"]
    assert result["variance_reduction_factor"] > 1.0


def test_variance_reduction_holds_for_put_as_well():
    rng = np.random.default_rng(2)
    result = compare_at_equal_budget(S0, K, T, r, sigma, n_paths=200_000,
                                      option_type="put", rng=rng)
    assert result["antithetic_se"] < result["plain_se"]


def test_variance_reduction_consistent_across_multiple_seeds():
    # Guard against the previous test passing by luck of one seed: check the
    # effect holds across several independent runs.
    factors = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        result = compare_at_equal_budget(S0, K, T, r, sigma, n_paths=100_000,
                                          option_type="call", rng=rng)
        factors.append(result["variance_reduction_factor"])
    assert np.mean(factors) > 1.0
    assert sum(f > 1.0 for f in factors) >= 4


def test_plain_and_antithetic_both_within_ci_of_black_scholes():
    rng = np.random.default_rng(3)
    bs_price = black_scholes_price(S0, K, T, r, sigma, option_type="call")
    plain_price, plain_se = mc_price_plain(S0, K, T, r, sigma, n_paths=200_000,
                                            option_type="call", rng=rng)
    anti_price, anti_se = mc_price_antithetic(S0, K, T, r, sigma, n_paths=200_000,
                                               option_type="call", rng=rng)
    assert abs(plain_price - bs_price) < 4 * plain_se
    assert abs(anti_price - bs_price) < 4 * anti_se
