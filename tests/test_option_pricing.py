import numpy as np

from src.option_pricing import black_scholes_price, mc_option_price, convergence_series

S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2


def test_black_scholes_call_known_value():
    # Standard textbook case, checked against widely-published references.
    price = black_scholes_price(S0, K, T, r, sigma, option_type="call")
    assert abs(price - 10.4506) < 0.01


def test_black_scholes_put_call_parity():
    call = black_scholes_price(S0, K, T, r, sigma, option_type="call")
    put = black_scholes_price(S0, K, T, r, sigma, option_type="put")
    # Put-call parity: C - P = S0 - K * exp(-rT)
    lhs = call - put
    rhs = S0 - K * np.exp(-r * T)
    assert abs(lhs - rhs) < 1e-8


def test_mc_call_converges_to_black_scholes_within_1_percent():
    rng = np.random.default_rng(42)
    bs_price = black_scholes_price(S0, K, T, r, sigma, option_type="call")
    mc_price, se = mc_option_price(S0, K, T, r, sigma, n_paths=100_000,
                                    option_type="call", rng=rng)
    assert abs(mc_price - bs_price) / bs_price < 0.01


def test_mc_put_converges_to_black_scholes_within_1_percent():
    rng = np.random.default_rng(7)
    bs_price = black_scholes_price(S0, K, T, r, sigma, option_type="put")
    mc_price, se = mc_option_price(S0, K, T, r, sigma, n_paths=100_000,
                                    option_type="put", rng=rng)
    assert abs(mc_price - bs_price) / bs_price < 0.01


def test_mc_price_within_confidence_interval_of_black_scholes():
    rng = np.random.default_rng(123)
    bs_price = black_scholes_price(S0, K, T, r, sigma, option_type="call")
    mc_price, se = mc_option_price(S0, K, T, r, sigma, n_paths=200_000,
                                    option_type="call", rng=rng)
    # 4-standard-error band should comfortably contain the true price.
    assert abs(mc_price - bs_price) < 4 * se


def test_invalid_option_type_raises():
    try:
        black_scholes_price(S0, K, T, r, sigma, option_type="banana")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_convergence_series_approaches_black_scholes():
    rng = np.random.default_rng(99)
    bs_price = black_scholes_price(S0, K, T, r, sigma, option_type="call")
    sizes, prices = convergence_series(S0, K, T, r, sigma, max_paths=300_000,
                                        option_type="call", n_points=30, rng=rng)
    assert len(sizes) == len(prices)
    # last (largest-N) estimate should be closer to BS than the first
    assert abs(prices[-1] - bs_price) < abs(prices[0] - bs_price)
    assert abs(prices[-1] - bs_price) / bs_price < 0.02
