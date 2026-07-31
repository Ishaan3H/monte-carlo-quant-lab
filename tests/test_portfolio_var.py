import numpy as np

from src.portfolio_var import (
    build_covariance_matrix,
    simulate_correlated_returns,
    portfolio_pnl,
    value_at_risk,
    conditional_var,
    analytic_normal_var,
    analytic_normal_cvar,
)

VOLS = np.array([0.20, 0.25, 0.15, 0.30]) / np.sqrt(252)  # daily vols from annualized
MU = np.array([0.08, 0.10, 0.06, 0.12]) / 252              # daily mean returns
CORR = np.array([
    [1.00, 0.50, 0.30, 0.20],
    [0.50, 1.00, 0.40, 0.30],
    [0.30, 0.40, 1.00, 0.25],
    [0.20, 0.30, 0.25, 1.00],
])
WEIGHTS = np.array([0.30, 0.30, 0.20, 0.20])
PORTFOLIO_VALUE = 1_000_000.0


def test_covariance_matrix_diagonal_is_variance():
    cov = build_covariance_matrix(VOLS, CORR)
    np.testing.assert_allclose(np.diag(cov), VOLS**2, rtol=1e-10)


def test_simulated_returns_empirical_covariance_matches_target():
    cov = build_covariance_matrix(VOLS, CORR)
    rng = np.random.default_rng(42)
    returns = simulate_correlated_returns(MU, cov, n_scenarios=2_000_000, rng=rng)
    empirical_cov = np.cov(returns, rowvar=False)
    # Cholesky-induced correlation should recover the target covariance
    # structure closely; tolerance sized to ~5x the theoretical sampling
    # noise of a covariance estimate at this sample size.
    np.testing.assert_allclose(empirical_cov, cov, atol=2e-6)


def test_simulated_returns_empirical_mean_matches_target():
    cov = build_covariance_matrix(VOLS, CORR)
    rng = np.random.default_rng(1)
    returns = simulate_correlated_returns(MU, cov, n_scenarios=2_000_000, rng=rng)
    # Tolerance sized to ~5x the theoretical standard error of the sample
    # mean (vol / sqrt(n)) for the largest-volatility asset.
    np.testing.assert_allclose(returns.mean(axis=0), MU, atol=7e-5)


def test_mc_var_matches_analytic_normal_var_within_tolerance():
    cov = build_covariance_matrix(VOLS, CORR)
    rng = np.random.default_rng(7)
    returns = simulate_correlated_returns(MU, cov, n_scenarios=1_000_000, rng=rng)
    pnl = portfolio_pnl(returns, WEIGHTS, PORTFOLIO_VALUE)

    for confidence in (0.95, 0.99):
        mc_var = value_at_risk(pnl, confidence=confidence)
        analytic_var = analytic_normal_var(MU, cov, WEIGHTS, PORTFOLIO_VALUE, confidence=confidence)
        assert abs(mc_var - analytic_var) / analytic_var < 0.02


def test_mc_cvar_matches_analytic_normal_cvar_within_tolerance():
    cov = build_covariance_matrix(VOLS, CORR)
    rng = np.random.default_rng(11)
    returns = simulate_correlated_returns(MU, cov, n_scenarios=1_000_000, rng=rng)
    pnl = portfolio_pnl(returns, WEIGHTS, PORTFOLIO_VALUE)

    for confidence in (0.95, 0.99):
        mc_cvar = conditional_var(pnl, confidence=confidence)
        analytic_cvar = analytic_normal_cvar(MU, cov, WEIGHTS, PORTFOLIO_VALUE, confidence=confidence)
        assert abs(mc_cvar - analytic_cvar) / analytic_cvar < 0.03


def test_cvar_is_never_less_than_var():
    # CVaR is the average of losses at least as large as VaR, so it must be
    # >= VaR by construction, for any distribution.
    cov = build_covariance_matrix(VOLS, CORR)
    rng = np.random.default_rng(13)
    returns = simulate_correlated_returns(MU, cov, n_scenarios=100_000, rng=rng)
    pnl = portfolio_pnl(returns, WEIGHTS, PORTFOLIO_VALUE)

    for confidence in (0.95, 0.99):
        var = value_at_risk(pnl, confidence=confidence)
        cvar = conditional_var(pnl, confidence=confidence)
        assert cvar >= var


def test_99_percent_var_exceeds_95_percent_var():
    cov = build_covariance_matrix(VOLS, CORR)
    rng = np.random.default_rng(21)
    returns = simulate_correlated_returns(MU, cov, n_scenarios=100_000, rng=rng)
    pnl = portfolio_pnl(returns, WEIGHTS, PORTFOLIO_VALUE)

    var_95 = value_at_risk(pnl, confidence=0.95)
    var_99 = value_at_risk(pnl, confidence=0.99)
    assert var_99 > var_95
