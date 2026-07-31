"""
Monte Carlo Value-at-Risk (VaR) and Conditional VaR (CVaR / Expected Shortfall)
for a small multi-asset portfolio with correlated returns.

Real assets don't move independently -- a portfolio's risk depends heavily on
how its holdings co-move. To simulate that, we need correlated random draws,
not independent ones. Given a covariance matrix Sigma, its Cholesky
decomposition Sigma = L @ L.T gives a lower-triangular matrix L that turns
independent standard normal shocks Z into correlated shocks with exactly the
target covariance:

    X = mu + L @ Z   =>   Cov(X) = L @ Cov(Z) @ L.T = L @ I @ L.T = Sigma

Each simulated scenario is a joint draw of all assets' returns for one
horizon (e.g. one trading day). Weighting and summing gives one portfolio
return per scenario; running many scenarios builds up an empirical portfolio
P&L distribution. From that distribution:

  - VaR_alpha: the loss that will not be exceeded with probability alpha
    (e.g. 95% VaR is the 95th percentile of the loss distribution).
  - CVaR_alpha (a.k.a. Expected Shortfall): the average loss *given* that
    the loss exceeds VaR_alpha -- it answers "how bad is bad", which VaR
    alone does not.

Because our return model is a multivariate normal (not GBM-compounded), the
portfolio return is itself exactly normal (a linear combination of jointly
normal variables is normal), which gives us a closed-form VaR/CVaR to
validate the simulation against -- the same validate-before-trusting
principle used for the option pricers elsewhere in this project.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def build_covariance_matrix(volatilities: np.ndarray, correlation_matrix: np.ndarray) -> np.ndarray:
    """Combine per-asset volatilities and a correlation matrix into a covariance matrix.

    Cov_ij = vol_i * vol_j * corr_ij
    """
    vols = np.asarray(volatilities, dtype=np.float64)
    corr = np.asarray(correlation_matrix, dtype=np.float64)
    D = np.diag(vols)
    return D @ corr @ D


def simulate_correlated_returns(mean_returns: np.ndarray, cov_matrix: np.ndarray,
                                 n_scenarios: int,
                                 rng: np.random.Generator | None = None) -> np.ndarray:
    """Simulate correlated asset returns via Cholesky decomposition.

    Returns
    -------
    Array of shape (n_scenarios, n_assets).
    """
    if rng is None:
        rng = np.random.default_rng()

    mean_returns = np.asarray(mean_returns, dtype=np.float64)
    n_assets = len(mean_returns)

    L = np.linalg.cholesky(cov_matrix)
    z = rng.standard_normal((n_scenarios, n_assets))
    return mean_returns + z @ L.T


def portfolio_pnl(returns: np.ndarray, weights: np.ndarray, portfolio_value: float) -> np.ndarray:
    """Convert per-asset return scenarios into portfolio P&L scenarios.

    weights are fractions of portfolio_value allocated to each asset
    (assumed to sum to 1).
    """
    weights = np.asarray(weights, dtype=np.float64)
    portfolio_returns = returns @ weights
    return portfolio_value * portfolio_returns


def value_at_risk(pnl: np.ndarray, confidence: float = 0.95) -> float:
    """Historical/Monte Carlo VaR: the loss not exceeded with `confidence` probability.

    Returned as a positive number representing a loss.
    """
    losses = -pnl
    return float(np.quantile(losses, confidence))


def conditional_var(pnl: np.ndarray, confidence: float = 0.95) -> float:
    """Conditional VaR (Expected Shortfall): mean loss given loss >= VaR.

    Returned as a positive number representing a loss.
    """
    losses = -pnl
    var = np.quantile(losses, confidence)
    tail_losses = losses[losses >= var]
    return float(tail_losses.mean())


def analytic_normal_var(mean_returns: np.ndarray, cov_matrix: np.ndarray,
                         weights: np.ndarray, portfolio_value: float,
                         confidence: float = 0.95) -> float:
    """Closed-form VaR, exact because a linear combination of jointly normal
    asset returns is itself normal: portfolio_return ~ N(w.mu, w' Cov w).

    Used to validate the Monte Carlo simulation, the same way
    black_scholes_price validates the option-pricing simulation.
    """
    weights = np.asarray(weights, dtype=np.float64)
    mean_portfolio_return = weights @ np.asarray(mean_returns, dtype=np.float64)
    std_portfolio_return = np.sqrt(weights @ cov_matrix @ weights)

    mean_loss = -portfolio_value * mean_portfolio_return
    std_loss = portfolio_value * std_portfolio_return
    z = norm.ppf(confidence)
    return mean_loss + std_loss * z


def analytic_normal_cvar(mean_returns: np.ndarray, cov_matrix: np.ndarray,
                          weights: np.ndarray, portfolio_value: float,
                          confidence: float = 0.95) -> float:
    """Closed-form CVaR / Expected Shortfall for a normal loss distribution:

        ES_alpha = mean_loss + std_loss * phi(z_alpha) / (1 - alpha)

    where phi is the standard normal PDF and z_alpha = Phi^-1(alpha).
    """
    weights = np.asarray(weights, dtype=np.float64)
    mean_portfolio_return = weights @ np.asarray(mean_returns, dtype=np.float64)
    std_portfolio_return = np.sqrt(weights @ cov_matrix @ weights)

    mean_loss = -portfolio_value * mean_portfolio_return
    std_loss = portfolio_value * std_portfolio_return
    z = norm.ppf(confidence)
    return mean_loss + std_loss * norm.pdf(z) / (1.0 - confidence)
