"""Simulate a correlated 4-asset portfolio and compute VaR/CVaR at 95%/99%.

Usage: python examples/run_portfolio_var.py
Saves: examples/plots/portfolio_var_distribution.png
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.portfolio_var import (
    build_covariance_matrix,
    simulate_correlated_returns,
    portfolio_pnl,
    value_at_risk,
    conditional_var,
    analytic_normal_var,
    analytic_normal_cvar,
)

PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")

ASSET_NAMES = ["Equity A", "Equity B", "Bond Fund", "Equity C"]
ANNUAL_RETURNS = np.array([0.08, 0.10, 0.06, 0.12])
ANNUAL_VOLS = np.array([0.20, 0.25, 0.15, 0.30])
CORRELATION = np.array([
    [1.00, 0.50, 0.30, 0.20],
    [0.50, 1.00, 0.40, 0.30],
    [0.30, 0.40, 1.00, 0.25],
    [0.20, 0.30, 0.25, 1.00],
])
WEIGHTS = np.array([0.30, 0.30, 0.20, 0.20])
PORTFOLIO_VALUE = 1_000_000.0
TRADING_DAYS = 252
N_SCENARIOS = 1_000_000


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    rng = np.random.default_rng(2024)

    # Scale annual stats down to a 1-day horizon (standard for daily VaR).
    daily_mu = ANNUAL_RETURNS / TRADING_DAYS
    daily_vols = ANNUAL_VOLS / np.sqrt(TRADING_DAYS)
    cov = build_covariance_matrix(daily_vols, CORRELATION)

    returns = simulate_correlated_returns(daily_mu, cov, n_scenarios=N_SCENARIOS, rng=rng)
    pnl = portfolio_pnl(returns, WEIGHTS, PORTFOLIO_VALUE)

    print(f"Portfolio: {dict(zip(ASSET_NAMES, WEIGHTS))}")
    print(f"Portfolio value: ${PORTFOLIO_VALUE:,.0f}\n")
    print(f"{'Confidence':>10} | {'MC VaR':>12} | {'Analytic VaR':>13} | {'MC CVaR':>12} | {'Analytic CVaR':>14}")
    print("-" * 75)

    results = {}
    for confidence in (0.95, 0.99):
        mc_var = value_at_risk(pnl, confidence=confidence)
        an_var = analytic_normal_var(daily_mu, cov, WEIGHTS, PORTFOLIO_VALUE, confidence=confidence)
        mc_cvar = conditional_var(pnl, confidence=confidence)
        an_cvar = analytic_normal_cvar(daily_mu, cov, WEIGHTS, PORTFOLIO_VALUE, confidence=confidence)
        results[confidence] = (mc_var, mc_cvar)
        print(f"{confidence*100:>9.0f}% | ${mc_var:>10,.0f} | ${an_var:>11,.0f} | "
              f"${mc_cvar:>10,.0f} | ${an_cvar:>12,.0f}")

    var_95, cvar_95 = results[0.95]
    var_99, cvar_99 = results[0.99]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    losses = -pnl
    ax.hist(losses, bins=150, color="#4C72B0", alpha=0.75, density=True)
    ax.axvline(var_95, color="darkorange", linestyle="--", linewidth=2,
               label=f"95% VaR = ${var_95:,.0f}")
    ax.axvline(var_99, color="crimson", linestyle="--", linewidth=2,
               label=f"99% VaR = ${var_99:,.0f}")
    ax.axvline(cvar_95, color="darkorange", linestyle=":", linewidth=2,
               label=f"95% CVaR = ${cvar_95:,.0f}")
    ax.axvline(cvar_99, color="crimson", linestyle=":", linewidth=2,
               label=f"99% CVaR = ${cvar_99:,.0f}")
    ax.set_xlabel("1-day portfolio loss ($)")
    ax.set_ylabel("Density")
    ax.set_title("Simulated Portfolio Loss Distribution with VaR / CVaR Thresholds")
    ax.legend()
    fig.tight_layout()

    out_path = os.path.join(PLOTS_DIR, "portfolio_var_distribution.png")
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved plot to {out_path}")


if __name__ == "__main__":
    main()
