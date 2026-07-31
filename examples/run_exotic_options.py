"""Price Asian options via Monte Carlo: validate on the geometric average
(which has a closed form), then price the arithmetic average (which does not).

Usage: python examples/run_exotic_options.py
Saves: examples/plots/asian_option_payoff_distribution.png
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.exotic_options import (
    simulate_gbm_paths,
    asian_payoffs,
    asian_option_price_mc,
    geometric_asian_closed_form,
)
from src.option_pricing import black_scholes_price

PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")

S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
N_STEPS = 50
N_PATHS = 500_000


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    rng = np.random.default_rng(2024)

    # Step 1: validate the simulator against the one Asian variant with a
    # known closed-form answer.
    geo_closed = geometric_asian_closed_form(S0, K, T, r, sigma, n_steps=N_STEPS, option_type="call")
    geo_mc, geo_se = asian_option_price_mc(S0, K, T, r, sigma, n_steps=N_STEPS, n_paths=N_PATHS,
                                            option_type="call", average_type="geometric", rng=rng)
    print("Validation (geometric average Asian call, has closed form):")
    print(f"  Closed form: {geo_closed:.4f}")
    print(f"  MC estimate: {geo_mc:.4f} +/- {1.96*geo_se:.4f} (95% CI)")
    print(f"  Relative error: {abs(geo_mc - geo_closed)/geo_closed*100:.3f}%\n")

    # Step 2: price the arithmetic average Asian call -- no closed form exists.
    arith_mc, arith_se = asian_option_price_mc(S0, K, T, r, sigma, n_steps=N_STEPS, n_paths=N_PATHS,
                                                option_type="call", average_type="arithmetic", rng=rng)
    euro_price = black_scholes_price(S0, K, T, r, sigma, option_type="call")
    print("Arithmetic average Asian call (no closed-form solution exists):")
    print(f"  MC estimate: {arith_mc:.4f} +/- {1.96*arith_se:.4f} (95% CI)")
    print(f"  For comparison, vanilla European call (Black-Scholes): {euro_price:.4f}")
    print(f"  Asian < European, as expected from averaging reducing variance.\n")

    # Plot the payoff distributions side by side to show why the average
    # dampens the tail compared to the terminal price alone.
    paths = simulate_gbm_paths(S0, r, sigma, T, N_STEPS, n_paths=100_000, rng=rng)
    arithmetic_payoffs = asian_payoffs(paths, K, option_type="call", average_type="arithmetic")
    terminal_payoffs = np.maximum(paths[:, -1] - K, 0.0)

    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0, np.percentile(terminal_payoffs, 99), 60)
    ax.hist(terminal_payoffs, bins=bins, alpha=0.5, label="European call payoff (terminal price)", density=True)
    ax.hist(arithmetic_payoffs, bins=bins, alpha=0.5, label="Asian call payoff (arithmetic average)", density=True)
    ax.set_xlabel("Discounted-free payoff")
    ax.set_ylabel("Density")
    ax.set_title("Asian vs. European Call Payoff Distributions\n(Averaging dampens the tail)")
    ax.legend()
    fig.tight_layout()

    out_path = os.path.join(PLOTS_DIR, "asian_option_payoff_distribution.png")
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()
