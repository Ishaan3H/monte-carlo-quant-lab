"""Price a European call via Monte Carlo and compare convergence to Black-Scholes.

Usage: python examples/run_option_pricing.py
Saves: examples/plots/option_pricing_convergence.png
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.option_pricing import black_scholes_price, mc_option_price, convergence_series

PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")

S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    rng = np.random.default_rng(2024)

    bs_call = black_scholes_price(S0, K, T, r, sigma, option_type="call")
    bs_put = black_scholes_price(S0, K, T, r, sigma, option_type="put")

    mc_call, se_call = mc_option_price(S0, K, T, r, sigma, n_paths=1_000_000,
                                        option_type="call", rng=rng)
    mc_put, se_put = mc_option_price(S0, K, T, r, sigma, n_paths=1_000_000,
                                      option_type="put", rng=rng)

    print(f"Black-Scholes call: {bs_call:.4f}  |  MC call: {mc_call:.4f} +/- {1.96*se_call:.4f} (95% CI)")
    print(f"Black-Scholes put:  {bs_put:.4f}  |  MC put:  {mc_put:.4f} +/- {1.96*se_put:.4f} (95% CI)")

    sizes, prices = convergence_series(S0, K, T, r, sigma, max_paths=1_000_000,
                                        option_type="call", n_points=50, rng=rng)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sizes, prices, marker="o", markersize=3, linewidth=1, label="MC call price")
    ax.axhline(bs_call, color="black", linestyle="--", linewidth=1,
               label=f"Black-Scholes price = {bs_call:.4f}")
    ax.set_xscale("log")
    ax.set_xlabel("Number of simulated paths (log scale)")
    ax.set_ylabel("Call option price")
    ax.set_title("Monte Carlo European Call Price Converging to Black-Scholes")
    ax.legend()
    fig.tight_layout()

    out_path = os.path.join(PLOTS_DIR, "option_pricing_convergence.png")
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()
