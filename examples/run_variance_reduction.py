"""Compare plain vs. antithetic-variate Monte Carlo at equal sample budgets.

Usage: python examples/run_variance_reduction.py
Saves: examples/plots/variance_reduction_comparison.png
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.variance_reduction import compare_at_equal_budget

PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")

S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
PATH_COUNTS = [1_000, 5_000, 20_000, 50_000, 100_000, 500_000]


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    plain_ses = []
    anti_ses = []
    factors = []

    print(f"{'N paths':>10} | {'Plain SE':>10} | {'Antithetic SE':>14} | {'Reduction factor':>17}")
    print("-" * 60)
    for n in PATH_COUNTS:
        rng = np.random.default_rng(42)
        result = compare_at_equal_budget(S0, K, T, r, sigma, n_paths=n,
                                          option_type="call", rng=rng)
        plain_ses.append(result["plain_se"])
        anti_ses.append(result["antithetic_se"])
        factors.append(result["variance_reduction_factor"])
        print(f"{n:>10} | {result['plain_se']:>10.5f} | {result['antithetic_se']:>14.5f} | "
              f"{result['variance_reduction_factor']:>17.2f}x")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(PATH_COUNTS, plain_ses, marker="o", label="Plain Monte Carlo")
    ax.plot(PATH_COUNTS, anti_ses, marker="s", label="Antithetic variates")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Total simulated paths (log scale)")
    ax.set_ylabel("Standard error of price estimate (log scale)")
    ax.set_title("Standard Error: Plain vs. Antithetic Monte Carlo\n(equal total path budget)")
    ax.legend()
    fig.tight_layout()

    out_path = os.path.join(PLOTS_DIR, "variance_reduction_comparison.png")
    fig.savefig(out_path, dpi=150)
    print(f"\nAverage variance reduction factor: {np.mean(factors):.2f}x "
          f"(i.e. antithetic needs ~{1/np.mean(factors)*100:.1f}% as many paths for equal precision)")
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()
