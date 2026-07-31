"""Run the pi estimator and plot convergence as sample size grows.

Usage: python examples/run_pi_estimator.py
Saves: examples/plots/pi_convergence.png
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.pi_estimator import convergence_series

PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    rng = np.random.default_rng(2024)

    sizes, estimates = convergence_series(1_000_000, n_points=60, rng=rng)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sizes, estimates, marker="o", markersize=3, linewidth=1, label="MC estimate")
    ax.axhline(np.pi, color="black", linestyle="--", linewidth=1, label="True pi")
    ax.set_xscale("log")
    ax.set_xlabel("Number of samples (log scale)")
    ax.set_ylabel("Estimate of pi")
    ax.set_title("Monte Carlo Estimation of Pi: Convergence via Law of Large Numbers")
    ax.legend()
    fig.tight_layout()

    out_path = os.path.join(PLOTS_DIR, "pi_convergence.png")
    fig.savefig(out_path, dpi=150)
    print(f"Final estimate at N={sizes[-1]}: {estimates[-1]:.5f} (true pi = {np.pi:.5f})")
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()
