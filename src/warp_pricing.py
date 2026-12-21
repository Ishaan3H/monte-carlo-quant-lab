"""
GPU-ready Monte Carlo pricers written as NVIDIA Warp kernels.

Same models and payoffs as option_pricing.py, exotic_options.py and
variance_reduction.py, but each path is one Warp thread: it draws its own
normals from a per-thread RNG stream, simulates its path and writes one
discounted payoff. The kernels run on the CPU anywhere Warp is installed and
on an NVIDIA GPU when one is available (pass device="cuda").

The mean and standard error are computed in float64 on the host from the
per-path payoffs, so the results are directly comparable with the NumPy
pricers and with the closed forms they are tested against.
"""

from __future__ import annotations

import numpy as np
import warp as wp

CALL = 0
PUT = 1
ARITHMETIC = 0
GEOMETRIC = 1


@wp.func
def vanilla_payoff(s: float, K: float, option_type: int):
    if option_type == CALL:
        return wp.max(s - K, 0.0)
    return wp.max(K - s, 0.0)


@wp.kernel
def european_kernel(S0: float, K: float, T: float, r: float, sigma: float,
                    option_type: int, seed: int,
                    out: wp.array(dtype=float)):
    tid = wp.tid()
    state = wp.rand_init(seed, tid)
    z = wp.randn(state)
    s_T = S0 * wp.exp((r - 0.5 * sigma * sigma) * T + sigma * wp.sqrt(T) * z)
    out[tid] = wp.exp(-r * T) * vanilla_payoff(s_T, K, option_type)


@wp.kernel
def antithetic_kernel(S0: float, K: float, T: float, r: float, sigma: float,
                      option_type: int, seed: int,
                      out: wp.array(dtype=float)):
    # One thread per antithetic pair: Z and -Z share the same draw.
    tid = wp.tid()
    state = wp.rand_init(seed, tid)
    z = wp.randn(state)
    drift = (r - 0.5 * sigma * sigma) * T
    vol = sigma * wp.sqrt(T)
    up = vanilla_payoff(S0 * wp.exp(drift + vol * z), K, option_type)
    down = vanilla_payoff(S0 * wp.exp(drift - vol * z), K, option_type)
    out[tid] = wp.exp(-r * T) * 0.5 * (up + down)


@wp.kernel
def asian_kernel(S0: float, K: float, T: float, r: float, sigma: float,
                 n_steps: int, option_type: int, average_type: int, seed: int,
                 out: wp.array(dtype=float)):
    # Discretely monitored average over the n_steps prices after S0,
    # matching exotic_options.asian_payoffs (which skips column 0).
    tid = wp.tid()
    state = wp.rand_init(seed, tid)
    dt = T / float(n_steps)
    drift = (r - 0.5 * sigma * sigma) * dt
    vol = sigma * wp.sqrt(dt)
    log_s = wp.log(S0)
    total = float(0.0)
    for _ in range(n_steps):
        log_s = log_s + drift + vol * wp.randn(state)
        if average_type == GEOMETRIC:
            total = total + log_s
        else:
            total = total + wp.exp(log_s)
    avg = total / float(n_steps)
    if average_type == GEOMETRIC:
        avg = wp.exp(avg)
    out[tid] = wp.exp(-r * T) * vanilla_payoff(avg, K, option_type)


def _option_code(option_type: str) -> int:
    if option_type == "call":
        return CALL
    if option_type == "put":
        return PUT
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


def _average_code(average_type: str) -> int:
    if average_type == "arithmetic":
        return ARITHMETIC
    if average_type == "geometric":
        return GEOMETRIC
    raise ValueError(f"average_type must be 'arithmetic' or 'geometric', got {average_type!r}")


def _mean_and_se(payoffs: wp.array) -> tuple[float, float]:
    values = payoffs.numpy().astype(np.float64)
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(values.size))


def mc_option_price_warp(S0: float, K: float, T: float, r: float, sigma: float,
                         n_paths: int, option_type: str = "call", seed: int = 0,
                         device: str | None = None) -> tuple[float, float]:
    """European option price and standard error, one Warp thread per path."""
    code = _option_code(option_type)
    out = wp.empty(n_paths, dtype=float, device=device)
    wp.launch(european_kernel, dim=n_paths,
              inputs=[S0, K, T, r, sigma, code, seed], outputs=[out], device=device)
    return _mean_and_se(out)


def mc_price_antithetic_warp(S0: float, K: float, T: float, r: float, sigma: float,
                             n_paths: int, option_type: str = "call", seed: int = 0,
                             device: str | None = None) -> tuple[float, float]:
    """Antithetic European price at a budget of n_paths terminal prices.

    Uses n_paths // 2 pairs; the standard error is over the pair averages,
    as in variance_reduction.mc_price_antithetic.
    """
    code = _option_code(option_type)
    n_pairs = n_paths // 2
    out = wp.empty(n_pairs, dtype=float, device=device)
    wp.launch(antithetic_kernel, dim=n_pairs,
              inputs=[S0, K, T, r, sigma, code, seed], outputs=[out], device=device)
    return _mean_and_se(out)


def asian_option_price_warp(S0: float, K: float, T: float, r: float, sigma: float,
                            n_steps: int, n_paths: int, option_type: str = "call",
                            average_type: str = "arithmetic", seed: int = 0,
                            device: str | None = None) -> tuple[float, float]:
    """Discretely monitored Asian option price and standard error."""
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")
    code = _option_code(option_type)
    avg = _average_code(average_type)
    out = wp.empty(n_paths, dtype=float, device=device)
    wp.launch(asian_kernel, dim=n_paths,
              inputs=[S0, K, T, r, sigma, n_steps, code, avg, seed],
              outputs=[out], device=device)
    return _mean_and_se(out)
