# Monte Carlo Quant Lab

A from-scratch tour of Monte Carlo simulation as it's actually used in
quantitative finance — starting from "estimate pi by throwing darts" and
building up to option pricing, exotic derivatives, variance reduction, and
portfolio risk (VaR/CVaR).

Every technique here is validated against a known closed-form answer where
one exists, and clearly labeled as "no closed form" where Monte Carlo is
doing real work. Nothing is asserted without a number backing it up — every
plot below comes straight out of the code in this repo.

## Why Monte Carlo?

Monte Carlo simulation answers a question by simulating it thousands or
millions of times and averaging the results, instead of solving it with
algebra. That sounds like brute force because it is — but it's a form of
brute force that works on problems algebra can't touch: path-dependent
payoffs, high-dimensional portfolios, correlated risk factors, anything
where a clean formula doesn't exist. The tradeoff is *statistical* error
instead of *no* error: more simulations buys you a more precise answer, at a
predictable rate (error shrinks with the square root of the sample count).
This repo builds that idea up one module at a time.

## Project structure

```
monte-carlo-quant-lab/
├── src/                     # one module per technique
│   ├── pi_estimator.py
│   ├── option_pricing.py
│   ├── exotic_options.py
│   ├── variance_reduction.py
│   ├── portfolio_var.py
│   └── warp_pricing.py      # the option pricers as NVIDIA Warp kernels
├── tests/                   # unit tests, checked against closed-form answers
├── examples/                # runnable scripts that generate the plots below
│   └── plots/
├── requirements.txt
└── README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run any example:

```bash
python examples/run_pi_estimator.py
python examples/run_option_pricing.py
python examples/run_exotic_options.py
python examples/run_variance_reduction.py
python examples/run_portfolio_var.py
```

Run the tests:

```bash
pytest tests/ -v
```

All 29 tests pass (37 with Warp installed), and check MC results against closed-form or analytic
answers within a stated tolerance (e.g. Monte Carlo option prices within 1%
of Black-Scholes at N=100,000 paths).

---

## 1. Estimating pi ([`pi_estimator.py`](src/pi_estimator.py))

The simplest possible Monte Carlo simulation, used here to demonstrate the
core mechanic before applying it to anything financial: throw random darts
at the square `[-1,1] x [-1,1]` and see how many land inside the inscribed
unit circle. The ratio of hits to throws approximates the ratio of the two
areas:

```
area(circle) / area(square) = (pi * r^2) / (2r)^2 = pi / 4
=>  pi ≈ 4 * (points inside circle) / (total points)
```

This is the **law of large numbers** in action: as the sample size grows,
the estimate's random error shrinks toward zero, at a rate proportional to
`1 / sqrt(N)`. Quadrupling your samples halves your error — no matter what
you're estimating with Monte Carlo, that rate is the same.

![Pi convergence](examples/plots/pi_convergence.png)

---

## 2. European option pricing ([`option_pricing.py`](src/option_pricing.py))

This is the module that proves the simulation engine is trustworthy before
it's pointed at anything without a known answer.

**The model.** Under the risk-neutral measure, a stock price follows
geometric Brownian motion (GBM):

```
dS_t = r * S_t * dt + sigma * S_t * dW_t
```

This has an exact solution at maturity `T` — no need to simulate every
intermediate time step, since a European option's payoff only depends on the
final price:

```
S_T = S_0 * exp((r - 0.5*sigma^2)*T + sigma*sqrt(T)*Z),   Z ~ N(0,1)
```

**Monte Carlo pricing**, then, is just:
1. Draw many independent terminal prices `S_T`.
2. Compute each path's discounted payoff: `exp(-rT) * max(S_T - K, 0)` for a
   call, `exp(-rT) * max(K - S_T, 0)` for a put.
3. Average them. By risk-neutral valuation, that average *is* the option's
   fair price.

**The validation.** For a vanilla European option, we don't need Monte
Carlo at all — the Black-Scholes formula gives the exact price in closed
form. So this module runs both side by side: if the simulated price doesn't
converge to the Black-Scholes price as `N` grows, something in the engine
is broken. It does converge, comfortably within 1% at 100,000 paths:

![Option pricing convergence](examples/plots/option_pricing_convergence.png)

---

## 3. Exotic options: Asian options ([`exotic_options.py`](src/exotic_options.py))

Here's where Monte Carlo stops being optional. An **Asian option** pays off
based on the *average* price of the underlying over a set of monitoring
dates, not just its price at expiry — common in commodity and FX markets,
where averaging softens the effect of a single-day price spike near expiry.

Pricing this requires simulating the entire path of the asset (not just its
terminal value), because the payoff depends on the whole trajectory. And
critically: **the arithmetic average of lognormal random variables has no
closed-form distribution.** A sum of lognormals isn't lognormal, so there is
no Black-Scholes-style formula for the arithmetic Asian option. Monte Carlo
handles it exactly as easily as the vanilla case — same machinery, harder
payoff.

**Validating the un-checkable.** To confirm the path-simulation engine
itself is correct, this module also prices the *geometric* average Asian
option, which — unlike the arithmetic version — does have a closed form
(Kemna & Vorst, 1990), because the geometric average of lognormals stays
lognormal. The simulator matches that closed form to within 0.1-1%, which is
the evidence that lets us trust the same engine on the arithmetic average,
where no closed form exists to check against:

![Asian vs European payoff distributions](examples/plots/asian_option_payoff_distribution.png)

As the plot shows, averaging compresses the payoff distribution's tail
relative to a vanilla European call on the same underlying — which is
exactly why Asian options are cheaper and why they're used to reduce
sensitivity to a single terminal price.

---

## 4. Variance reduction: antithetic variates ([`variance_reduction.py`](src/variance_reduction.py))

Monte Carlo's error shrinks with `1/sqrt(N)` — so cutting error in half
means quadrupling the number of simulations. **Variance reduction
techniques** buy back some of that precision without more raw computation,
by being smarter about which random numbers get simulated.

**Antithetic variates** is the simplest such technique. Plain Monte Carlo
draws `N` independent normal shocks `Z_1, ..., Z_N`. Antithetic sampling
instead draws `N/2` shocks and pairs each with its mirror image, `-Z_i`,
using both to build a path. Since the option payoff is a monotonic function
of the underlying price, the payoffs from `+Z_i` and `-Z_i` end up
*negatively correlated* — when one path pays off a lot, its mirror tends to
pay off little. Averaging each pair before it enters the final estimate
cancels out some of that sampling noise for free.

**The evidence, not just the claim.** The table and plot below compare the
standard error of plain vs. antithetic Monte Carlo at the *same total number
of simulated paths* — this is an apples-to-apples comparison of the
estimator's efficiency, not just its price:

![Variance reduction comparison](examples/plots/variance_reduction_comparison.png)

Antithetic variates consistently cuts the required number of paths roughly
in half for the same precision — a ~2x efficiency gain, for a few extra
lines of code.

---

## 5. Portfolio risk: Value-at-Risk & CVaR ([`portfolio_var.py`](src/portfolio_var.py))

The first four modules price a single instrument. This one steps back to
portfolio-level risk: given a basket of assets that move together (not
independently), how bad could tomorrow be?

**Simulating correlated assets.** Real assets co-move — a tech stock and a
tech ETF don't move independently, and ignoring that understates real
portfolio risk. To simulate correlated returns, this module uses the
**Cholesky decomposition** of the portfolio's covariance matrix. Given a
covariance matrix `Sigma`, its Cholesky factor `L` (where `Sigma = L @
L.T`) transforms independent standard normal shocks `Z` into correlated
shocks with exactly the target covariance:

```
X = mu + L @ Z   =>   Cov(X) = L @ Cov(Z) @ L.T = L @ I @ L.T = Sigma
```

Each simulated scenario is a joint draw of all assets' returns for one
trading day. Weighting and summing them gives one portfolio return per
scenario; a million scenarios build up an empirical portfolio P&L
distribution.

**From that distribution, two risk numbers:**
- **VaR (Value-at-Risk)** at 95%/99%: the loss that won't be exceeded with
  that probability — the 95th or 99th percentile of the loss distribution.
- **CVaR (Conditional VaR / Expected Shortfall)**: the *average* loss, given
  that the loss already exceeded VaR. VaR answers "how likely is a bad day";
  CVaR answers "given a bad day, how bad." CVaR is always >= VaR by
  construction, and it's the metric that actually captures tail risk — VaR
  alone says nothing about how bad the worst 1% of outcomes really are.

**Validation.** Because this module's return model is a multivariate normal
(rather than compounded GBM), the portfolio return is itself *exactly*
normal — a linear combination of jointly normal variables is normal. That
gives an exact closed-form VaR/CVaR to check the simulation against, the
same validate-before-trusting principle used in the option pricing modules.
The simulated and analytic numbers agree to within a fraction of a percent.

![Portfolio loss distribution with VaR/CVaR](examples/plots/portfolio_var_distribution.png)

---

## 6. GPU-ready kernels with NVIDIA Warp ([`warp_pricing.py`](src/warp_pricing.py))

The European, antithetic and Asian pricers, rewritten as [NVIDIA Warp](https://github.com/NVIDIA/warp)
kernels. Each Monte Carlo path is one Warp thread: it draws its own normals from a per-thread random
stream, simulates its path and writes one discounted payoff. The same code runs on the CPU and, with
`device="cuda"`, on an NVIDIA GPU.

```bash
pip install warp-lang
```

```python
from src.warp_pricing import mc_option_price_warp, asian_option_price_warp

price, se = mc_option_price_warp(100, 100, 1.0, 0.05, 0.2, n_paths=1_000_000, seed=1)
asian, se = asian_option_price_warp(100, 100, 1.0, 0.05, 0.2, n_steps=50, n_paths=200_000,
                                    average_type="geometric", seed=1)
```

They are checked the same way as the NumPy versions: against Black-Scholes and the geometric Asian
closed form, within 4 standard errors. Across 40 seeds, the errors measured in standard errors average
+0.19, +0.00 and -0.05 (European call, geometric Asian call and put), with a spread close to 1, so the
float32 kernels show no detectable bias. Tested on the CPU (Apple Silicon); not yet run on a GPU.

---

## Techniques covered

| Module | Technique | Validated against |
|---|---|---|
| `pi_estimator.py` | Basic Monte Carlo sampling, law of large numbers | Known value of pi |
| `option_pricing.py` | GBM simulation, risk-neutral valuation | Black-Scholes closed form |
| `exotic_options.py` | Path simulation, path-dependent payoffs | Geometric Asian closed form (Kemna-Vorst) |
| `variance_reduction.py` | Antithetic variates | Same Black-Scholes target, at equal sample budget |
| `portfolio_var.py` | Cholesky-correlated simulation, VaR/CVaR | Analytic normal VaR/CVaR |
| `warp_pricing.py` | One thread per path, per-thread RNG streams (NVIDIA Warp) | Black-Scholes and Kemna-Vorst closed forms |

## Dependencies

Just the essentials: `numpy` for simulation, `scipy` for the closed-form
statistical formulas, `matplotlib` for plots, and `pytest` for tests. See
[requirements.txt](requirements.txt). The Warp module also needs `warp-lang`; its tests are skipped
when Warp is not installed.
