# Multi-Asset Vol-Timing — Backtest Report

## Methodology & limitations

- **Universe:** SPY, AGG, GLD (US equity / US aggregate bonds / gold ETFs), monthly rebalancing; cash earns the 13-week T-bill rate (`^IRX`). SPX = 100% SPY.
- **No leverage, no shorting:** every strategy is long-only with total invested exposure capped at 100%; any uninvested residual (VolTimed only) sits in cash at the risk-free rate.
- **VolTimed:** per-asset sleeves, base weight 1/N each, scaled by `target_var / prior-month realized variance` (no look-ahead in the signal), each sleeve capped at 2x base, then scaled down if the total exceeds 100%.
- **Costs:** 5 bps per unit of one-way turnover, charged at every monthly rebalance to every strategy (no intra-month drift modelled).
- **Warm-up:** risk parity and shrinkage-GMV need a 36-month trailing covariance, so the reported track record starts only after that warm-up, on the same dates for every strategy.
- **Significance:** Sharpe ratios *and* the Jobson-Korkie-Memmel tests both use excess-of-risk-free returns; labels use a 5% two-sided threshold. The Deflated Sharpe Ratio uses monthly-unit Sharpes and counts only the non-SPX strategies as trials.
- **target_var convention (disclosed look-ahead):** each sleeve's `target_var` is the full-sample variance of that asset's monthly returns (Moreira-Muir convention). This is mild look-ahead on one scale constant per asset: it sets the average exposure level, not the month-to-month timing signal, which only uses past realized variance.
- **Limitations:** ETF history starts in late 2004 (GLD inception), so the sample has no pre-2004 regimes (e.g. no 1970s-style stagflation); results are a single historical path of monthly data, and sub-period tests rest on far fewer observations than the full-period ones.

## Full-period performance

| Strategy | Annualized Sharpe | Max Drawdown | CVaR (95%, monthly, signed loss) | Avg Monthly Turnover |
|---|---|---|---|---|
| SPX | 0.667 | -46.32% | -9.72% | 0.00% |
| 1/N | 0.737 | -18.71% | -5.16% | 0.00% |
| 60/40 | 0.681 | -29.69% | -6.28% | 0.00% |
| RiskParity | 0.767 | -15.28% | -3.78% | 1.83% |
| ShrinkageGMV | 0.661 | -15.84% | -3.61% | 2.95% |
| VolTimed | 0.869 | -11.75% | -3.23% | 26.89% |


## Statistical significance vs SPX (Jobson-Korkie-Memmel, full period)

- **1/N** vs SPX: z = 0.373, p = 0.7093 — not statistically distinguishable from SPX
- **60/40** vs SPX: z = 0.321, p = 0.7483 — not statistically distinguishable from SPX
- **RiskParity** vs SPX: z = 0.506, p = 0.6131 — not statistically distinguishable from SPX
- **ShrinkageGMV** vs SPX: z = -0.032, p = 0.9749 — not statistically distinguishable from SPX
- **VolTimed** vs SPX: z = 0.841, p = 0.4005 — not statistically distinguishable from SPX


## Deflated Sharpe Ratio (full period)

Best-Sharpe strategy variant (SPX benchmark excluded from the trial set): **VolTimed** (annualized Sharpe = 0.869, i.e. monthly Sharpe = 0.251; n_obs = 226 months, n_trials = 5, skew = 0.221, kurtosis = 2.980).

Deflated Sharpe Ratio = 1.000 — the probability that this Sharpe is genuinely positive after correcting for having tried 5 strategy variants and for non-normal returns (computed on monthly-unit Sharpe ratios, consistent with the monthly observation count).


## Sub-period breakdown


### 2008-01 to 2009-12 (GFC)

| Strategy | Annualized Sharpe | Max Drawdown | CVaR (95%, monthly, signed loss) | Avg Monthly Turnover |
|---|---|---|---|---|
| SPX | -0.389 | -46.32% | -13.63% | 0.00% |
| 1/N | 0.285 | -18.71% | -7.55% | 0.00% |
| 60/40 | -0.234 | -29.69% | -8.85% | 0.00% |
| RiskParity | 0.363 | -11.94% | -4.99% | 2.82% |
| ShrinkageGMV | 0.414 | -11.16% | -4.82% | 4.04% |
| VolTimed | 0.396 | -8.83% | -2.34% | 24.42% |


**Statistical significance vs SPX (2008-01 to 2009-12 (GFC)):**


- **1/N** vs SPX: z = 1.204, p = 0.2286 — not statistically distinguishable from SPX
- **60/40** vs SPX: z = 1.330, p = 0.1834 — not statistically distinguishable from SPX
- **RiskParity** vs SPX: z = 1.424, p = 0.1545 — not statistically distinguishable from SPX
- **ShrinkageGMV** vs SPX: z = 1.665, p = 0.0960 — not statistically distinguishable from SPX
- **VolTimed** vs SPX: z = 1.039, p = 0.2989 — not statistically distinguishable from SPX


### 2010-01 to 2019-12 (calm bull)

| Strategy | Annualized Sharpe | Max Drawdown | CVaR (95%, monthly, signed loss) | Avg Monthly Turnover |
|---|---|---|---|---|
| SPX | 1.035 | -16.22% | -7.18% | 0.00% |
| 1/N | 0.925 | -8.19% | -3.67% | 0.00% |
| 60/40 | 1.230 | -8.21% | -4.01% | 0.00% |
| RiskParity | 1.326 | -3.94% | -2.04% | 1.69% |
| ShrinkageGMV | 1.396 | -3.45% | -2.02% | 2.43% |
| VolTimed | 1.049 | -7.38% | -2.61% | 24.96% |


**Statistical significance vs SPX (2010-01 to 2019-12 (calm bull)):**


- **1/N** vs SPX: z = -0.362, p = 0.7170 — not statistically distinguishable from SPX
- **60/40** vs SPX: z = 3.522, p = 0.0004 — statistically distinguishable better than SPX
- **RiskParity** vs SPX: z = 0.908, p = 0.3638 — not statistically distinguishable from SPX
- **ShrinkageGMV** vs SPX: z = 1.201, p = 0.2298 — not statistically distinguishable from SPX
- **VolTimed** vs SPX: z = 0.037, p = 0.9708 — not statistically distinguishable from SPX


### 2020-01 to latest (COVID + rate-hike regime)

| Strategy | Annualized Sharpe | Max Drawdown | CVaR (95%, monthly, signed loss) | Avg Monthly Turnover |
|---|---|---|---|---|
| SPX | 0.746 | -23.93% | -9.33% | 0.00% |
| 1/N | 0.755 | -15.83% | -4.96% | 0.00% |
| 60/40 | 0.586 | -20.05% | -6.28% | 0.00% |
| RiskParity | 0.583 | -15.28% | -4.19% | 1.73% |
| ShrinkageGMV | 0.244 | -15.84% | -3.76% | 3.38% |
| VolTimed | 0.815 | -11.75% | -3.83% | 30.44% |


**Statistical significance vs SPX (2020-01 to latest (COVID + rate-hike regime)):**


- **1/N** vs SPX: z = 0.033, p = 0.9738 — not statistically distinguishable from SPX
- **60/40** vs SPX: z = -2.260, p = 0.0238 — statistically distinguishable worse than SPX
- **RiskParity** vs SPX: z = -0.537, p = 0.5914 — not statistically distinguishable from SPX
- **ShrinkageGMV** vs SPX: z = -1.553, p = 0.1203 — not statistically distinguishable from SPX
- **VolTimed** vs SPX: z = 0.190, p = 0.8490 — not statistically distinguishable from SPX

