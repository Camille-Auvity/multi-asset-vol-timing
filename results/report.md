# Multi-Asset Vol-Timing — Backtest Report

## Methodology & limitations

- **Universe:** SPY, AGG, GLD (US equity / US aggregate bonds / gold ETFs), monthly rebalancing; cash earns the 13-week T-bill rate (`^IRX`), using each month's rate as observed at the end of the prior month (the rate known when the month starts, not its own month-end yield). SPX = 100% SPY.
- **No leverage, no shorting:** every strategy is long-only with total invested exposure capped at 100%; any uninvested residual (VolTimed only) sits in cash at the risk-free rate.
- **VolTimed:** per-asset sleeves, base weight 1/N each, scaled by `target_var / prior-month realized variance`, each sleeve capped at 2x base, then scaled down if the total exceeds 100%.
- **target_var convention (walk-forward, no look-ahead):** each sleeve's `target_var` for month t is the expanding-window variance of that asset's monthly returns through month t-1 only (annualized), so both the scale constant and the timing signal use only data available at the start of month t. It needs 24 past months before it is valid, a 24-month warm-up that ends well before the reported track record starts.
- **Costs:** 5 bps per unit of one-way turnover, charged at every monthly rebalance to every strategy (no intra-month drift modelled).
- **Warm-up:** risk parity and shrinkage-GMV need a 36-month trailing covariance, so the reported track record starts only after that warm-up, on the same dates for every strategy.
- **Significance:** Sharpe ratios *and* the Jobson-Korkie-Memmel tests both use excess-of-risk-free returns; labels use a 5% two-sided threshold. The Deflated Sharpe Ratio uses monthly-unit Sharpes and counts only the non-SPX strategies as trials.
- **Limitations:** ETF history starts in late 2004 (GLD inception), so the sample has no pre-2004 regimes (e.g. no 1970s-style stagflation); results are a single historical path of monthly data, and sub-period tests rest on far fewer observations than the full-period ones.

## Full-period performance

| Strategy | Annualized Sharpe | Max Drawdown | CVaR (95%, monthly, signed loss) | Avg Monthly Turnover |
|---|---|---|---|---|
| SPX | 0.667 | -46.32% | -9.72% | 0.00% |
| 1/N | 0.738 | -18.71% | -5.16% | 0.00% |
| 60/40 | 0.681 | -29.69% | -6.28% | 0.00% |
| RiskParity | 0.768 | -15.28% | -3.78% | 1.83% |
| ShrinkageGMV | 0.662 | -15.84% | -3.61% | 2.95% |
| VolTimed | 0.914 | -11.35% | -3.29% | 26.39% |


## Statistical significance vs SPX (Jobson-Korkie-Memmel, full period)

- **1/N** vs SPX: z = 0.377, p = 0.7061 — not statistically distinguishable from SPX
- **60/40** vs SPX: z = 0.322, p = 0.7473 — not statistically distinguishable from SPX
- **RiskParity** vs SPX: z = 0.513, p = 0.6081 — not statistically distinguishable from SPX
- **ShrinkageGMV** vs SPX: z = -0.026, p = 0.9795 — not statistically distinguishable from SPX
- **VolTimed** vs SPX: z = 1.008, p = 0.3136 — not statistically distinguishable from SPX


## Deflated Sharpe Ratio (full period)

Best-Sharpe strategy variant (SPX benchmark excluded from the trial set): **VolTimed** (annualized Sharpe = 0.914, i.e. monthly Sharpe = 0.264; n_obs = 226 months, n_trials = 5, skew = 0.237, kurtosis = 2.967).

Deflated Sharpe Ratio = 1.000 — the probability that this Sharpe is genuinely positive after correcting for having tried 5 strategy variants and for non-normal returns (computed on monthly-unit Sharpe ratios, consistent with the monthly observation count).


## Sub-period breakdown


### 2008-01 to 2009-12 (GFC)

| Strategy | Annualized Sharpe | Max Drawdown | CVaR (95%, monthly, signed loss) | Avg Monthly Turnover |
|---|---|---|---|---|
| SPX | -0.394 | -46.32% | -13.63% | 0.00% |
| 1/N | 0.274 | -18.71% | -7.55% | 0.00% |
| 60/40 | -0.242 | -29.69% | -8.85% | 0.00% |
| RiskParity | 0.349 | -11.94% | -4.99% | 2.82% |
| ShrinkageGMV | 0.399 | -11.16% | -4.82% | 4.04% |
| VolTimed | 0.808 | -4.62% | -2.48% | 18.01% |


**Statistical significance vs SPX (2008-01 to 2009-12 (GFC)):**


- **1/N** vs SPX: z = 1.198, p = 0.2309 — not statistically distinguishable from SPX
- **60/40** vs SPX: z = 1.312, p = 0.1895 — not statistically distinguishable from SPX
- **RiskParity** vs SPX: z = 1.413, p = 0.1576 — not statistically distinguishable from SPX
- **ShrinkageGMV** vs SPX: z = 1.654, p = 0.0981 — not statistically distinguishable from SPX
- **VolTimed** vs SPX: z = 1.473, p = 0.1407 — not statistically distinguishable from SPX


### 2010-01 to 2019-12 (calm bull)

| Strategy | Annualized Sharpe | Max Drawdown | CVaR (95%, monthly, signed loss) | Avg Monthly Turnover |
|---|---|---|---|---|
| SPX | 1.036 | -16.22% | -7.18% | 0.00% |
| 1/N | 0.927 | -8.19% | -3.67% | 0.00% |
| 60/40 | 1.232 | -8.21% | -4.01% | 0.00% |
| RiskParity | 1.331 | -3.94% | -2.04% | 1.69% |
| ShrinkageGMV | 1.401 | -3.45% | -2.02% | 2.43% |
| VolTimed | 1.004 | -8.37% | -2.82% | 25.29% |


**Statistical significance vs SPX (2010-01 to 2019-12 (calm bull)):**


- **1/N** vs SPX: z = -0.358, p = 0.7201 — not statistically distinguishable from SPX
- **60/40** vs SPX: z = 3.543, p = 0.0004 — statistically distinguishable better than SPX
- **RiskParity** vs SPX: z = 0.920, p = 0.3578 — not statistically distinguishable from SPX
- **ShrinkageGMV** vs SPX: z = 1.214, p = 0.2248 — not statistically distinguishable from SPX
- **VolTimed** vs SPX: z = -0.089, p = 0.9292 — not statistically distinguishable from SPX


### 2020-01 to latest (COVID + rate-hike regime)

| Strategy | Annualized Sharpe | Max Drawdown | CVaR (95%, monthly, signed loss) | Avg Monthly Turnover |
|---|---|---|---|---|
| SPX | 0.747 | -23.93% | -9.33% | 0.00% |
| 1/N | 0.758 | -15.83% | -4.96% | 0.00% |
| 60/40 | 0.588 | -20.05% | -6.28% | 0.00% |
| RiskParity | 0.587 | -15.28% | -4.19% | 1.73% |
| ShrinkageGMV | 0.248 | -15.84% | -3.76% | 3.38% |
| VolTimed | 0.847 | -11.35% | -3.79% | 30.44% |


**Statistical significance vs SPX (2020-01 to latest (COVID + rate-hike regime)):**


- **1/N** vs SPX: z = 0.040, p = 0.9677 — not statistically distinguishable from SPX
- **60/40** vs SPX: z = -2.256, p = 0.0241 — statistically distinguishable worse than SPX
- **RiskParity** vs SPX: z = -0.527, p = 0.5979 — not statistically distinguishable from SPX
- **ShrinkageGMV** vs SPX: z = -1.546, p = 0.1220 — not statistically distinguishable from SPX
- **VolTimed** vs SPX: z = 0.276, p = 0.7822 — not statistically distinguishable from SPX

