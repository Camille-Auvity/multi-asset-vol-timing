# Multi-Asset Vol-Timing — Backtest Report

## Full-period performance

| Strategy | Annualized Sharpe | Max Drawdown | CVaR (95%, monthly, signed loss) | Avg Monthly Turnover |
|---|---|---|---|---|
| SPX | 0.667 | -46.32% | -9.72% | 0.00% |
| 1/N | 0.737 | -18.71% | -5.16% | 0.00% |
| 60/40 | 0.681 | -29.69% | -6.28% | 0.00% |
| RiskParity | 0.745 | -18.71% | -5.17% | 0.49% |
| ShrinkageGMV | 0.661 | -15.84% | -3.61% | 2.95% |
| VolTimed | 0.648 | -2.70% | -0.60% | 8.15% |


## Statistical significance vs SPX (Jobson-Korkie-Memmel, full period)

- **1/N** vs SPX: z = 0.714, p = 0.4751 — not statistically distinguishable from SPX
- **60/40** vs SPX: z = 1.486, p = 0.1371 — not statistically distinguishable from SPX
- **RiskParity** vs SPX: z = 0.766, p = 0.4438 — not statistically distinguishable from SPX
- **ShrinkageGMV** vs SPX: z = 0.692, p = 0.4892 — not statistically distinguishable from SPX
- **VolTimed** vs SPX: z = 3.308, p = 0.0009 — statistically distinguishable better than SPX


## Deflated Sharpe Ratio (full period)

Best-Sharpe strategy: **RiskParity** (Sharpe = 0.745, n_obs = 226, n_trials = 6, skew = -0.491, kurtosis = 4.742).

Deflated Sharpe Ratio = 1.000 — the probability that this Sharpe is genuinely positive after correcting for having tried 6 strategy variants and for non-normal returns.


## Sub-period breakdown


### 2008-01 to 2009-12 (GFC)

| Strategy | Annualized Sharpe | Max Drawdown | CVaR (95%, monthly, signed loss) | Avg Monthly Turnover |
|---|---|---|---|---|
| SPX | -0.389 | -46.32% | -13.63% | 0.00% |
| 1/N | 0.285 | -18.71% | -7.55% | 0.00% |
| 60/40 | -0.234 | -29.69% | -8.85% | 0.00% |
| RiskParity | 0.285 | -18.71% | -7.55% | 0.00% |
| ShrinkageGMV | 0.414 | -11.16% | -4.82% | 4.04% |
| VolTimed | 0.306 | -0.35% | -0.25% | 2.42% |


**Statistical significance vs SPX (2008-01 to 2009-12 (GFC)):**


- **1/N** vs SPX: z = 1.244, p = 0.2137 — not statistically distinguishable from SPX
- **60/40** vs SPX: z = 1.461, p = 0.1440 — not statistically distinguishable from SPX
- **RiskParity** vs SPX: z = 1.244, p = 0.2137 — not statistically distinguishable from SPX
- **ShrinkageGMV** vs SPX: z = 1.749, p = 0.0804 — not statistically distinguishable from SPX
- **VolTimed** vs SPX: z = 2.072, p = 0.0383 — statistically distinguishable better than SPX


### 2010-01 to 2019-12 (calm bull)

| Strategy | Annualized Sharpe | Max Drawdown | CVaR (95%, monthly, signed loss) | Avg Monthly Turnover |
|---|---|---|---|---|
| SPX | 1.035 | -16.22% | -7.18% | 0.00% |
| 1/N | 0.925 | -8.19% | -3.67% | 0.00% |
| 60/40 | 1.230 | -8.21% | -4.01% | 0.00% |
| RiskParity | 0.951 | -8.19% | -3.67% | 0.55% |
| ShrinkageGMV | 1.396 | -3.45% | -2.02% | 2.43% |
| VolTimed | 0.658 | -2.70% | -0.76% | 10.38% |


**Statistical significance vs SPX (2010-01 to 2019-12 (calm bull)):**


- **1/N** vs SPX: z = -0.253, p = 0.8000 — not statistically distinguishable from SPX
- **60/40** vs SPX: z = 4.035, p = 0.0001 — statistically distinguishable better than SPX
- **RiskParity** vs SPX: z = -0.170, p = 0.8650 — not statistically distinguishable from SPX
- **ShrinkageGMV** vs SPX: z = 1.495, p = 0.1349 — not statistically distinguishable from SPX
- **VolTimed** vs SPX: z = -0.056, p = 0.9556 — not statistically distinguishable from SPX


### 2020-01 to latest (COVID + rate-hike regime)

| Strategy | Annualized Sharpe | Max Drawdown | CVaR (95%, monthly, signed loss) | Avg Monthly Turnover |
|---|---|---|---|---|
| SPX | 0.746 | -23.93% | -9.33% | 0.00% |
| 1/N | 0.755 | -15.83% | -4.96% | 0.00% |
| 60/40 | 0.586 | -20.05% | -6.28% | 0.00% |
| RiskParity | 0.749 | -15.83% | -4.96% | 0.56% |
| ShrinkageGMV | 0.244 | -15.84% | -3.76% | 3.38% |
| VolTimed | 0.717 | -0.72% | -0.42% | 6.56% |


**Statistical significance vs SPX (2020-01 to latest (COVID + rate-hike regime)):**


- **1/N** vs SPX: z = 0.451, p = 0.6520 — not statistically distinguishable from SPX
- **60/40** vs SPX: z = -1.141, p = 0.2537 — not statistically distinguishable from SPX
- **RiskParity** vs SPX: z = 0.432, p = 0.6657 — not statistically distinguishable from SPX
- **ShrinkageGMV** vs SPX: z = -0.859, p = 0.3903 — not statistically distinguishable from SPX
- **VolTimed** vs SPX: z = 4.011, p = 0.0001 — statistically distinguishable better than SPX

