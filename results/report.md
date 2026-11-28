# Multi-Asset Vol-Timing — Backtest Report

## Methodology & limitations

- **Universe:** SPY, AGG, GLD (US equity / US aggregate bonds / gold ETFs), monthly rebalancing; cash earns the 13-week T-bill rate (`^IRX`), using each month's rate as observed at the end of the prior month (the rate known when the month starts, not its own month-end yield). SPX = 100% SPY.
- **No leverage, no shorting:** every strategy is long-only with total invested exposure capped at 100%; any uninvested residual (VolTimed only) sits in cash at the risk-free rate.
- **VolTimed:** per-asset sleeves, base weight 1/N each, scaled by `target_var / prior-month realized variance`, each sleeve capped at 2x base, then scaled down if the total exceeds 100%.
- **target_var convention (walk-forward, no look-ahead):** each sleeve's `target_var` for month t is the expanding-window variance of that asset's monthly returns through month t-1 only (annualized), so both the scale constant and the timing signal use only data available at the start of month t. It needs 24 past months before it is valid, a 24-month warm-up that ends well before the reported track record starts.
- **Costs:** per-asset one-way rates (SPY 2 bps, AGG 3 bps, GLD 5 bps) per unit of that asset's own one-way turnover, charged at every monthly rebalance to every strategy; the cash leg is free (no intra-month drift modelled).
- **Turnover penalty (RiskParity, ShrinkageGMV):** a transaction-cost-aware penalty, method 2 of the three in the course's treatment of costs in optimization (Uppal, QPM ch. 3.8): each month's objective adds `sum_i TC_i * |w_i - w_prev,i|`, with w_prev the strategy's own previous-month weights, so a trade is made only when the risk improvement pays for its cost. TC_i is the asset's one-way cost amortized over an assumed 12-month holding period (cost / 12, as a decimal): the objective weighs one month of risk improvement, while a rebalanced position is held for many months, so the unamortized cost would overweight trading costs and freeze the weights. This only shapes the trade decision; the full one-way rate is what is charged. GMV solves `min w'Sw + sum_i TC_i |w_i - w_prev,i|`; RiskParity adds the same term to the ERC log-barrier objective, expressed in monthly-variance units, so its weights trade exact risk-contribution equality against turnover. The first month of each strategy is solved unpenalized. The penalty remains myopic, which the course flags as theoretically incorrect but practical.
- **No-trade band (VolTimed):** VolTimed's weights are closed-form, so there is no objective to penalize; as a practical analog, a sleeve keeps last month's weight unless its new target differs from it by at least 2 percentage points, in which case it trades to the target exactly. If holding some sleeves while others trade would push total exposure past 100%, the held sleeves above their target are traded to it, so the no-leverage cap always holds.
- **Warm-up:** risk parity and shrinkage-GMV need a 36-month trailing covariance, so the reported track record starts only after that warm-up, on the same dates for every strategy.
- **Significance:** Sharpe ratios *and* the Jobson-Korkie-Memmel tests both use excess-of-risk-free returns; labels use a 5% two-sided threshold. The Deflated Sharpe Ratio uses monthly-unit Sharpes and counts only the non-SPX strategies as trials.
- **Limitations:** ETF history starts in late 2004 (GLD inception), so the sample has no pre-2004 regimes (e.g. no 1970s-style stagflation); results are a single historical path of monthly data, and sub-period tests rest on far fewer observations than the full-period ones.

## Charts

![Cumulative growth of $1](plots/equity_curves.png)

![Drawdowns](plots/drawdowns.png)

![VolTimed exposure over time](plots/voltimed_exposure.png)

![RiskParity exposure over time](plots/risk_parity_exposure.png)

![Annualized Sharpe ratio by sub-period](plots/sharpe_by_period.png)

## Full-period performance

| Strategy | Annualized Sharpe | Max Drawdown | CVaR (95%, monthly, signed loss) | Avg Monthly Turnover | Avg Monthly Cost |
|---|---|---|---|---|---|
| SPX | 0.667 | -46.32% | -9.72% | 0.00% | 0.00 bps |
| 1/N | 0.738 | -18.71% | -5.16% | 0.00% | 0.00 bps |
| 60/40 | 0.681 | -29.69% | -6.28% | 0.00% | 0.00 bps |
| RiskParity | 0.765 | -15.22% | -3.81% | 0.99% | 0.03 bps |
| ShrinkageGMV | 0.660 | -15.63% | -3.61% | 1.57% | 0.05 bps |
| VolTimed | 0.917 | -11.50% | -3.28% | 26.05% | 0.88 bps |


## Statistical significance vs SPX (Jobson-Korkie-Memmel, full period)

- **1/N** vs SPX: z = 0.377, p = 0.7061 — not statistically distinguishable from SPX
- **60/40** vs SPX: z = 0.322, p = 0.7473 — not statistically distinguishable from SPX
- **RiskParity** vs SPX: z = 0.499, p = 0.6174 — not statistically distinguishable from SPX
- **ShrinkageGMV** vs SPX: z = -0.034, p = 0.9730 — not statistically distinguishable from SPX
- **VolTimed** vs SPX: z = 1.018, p = 0.3089 — not statistically distinguishable from SPX


## Deflated Sharpe Ratio (full period)

Best-Sharpe strategy variant (SPX benchmark excluded from the trial set): **VolTimed** (annualized Sharpe = 0.917, i.e. monthly Sharpe = 0.265; n_obs = 226 months, n_trials = 5, skew = 0.237, kurtosis = 2.960).

Deflated Sharpe Ratio = 1.000 — the probability that this Sharpe is genuinely positive after correcting for having tried 5 strategy variants and for non-normal returns (computed on monthly-unit Sharpe ratios, consistent with the monthly observation count).


## Sub-period breakdown


### 2008-01 to 2009-12 (GFC)

| Strategy | Annualized Sharpe | Max Drawdown | CVaR (95%, monthly, signed loss) | Avg Monthly Turnover | Avg Monthly Cost |
|---|---|---|---|---|---|
| SPX | -0.394 | -46.32% | -13.63% | 0.00% | 0.00 bps |
| 1/N | 0.274 | -18.71% | -7.55% | 0.00% | 0.00 bps |
| 60/40 | -0.242 | -29.69% | -8.85% | 0.00% | 0.00 bps |
| RiskParity | 0.344 | -12.06% | -5.05% | 1.72% | 0.05 bps |
| ShrinkageGMV | 0.425 | -10.98% | -4.75% | 2.83% | 0.09 bps |
| VolTimed | 0.795 | -4.55% | -2.48% | 17.05% | 0.61 bps |


**Statistical significance vs SPX (2008-01 to 2009-12 (GFC)):**


- **1/N** vs SPX: z = 1.198, p = 0.2309 — not statistically distinguishable from SPX
- **60/40** vs SPX: z = 1.312, p = 0.1895 — not statistically distinguishable from SPX
- **RiskParity** vs SPX: z = 1.404, p = 0.1603 — not statistically distinguishable from SPX
- **ShrinkageGMV** vs SPX: z = 1.708, p = 0.0876 — not statistically distinguishable from SPX
- **VolTimed** vs SPX: z = 1.459, p = 0.1445 — not statistically distinguishable from SPX


### 2010-01 to 2019-12 (calm bull)

| Strategy | Annualized Sharpe | Max Drawdown | CVaR (95%, monthly, signed loss) | Avg Monthly Turnover | Avg Monthly Cost |
|---|---|---|---|---|---|
| SPX | 1.036 | -16.22% | -7.18% | 0.00% | 0.00 bps |
| 1/N | 0.927 | -8.19% | -3.67% | 0.00% | 0.00 bps |
| 60/40 | 1.232 | -8.21% | -4.01% | 0.00% | 0.00 bps |
| RiskParity | 1.334 | -3.95% | -2.04% | 0.73% | 0.02 bps |
| ShrinkageGMV | 1.419 | -3.53% | -1.99% | 1.15% | 0.04 bps |
| VolTimed | 1.003 | -8.27% | -2.81% | 25.03% | 0.83 bps |


**Statistical significance vs SPX (2010-01 to 2019-12 (calm bull)):**


- **1/N** vs SPX: z = -0.358, p = 0.7201 — not statistically distinguishable from SPX
- **60/40** vs SPX: z = 3.543, p = 0.0004 — statistically distinguishable better than SPX
- **RiskParity** vs SPX: z = 0.926, p = 0.3542 — not statistically distinguishable from SPX
- **ShrinkageGMV** vs SPX: z = 1.254, p = 0.2097 — not statistically distinguishable from SPX
- **VolTimed** vs SPX: z = -0.092, p = 0.9271 — not statistically distinguishable from SPX


### 2020-01 to latest (COVID + rate-hike regime)

| Strategy | Annualized Sharpe | Max Drawdown | CVaR (95%, monthly, signed loss) | Avg Monthly Turnover | Avg Monthly Cost |
|---|---|---|---|---|---|
| SPX | 0.747 | -23.93% | -9.33% | 0.00% | 0.00 bps |
| 1/N | 0.758 | -15.83% | -4.96% | 0.00% | 0.00 bps |
| 60/40 | 0.588 | -20.05% | -6.28% | 0.00% | 0.00 bps |
| RiskParity | 0.586 | -15.22% | -4.19% | 1.16% | 0.04 bps |
| ShrinkageGMV | 0.228 | -15.63% | -3.76% | 1.80% | 0.05 bps |
| VolTimed | 0.858 | -11.50% | -3.76% | 30.18% | 1.03 bps |


**Statistical significance vs SPX (2020-01 to latest (COVID + rate-hike regime)):**


- **1/N** vs SPX: z = 0.040, p = 0.9677 — not statistically distinguishable from SPX
- **60/40** vs SPX: z = -2.256, p = 0.0241 — statistically distinguishable worse than SPX
- **RiskParity** vs SPX: z = -0.532, p = 0.5944 — not statistically distinguishable from SPX
- **ShrinkageGMV** vs SPX: z = -1.621, p = 0.1051 — not statistically distinguishable from SPX
- **VolTimed** vs SPX: z = 0.307, p = 0.7588 — not statistically distinguishable from SPX

