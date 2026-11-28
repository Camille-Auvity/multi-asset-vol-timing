# Multi-asset vol-timing

Can a simple, systematic multi-asset allocation beat the S&P 500 on a risk-adjusted
basis, once you account for costs and test honestly? This repo checks that with a
backtest. It extends the Moreira-Muir (2017) volatility-managed-portfolio idea from equity
factors to a small multi-asset universe (equity, bonds, gold). It compares that portfolio
against SPX and four standard baselines, using significance tests rather than eyeballed
Sharpe ratios.

See [`DESIGN.md`](DESIGN.md) for the full spec. The generated results are in
[`results/report.md`](results/report.md).

## Current result (monthly data, 2008-01 to 2026-10, 226 months)

- VolTimed had the highest full-period excess-return Sharpe ratio: 0.92, against 0.67 for
  SPX. Its max drawdown was -11.5%, against -46.3% for SPX.
- The Jobson-Korkie-Memmel test finds VolTimed **not statistically distinguishable from
  SPX** (z = 1.02, p = 0.31) over the full period. It is also not distinguishable in any
  of the three sub-periods.
- None of the other baselines is distinguishable from SPX over the full period either.
- The only significant labels are for 60/40, and they point in opposite directions in
  different regimes:
  - better than SPX in 2010–19 (p = 0.0004)
  - worse than SPX from 2020 on (p = 0.024)
- These numbers use a fully walk-forward `target_var`, a start-of-month risk-free rate,
  per-asset costs, and cost-aware turnover control (see Methodology). Earlier versions used
  a full-sample `target_var` (VolTimed Sharpe 0.87 then). The turnover control
  cut average monthly turnover from 1.83% to 0.99% (RiskParity) and from 2.95% to 1.57%
  (ShrinkageGMV), with Sharpe ratios almost unchanged (0.768 to 0.765, 0.662 to 0.660).
  VolTimed's turnover barely moved (26.4% to 26.1%); its lower costs come mostly from the
  cheaper per-asset rates, and its Sharpe went from 0.91 to 0.92.
- Put plainly: the vol-timed portfolio cut drawdowns sharply. At this sample length, its
  risk-adjusted edge over SPX cannot be told apart from noise.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                          # full test suite, no network needed
python scripts/run_backtest.py     # fetches data (cached under data/cache/), writes results/report.md
```

`run_backtest.py` downloads daily adjusted closes from yfinance from 2004-11-18 (GLD
inception) up to the start of the current month, so the last month in the sample is a
complete one. It caches them as parquet, and later runs reuse the cache.

## Methodology

**Universe.** `SPY` (US equity), `AGG` (US aggregate bonds) and `GLD` (gold). The cash and
risk-free rate is the 13-week T-bill (`^IRX`). Data is free, from yfinance. Each month's
cash return uses the T-bill rate observed at the end of the *previous* month, which is the
rate a cash investor can actually lock in when the month starts. The first downloaded
month has no prior rate, so it is dropped.

**Strategies** (all rebalanced monthly, all long-only, none levered):

| Name | Weights |
|---|---|
| SPX | 100% SPY (the benchmark) |
| 1/N | 1/3 each of SPY/AGG/GLD |
| 60/40 | 60% SPY / 40% AGG |
| RiskParity | Equal risk contribution from a trailing 36-month sample covariance, with a turnover penalty |
| ShrinkageGMV | Long-only global minimum variance from a trailing 36-month Ledoit-Wolf covariance, with a turnover penalty |
| VolTimed | The treatment, described below |

**VolTimed (per-asset vol-managed sleeves).** Each asset starts at a base weight of 1/3.
That weight is scaled by `target_var_i / realized_var_i,(t-1)`, where the realized variance
is the sum of squared daily log returns over the *previous* month, annualized.
`target_var_i` for month t is walk-forward: the expanding-window variance of the asset's
monthly returns from the start of the sample through month t-1, annualized. It never uses
month t or anything later, and it needs at least 24 past months before it is valid. Both
variances are in the same annualized units, so the scaling ratio averages about 1. Each
sleeve is capped at 2x its base weight. If the sleeves add up to more than 100% they are
scaled down proportionally, and anything below 100% is held in cash at the T-bill rate.
The strategy cuts risk when an asset has just been volatile and adds it back, up to fully
invested, when it has been calm.

**Costs.** A per-asset one-way rate, charged on each asset's own turnover at every
monthly rebalance, for every strategy: SPY 2 bps, AGG 3 bps, GLD 5 bps (the equity ETF is
the most liquid, gold the least). Moving into or out of cash is free. Weights reset to
target every month, and drift within the month is not modelled.

**Turnover control.** The course (Uppal, QPM ch. 3.8) gives three ways to handle costs in
portfolio optimization: (1) ignore them when optimizing and deduct them from realized
returns afterwards; (2) add them to a one-period optimization as a penalty on the change
in weights; (3) solve the full dynamic problem (DeMiguel & Uppal 2005), which is out of
scope here. Every strategy pays costs as in (1). On top of that:

- The two optimized baselines use method 2. Each month's objective adds
  `sum_i TC_i * |w_i - w_prev,i|`, where `TC_i` is the asset's one-way cost (decimal) and
  `w_prev` is the strategy's own weights from the previous month, so it only uses past
  information. Inside the optimizer, `TC_i` is the one-way cost divided by an assumed
  12-month holding period. The objective weighs one month of risk improvement, while a
  rebalanced position is held for many months, so the full cost would overweight trading
  costs: unamortized, the two baselines did not trade at all in 80-90% of months. This only
  affects the decision to trade. The backtest still charges the full one-way rate. ShrinkageGMV solves `min w'Sw + sum_i TC_i |w_i - w_prev,i|`. RiskParity adds
  the same term to its equal-risk-contribution objective, measured on the final weights
  and in monthly-variance units, so it now trades exact risk-contribution equality against
  turnover. The L1 term is written as `p_i + m_i` with `w_i - w_prev,i = p_i - m_i` and
  `p_i, m_i >= 0`, which keeps the problem smooth for the solver. Each strategy's first
  month is solved without the penalty. The course calls this method theoretically
  incorrect but easy: it weighs a one-off cost against one month of risk reduction.
- VolTimed's weights come from a formula, not an optimizer, so there is nothing to
  penalize. Instead it uses a 2-percentage-point no-trade band: a sleeve keeps last month's
  weight unless its new target is at least 2 points away, in which case it trades to the
  target exactly. If holding some sleeves while others trade would push total exposure
  above 100%, the held sleeves that sit above their target are traded to it, so the
  no-leverage cap still holds.

**Evaluation window.** The rolling baselines need 36 months of trailing data, and
VolTimed's `target_var` needs 24 (so VolTimed can trade from 2006-11, the rolling baselines
from 2007-11). Each
strategy is backtested over its own full history, and only the results from 2008-01
onward are reported, on identical dates for every strategy. That way the one-time
"buy in from all cash" cost of each strategy's first month falls inside the discarded
warm-up.

**Statistics and the honest-labelling policy.** For each strategy, the report gives the
annualized Sharpe ratio, max drawdown, 95% historical CVaR and average turnover, for the
full period and for three fixed sub-periods:

- GFC: 2008–09
- calm bull: 2010–19
- COVID and rate hikes: 2020 to latest

Each comparison against SPX uses the Jobson-Korkie test with Memmel's (2003) correction.
The Sharpe ratios and the test both use **excess-of-risk-free returns**. Each result
carries its z-stat and p-value and exactly one of three labels:

- "statistically distinguishable better than SPX"
- "statistically distinguishable worse than SPX"
- "not statistically distinguishable from SPX"

The labels use a two-sided 5% threshold. The report never gives a bare yes or no. It also
gives a Deflated Sharpe Ratio (Bailey & López de Prado 2014) for the best strategy
variant. The DSR is computed on monthly-unit Sharpe ratios, and only the non-SPX
strategies count as trials, because SPX is the yardstick rather than a variant that was
tried.

## Limitations

- **Short ETF history.** The sample starts in late 2004 because that is when GLD was
  launched. It contains no pre-2004 regimes, such as the 1970s stagflation or the
  early-1980s rate shock, so all results rest on a single path of under 20 years of reported monthly data. The sub-period tests
  have far fewer observations: the GFC window is only 24 months.
- **`target_var` depends on the early sample.** `target_var` is a walk-forward
  expanding-window estimate, so there is no look-ahead in it. Moreira-Muir instead use a
  full-sample constant, and an earlier version of this repo did too. The trade-off is that
  in the first years of the evaluation window the estimate rests on few months: in
  2008-01 it is based only on 2004-11 to 2007-12, a calm stretch for equities. VolTimed's
  equity sleeve was therefore small going into the GFC, and its GFC results depend on
  that.
- **No leverage.** The original Moreira-Muir strategy levers up past 100% in calm
  periods. This version is capped at fully invested: a calm asset's sleeve can grow up to
  2x its base weight, but total exposure can only fall below 100%, never rise above it. A
  levered variant is a possible stretch goal.
- **Simplifications in this first version:**
  - Weights reset to target every month, and drift within the month is ignored.
  - Turnover for each strategy's first month is measured from all cash.
  - The cost model is a fixed per-asset rate (2/3/5 bps), with no market impact and no
    ETF fees beyond what is already in adjusted prices.
  - The turnover penalty is myopic (method 2 above), not the dynamic optimum, and the
    12-month amortization is an assumption. In this sample it leaves RiskParity's risk
    contributions about 2 points from equal in a typical month (at most about 7), and the
    two optimized baselines skip trading in 30-37% of months.
  - The universe is only three assets.
  - There are no borrowing costs, because the strategies never borrow.
- **Data integrity.** The pipeline stops with an error, rather than continuing silently,
  if a month inside the evaluation window has a missing return, weight or cash rate.
  Gaps in prices *inside* the sample are forward-filled before returns are computed, and
  gaps at the end of the sample are left as missing.

## Repo layout

```
src/mavt/
  data.py        yfinance fetch + parquet cache (prices, risk-free)
  returns.py     daily log returns, monthly returns, monthly realized variance
  vol_timing.py  VolTimed sleeve weights
  strategies.py  1/N, 60/40, risk parity, shrinkage-GMV
  backtest.py    shared cost/turnover backtest loop
  stats.py       Sharpe, drawdown, CVaR, JKM test, deflated Sharpe ratio
  report.py      markdown report with the honest-labelling policy
scripts/run_backtest.py   end-to-end CLI
tests/                    pytest suite (unit + integration invariants)
```
