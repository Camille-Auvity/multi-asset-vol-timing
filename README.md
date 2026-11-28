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

- VolTimed had the highest full-period excess-return Sharpe ratio: 0.87, against 0.67 for
  SPX. Its max drawdown was -11.8%, against -46.3% for SPX.
- The Jobson-Korkie-Memmel test finds VolTimed **not statistically distinguishable from
  SPX** (z = 0.84, p = 0.40) over the full period. It is also not distinguishable in any
  of the three sub-periods.
- None of the other baselines is distinguishable from SPX over the full period either.
- The only significant labels are for 60/40, and they point in opposite directions in
  different regimes:
  - better than SPX in 2010–19 (p = 0.0004)
  - worse than SPX from 2020 on (p = 0.024)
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
risk-free rate is the 13-week T-bill (`^IRX`). Data is free, from yfinance.

**Strategies** (all rebalanced monthly, all long-only, none levered):

| Name | Weights |
|---|---|
| SPX | 100% SPY (the benchmark) |
| 1/N | 1/3 each of SPY/AGG/GLD |
| 60/40 | 60% SPY / 40% AGG |
| RiskParity | Equal risk contribution from a trailing 36-month sample covariance |
| ShrinkageGMV | Long-only global minimum variance from a trailing 36-month Ledoit-Wolf covariance |
| VolTimed | The treatment, described below |

**VolTimed (per-asset vol-managed sleeves).** Each asset starts at a base weight of 1/3.
That weight is scaled by `target_var_i / realized_var_i,(t-1)`, where the realized variance
is the sum of squared daily log returns over the *previous* month, annualized. Both
variances are in the same annualized units, so the scaling ratio averages about 1. Each
sleeve is capped at 2x its base weight. If the sleeves add up to more than 100% they are
scaled down proportionally, and anything below 100% is held in cash at the T-bill rate.
The strategy cuts risk when an asset has just been volatile and adds it back, up to fully
invested, when it has been calm.

**Costs.** 5 bps per unit of one-way turnover, charged at every monthly rebalance to
every strategy. Weights reset to target every month, and drift within the month is not
modelled.

**Evaluation window.** The rolling baselines need 36 months of trailing data. Each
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
- **`target_var` uses the full sample (disclosed look-ahead).** Each asset's target
  variance is the variance of its monthly returns over the whole downloaded sample. This
  follows Moreira-Muir's convention for the scale constant. It is mild look-ahead on one
  constant per asset: it sets VolTimed's *average* exposure level, not its month-to-month
  timing, which only uses past realized variance. A strictly real-time version would use
  an expanding-window estimate instead.
- **No leverage.** The original Moreira-Muir strategy levers up past 100% in calm
  periods. This version is capped at fully invested: a calm asset's sleeve can grow up to
  2x its base weight, but total exposure can only fall below 100%, never rise above it. A
  levered variant is a possible stretch goal.
- **Simplifications in this first version:**
  - Weights reset to target every month, and drift within the month is ignored.
  - Turnover for each strategy's first month is measured from all cash.
  - The cost model is one flat 5 bps rate, with no market impact and no ETF fees beyond
    what is already in adjusted prices.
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
