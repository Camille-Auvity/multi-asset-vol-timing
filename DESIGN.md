# Design — Multi-asset volatility-timing portfolio vs SPX / 60-40 / 1-N

Date: 2026-11-28
Working name: `multi-asset-vol-timing` (placeholder — rename freely)

## Intent and why

Personal project for Camille, built on top of the EDHEC "Quantitative Portfolio
Management" (QPM, Uppal) course, to (a) have a standout, defensible piece to show
in quant interviews and (b) genuinely test, for personal curiosity, whether a
systematic allocation can beat the S&P 500 (SPX).

The course (ch.1-2 data/performance, ch.3 Markowitz, ch.4 shrinkage/estimation
error, ch.6 factor models/PCA, ch.7 volatility timing of factors — Moreira-Muir
2017 and its critiques (Cederburg et al., Barroso-Detzel, DeMiguel-Martín-Utrera-
Uppal), ch.8 idiosyncratic risk) is equity-only. A fresh web-literature pass
(2026-11-28) on equity-only extensions — recent factor-timing work (Lehnherr,
Mehta, Nagel, *FAJ* 2025), regime-aware factor timing, tail-risk/low-vol
overlays, SPIVA persistence data — turned up nothing materially more promising
than what the course already covers; it mostly confirms how hard beating SPX
honestly is (SPIVA: 79% of active managers underperformed SPX in 2025). The
multi-asset extension chosen earlier in the conversation stands.

Camille already has a large personal project, **Argus** (`Projet Perso Quant/`),
a pricing/risk platform with its own allocation module (min-variance, max-Sharpe,
frontier, Ledoit-Wolf shrinkage, transaction costs, backtest engine) and an
existing replication of Moreira-Muir Table I. This project is deliberately a
**separate, standalone repo** (not an Argus module), to keep a clean, single-
purpose interview story: "I tested, honestly, whether a systematic multi-asset
strategy can beat the S&P 500." It may reuse Argus's *conventions* (tested,
documented, real data) but not its code or hosting.

## Goals

- Extend ch.7's volatility-timing idea (Moreira-Muir) from single-country
  equity factors to a small multi-asset-class universe (equity, government
  bonds, gold at minimum), using liquid, free-data ETF proxies.
- Build a from-scratch allocation/backtest engine (not imported from Argus)
  covering:
  - Baselines: SPX itself (buy-and-hold benchmark), 1/N, a 60/40 (equity/bond)
    portfolio, an equal-risk-contribution / risk-parity portfolio, and a
    shrinkage-robust min-variance (Ledoit-Wolf) portfolio — i.e. approaches B
    and C from the brainstorming conversation become the comparison set.
  - Treatment: the volatility-timed/vol-managed multi-asset portfolio (primary
    object of study, approach A).
- Run a rigorous, walk-forward, out-of-sample backtest (no look-ahead), with
  realistic transaction costs and turnover, across sub-periods, and report
  Sharpe, max drawdown, CVaR, turnover.
- Guard explicitly against backtest overfitting / data dredging: use a
  significance test on Sharpe differences (Jobson-Korkie-Memmel, from ch.2),
  and since several strategy variants will be compared, report a deflated
  Sharpe ratio (López de Prado) rather than picking the best-looking one.
- Produce a short, honest write-up (README + a results notebook or static
  report) stating clearly whether and when the strategy beats SPX — including
  if the answer is "no, or only in some regimes" per DeMiguel-Garlappi-Uppal's
  own course result that optimized portfolios often lose to 1/N out of sample.

## Non-goals / anti-goals

- Not a live/paper trading system — backtest and research only.
- Not cherry-picking the backtest window or strategy variant to force a
  "beats SPX" headline. A mixed or negative result is an acceptable, even
  desirable, outcome to report (this is an explicit anti-goal: p-hacking).
- Not dependent on Argus code, data cache, or hosting — fully standalone,
  though the quality bar (tests, documented methodology, real data) is the
  same.
- Not using paid/proprietary data — free sources only (yfinance or similar),
  consistent with what Camille already uses.
- Not attempting the full Moreira-Muir 1926-2015 sample — ETF history is
  much shorter; regime coverage (no 1970s stagflation, no pre-2000 period) is
  a stated, accepted limitation, not something to paper over.

## Constraints

- Python, matching course and Argus skillset.
- Free, reproducible data (yfinance-style ETF daily data).
- Backtest start date bounded by the shortest-history ETF in the chosen
  universe (gold/bond ETFs typically start ~2002-2004, much shorter than
  equity index history).
- Scope fits a side project: ETF-level proxies, not futures/roll-yield
  modelling; daily or weekly rebalancing, not intraday.

## Approaches considered (recap)

Discussed and decided earlier in conversation:
- **A — Multi-asset volatility timing** (chosen as the primary/treatment
  strategy): direct extension of ch.7; grounded, low data-mining risk.
- **B — Multi-asset risk parity**: used as a comparison baseline, not the
  main object of study, to honestly reproduce the AQR-vs-Dimensional risk
  parity debate on Camille's own data.
- **C — Shrinkage-robust Markowitz/GMV cross-asset**: used as another
  comparison baseline, stress-testing ch.4's DeMiguel-Garlappi-Uppal result
  in a cross-asset setting.
- **D — Multi-asset factor/parametric policy** (ch.6 momentum/carry/value
  across asset classes): explicitly out of scope for this project; noted as
  a possible future extension, not to be built now.

## Decided

- Standalone repo, separate from Argus (Camille's call).
- Direction A as primary strategy, B and C folded in as benchmarks within the
  same backtest rather than as separate projects (Camille's call, confirming
  the brainstorming recommendation).
- **Mechanics of A — per-asset vol-managed sleeves** (Camille's call, after a
  builder-check pass flagged three materially different ways to extend
  Moreira-Muir to multi-asset): each asset (equity, bonds, gold) is scaled
  individually by `target_vol / trailing_realized_vol`, then the vol-scaled
  sleeves are combined at fixed (e.g. equal) weights. This is the most
  literal analog of Moreira-Muir's per-factor scaling — each "factor" becomes
  an asset class — and it keeps the clearest conceptual separation from
  benchmarks B (risk parity) and C (shrinkage min-variance), which would
  otherwise start to overlap with a portfolio-level or in-optimizer version
  of the same idea.
- **No leverage, no shorting** (my call, settled without asking — a sensible
  default that doesn't change the project's identity): the vol-managed
  sleeves are capped so total invested exposure never exceeds 100% (the
  signal scales exposure down in high-vol regimes and up to, but not past,
  fully invested in low-vol regimes). This avoids modelling margin/borrowing
  costs, which fits the "scope fits a side project" constraint. A fully
  Moreira-Muir-faithful version would allow leverage past 100% in calm
  periods; that's noted here as a possible stretch goal, not the MVP.
- **Reporting an inconclusive result** (my call, settled without asking —
  this affects write-up policy, not what gets built): no strategy comparison
  is reported as a bare "beats/doesn't beat SPX." Every comparison reports
  the Sharpe difference, the Jobson-Korkie-Memmel p-value/confidence
  interval, and the deflated Sharpe ratio across the full set of variants
  tried, broken down by sub-period/regime. Results are labelled "statistically
  distinguishable better," "statistically distinguishable worse," or "not
  statistically distinguishable" — never forced into a yes/no — which is the
  direct, literal expression of the anti-p-hacking anti-goal already in this
  document. Flagged here so Camille can override if a different reporting
  convention is preferred.

## Left to the builder

- Exact ETF universe/tickers (e.g. equity: SPY; bonds: IEF or AGG/TLT; gold:
  GLD; optional stretch: international equity/EM, credit).
- Exact rebalancing frequency (daily vol estimate, monthly rebalance is the
  natural default, matching Moreira-Muir's monthly convention).
- Exact backtest start date and walk-forward window lengths.
- Repo structure, test framework, and report format (README + notebook vs.
  a small static HTML report).
- Whether the multi-asset universe stays at 3 assets (equity/bond/gold) for
  the MVP or is widened; MVP-first is the default unless stated otherwise.
