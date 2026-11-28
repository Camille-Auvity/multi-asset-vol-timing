"""Markdown report builder.

Turns the Task 6 stats functions into the project's actual written conclusions about each
strategy. The one hard rule (Global Constraints, "Reporting policy"): no strategy-vs-SPX
comparison is ever rendered as a bare "beats"/"loses to" SPX. Every such claim carries the
Jobson-Korkie-Memmel z-stat and p-value alongside one of exactly three labels:

- "statistically distinguishable better than SPX"  (p < 0.05, strategy ahead)
- "statistically distinguishable worse than SPX"    (p < 0.05, strategy behind)
- "not statistically distinguishable from SPX"      (p >= 0.05, either direction)

This module only composes markdown from `mavt.stats` and `mavt.backtest` outputs; it does no
backtesting or plotting of its own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import skew as scipy_skew

from mavt.returns import MONTHS_PER_YEAR
from mavt.stats import (
    annualized_sharpe,
    deflated_sharpe_ratio,
    historical_cvar,
    jkm_sharpe_diff_test,
    max_drawdown,
)

SPX_KEY = "SPX"

# Sub-periods for the regime breakdown (Global Constraints): GFC, calm bull, COVID + rate-hike
# regime through the latest available month. `end=None` means "through the end of the data".
SUB_PERIODS: list[tuple[str, str, str | None]] = [
    ("2008-01 to 2009-12 (GFC)", "2008-01-01", "2009-12-31"),
    ("2010-01 to 2019-12 (calm bull)", "2010-01-01", "2019-12-31"),
    ("2020-01 to latest (COVID + rate-hike regime)", "2020-01-01", None),
]

# Two-sided significance threshold for the honest-labelling policy.
_P_THRESHOLD = 0.05

# Below this many paired (same-date) observations between a strategy and SPX, a JKM
# comparison is not run at all: `jkm_sharpe_diff_test` itself already treats n<2 as
# degenerate and returns (0.0, 1.0), but silently rendering that as "not statistically
# distinguishable from SPX" would misleadingly imply a real (if null) comparison was made
# when in fact there was no data to compare (e.g. a strategy whose warm-up hasn't cleared
# yet in this sub-period). Matches the same threshold used for the stats table.
_MIN_JKM_OBS = 2


def _label_vs_spx(z: float, p: float) -> str:
    """The fixed three-way honest-labelling rule for a strategy vs. SPX.

    `z`/`p` come from `jkm_sharpe_diff_test(strategy_returns, spx_returns)` (strategy first,
    SPX second), so a positive `z` means the strategy's Sharpe is ahead of SPX's.
    """
    if p < _P_THRESHOLD:
        if z > 0:
            return "statistically distinguishable better than SPX"
        return "statistically distinguishable worse than SPX"
    return "not statistically distinguishable from SPX"


def _slice_period(df: pd.DataFrame, start: str, end: str | None) -> pd.DataFrame:
    return df.loc[start:end] if end is not None else df.loc[start:]


def _stats_table(backtests: dict[str, pd.DataFrame], rf: pd.Series) -> str:
    """Markdown table: Sharpe, max drawdown, CVaR (signed loss), avg turnover and avg cost
    (in bps of NAV per month, from `run_backtest`'s `cost` column; "n/a" if absent) per
    strategy."""
    header = (
        "| Strategy | Annualized Sharpe | Max Drawdown | "
        "CVaR (95%, monthly, signed loss) | Avg Monthly Turnover | Avg Monthly Cost |\n"
        "|---|---|---|---|---|---|\n"
    )
    rows = []
    for name, df in backtests.items():
        net = df["net_return"]
        if len(net) < 2:
            # Too little history in this slice (e.g. a sub-period the backtest hasn't
            # reached yet) to estimate a standard deviation; say so explicitly rather than
            # rendering a misleading "nan%" that a reader could misread as a real zero-ish
            # outcome.
            rows.append(
                f"| {name} | insufficient data | insufficient data | insufficient data | "
                "insufficient data | insufficient data |"
            )
            continue
        rf_aligned = rf.reindex(net.index)
        sharpe = annualized_sharpe(net, rf_aligned)
        mdd = max_drawdown(net)
        cvar = historical_cvar(net, level=0.95)
        turnover = float(df["turnover"].mean())
        cost = f"{float(df['cost'].mean()) * 1e4:.2f} bps" if "cost" in df else "n/a"
        rows.append(
            f"| {name} | {sharpe:.3f} | {mdd:.2%} | {cvar:.2%} | {turnover:.2%} | {cost} |"
        )
    return header + "\n".join(rows) + "\n"


def _jkm_section(backtests: dict[str, pd.DataFrame], rf: pd.Series) -> str:
    """Per-strategy JKM comparison vs. SPX, each line carrying the exact three-way label.

    The test runs on excess-of-`rf` returns for both legs (the same convention as the
    Sharpe column of `_stats_table`), so a "better"/"worse" label always agrees in sign with
    the Sharpe difference shown in the table.

    `backtests` may already be sliced to a sub-period, in which case this compares each
    strategy against SPX *within that slice only* (so a strategy can be labelled
    differently in different sub-periods — regime-dependent significance, not one
    blanket full-period verdict repeated everywhere). A strategy with fewer than
    `_MIN_JKM_OBS` paired observations against SPX in this slice (e.g. its warm-up hasn't
    cleared yet within this sub-period) gets an explicit "insufficient data" line instead
    of a spurious (if technically non-crashing) significance verdict.
    """
    if SPX_KEY not in backtests:
        return "_No `SPX` series present; JKM comparison skipped._\n"

    spx_net = backtests[SPX_KEY]["net_return"]
    lines = []
    for name, df in backtests.items():
        if name == SPX_KEY:
            continue
        strat_net = df["net_return"]
        paired_a, paired_b = strat_net.align(spx_net, join="inner")
        n_paired = int((paired_a.notna() & paired_b.notna()).sum())
        if n_paired < _MIN_JKM_OBS:
            lines.append(
                f"- **{name}** vs SPX: insufficient data for a JKM comparison in this "
                f"period (n = {n_paired} paired observations)."
            )
            continue
        z, p = jkm_sharpe_diff_test(strat_net, spx_net, rf)
        label = _label_vs_spx(z, p)
        lines.append(f"- **{name}** vs SPX: z = {z:.3f}, p = {p:.4f} — {label}")
    return "\n".join(lines) + "\n"


def _dsr_inputs_for_period(
    backtests: dict[str, pd.DataFrame], rf: pd.Series
) -> tuple[str, float, int, int, float, float, float]:
    """Compute the Deflated Sharpe Ratio inputs for the best-Sharpe strategy *variant*.

    The DSR corrects for having searched over several strategy variants, so the trial set is
    every strategy in `backtests` **except the `SPX` benchmark**: SPX is the fixed yardstick
    every variant is compared against, not a variant that was tried and could have been
    selected. (If `SPX` is the only entry, it is used as the sole trial.)

    - `n_trials` = number of non-SPX strategies.
    - `sharpe_variance_across_trials` = sample variance (ddof=1) of those strategies'
      `annualized_sharpe` (0.0 with fewer than two trials).
    - `skew`/`kurtosis` (regular, non-excess convention) = of the best-Sharpe trial's net
      monthly returns.

    Sharpe ratios and their cross-trial variance are returned **annualized** (for display);
    `_dsr_section` de-annualizes them before calling `deflated_sharpe_ratio`, whose standard
    error is in per-observation (monthly) units, consistent with `n_obs` monthly returns.

    Returns `(best_name, best_sharpe, n_obs, n_trials, variance_across_trials, skew, kurtosis)`.
    """
    trial_names = [name for name in backtests if name != SPX_KEY] or list(backtests)
    sharpes = {
        name: annualized_sharpe(backtests[name]["net_return"], rf.reindex(backtests[name].index))
        for name in trial_names
    }
    # NaN-safe argmax: a strategy with too little history (NaN Sharpe) must never be
    # preferred over one with a real, finite Sharpe.
    best_name = max(sharpes, key=lambda k: sharpes[k] if np.isfinite(sharpes[k]) else -np.inf)
    best_sharpe = sharpes[best_name]
    n_trials = len(trial_names)
    variance_across_trials = (
        float(np.var(list(sharpes.values()), ddof=1)) if n_trials >= 2 else 0.0
    )

    best_returns = backtests[best_name]["net_return"]
    n_obs = int(len(best_returns))
    skew = float(scipy_skew(best_returns)) if n_obs else float("nan")
    kurtosis = float(scipy_kurtosis(best_returns, fisher=False)) if n_obs else float("nan")

    return best_name, best_sharpe, n_obs, n_trials, variance_across_trials, skew, kurtosis


def _dsr_section(backtests: dict[str, pd.DataFrame], rf: pd.Series) -> str:
    best_name, best_sharpe, n_obs, n_trials, variance_across_trials, skew, kurtosis = (
        _dsr_inputs_for_period(backtests, rf)
    )
    # De-annualize: the Mertens/PSR standard error inside `deflated_sharpe_ratio` is for a
    # per-period Sharpe estimated from `n_obs` per-period (monthly) returns. An annualized
    # Sharpe is sqrt(12) x the monthly one, so its cross-trial variance is 12 x larger.
    monthly_sharpe = best_sharpe / np.sqrt(MONTHS_PER_YEAR)
    monthly_variance_across_trials = variance_across_trials / MONTHS_PER_YEAR
    dsr = deflated_sharpe_ratio(
        sharpe=monthly_sharpe,
        n_obs=n_obs,
        n_trials=n_trials,
        sharpe_variance_across_trials=monthly_variance_across_trials,
        skew=skew,
        kurtosis=kurtosis,
    )
    return (
        f"Best-Sharpe strategy variant (SPX benchmark excluded from the trial set): "
        f"**{best_name}** (annualized Sharpe = {best_sharpe:.3f}, i.e. monthly Sharpe = "
        f"{monthly_sharpe:.3f}; n_obs = {n_obs} months, n_trials = {n_trials}, "
        f"skew = {skew:.3f}, kurtosis = {kurtosis:.3f}).\n\n"
        f"Deflated Sharpe Ratio = {dsr:.3f} — the probability that this Sharpe is "
        f"genuinely positive after correcting for having tried {n_trials} strategy "
        "variants and for non-normal returns (computed on monthly-unit Sharpe ratios, "
        "consistent with the monthly observation count).\n"
    )


def _format_cost_schedule(cost_bps: float | pd.Series) -> str:
    """`5 bps` for a uniform rate, `SPY 2 bps, AGG 3 bps, GLD 5 bps` for a per-ticker one."""
    if isinstance(cost_bps, pd.Series):
        return ", ".join(f"{ticker} {rate:g} bps" for ticker, rate in cost_bps.items())
    return f"{cost_bps:g} bps"


def _costs_line(cost_bps: float | pd.Series) -> str:
    if isinstance(cost_bps, pd.Series):
        return (
            f"- **Costs:** per-asset one-way rates ({_format_cost_schedule(cost_bps)}) per "
            "unit of that asset's own one-way turnover, charged at every monthly rebalance to "
            "every strategy; the cash leg is free (no intra-month drift modelled).\n"
        )
    return (
        f"- **Costs:** {_format_cost_schedule(cost_bps)} per unit of one-way turnover, charged "
        "at every monthly rebalance to every strategy (no intra-month drift modelled).\n"
    )


def _turnover_control_lines(
    turnover_penalty: bool, no_trade_band: float | None, penalty_holding_months: float = 12.0
) -> str:
    lines = ""
    if turnover_penalty:
        lines += (
            "- **Turnover penalty (RiskParity, ShrinkageGMV):** a transaction-cost-aware "
            "penalty, method 2 of the three in the course's treatment of costs in "
            "optimization (Uppal, QPM ch. 3.8): each month's objective adds "
            "`sum_i TC_i * |w_i - w_prev,i|`, with w_prev the strategy's own previous-month "
            "weights, so a trade is made only when the risk improvement pays for its cost. "
            f"TC_i is the asset's one-way cost amortized over an assumed {penalty_holding_months:g}"
            f"-month holding period (cost / {penalty_holding_months:g}, as a decimal): the "
            "objective weighs one month of risk improvement, while a rebalanced position is "
            "held for many months, so the unamortized cost would overweight trading costs and "
            "freeze the weights. This only shapes the trade decision; the full one-way rate "
            "is what is charged. GMV solves `min w'Sw + sum_i TC_i |w_i - w_prev,i|`; "
            "RiskParity adds the same term to the ERC log-barrier objective, expressed in "
            "monthly-variance units, so its weights trade exact risk-contribution equality "
            "against turnover. The first month of each strategy is solved unpenalized. The "
            "penalty remains myopic, which the course flags as theoretically incorrect but "
            "practical.\n"
        )
    if no_trade_band:
        lines += (
            f"- **No-trade band (VolTimed):** VolTimed's weights are closed-form, so there is "
            f"no objective to penalize; as a practical analog, a sleeve keeps last month's "
            f"weight unless its new target differs from it by at least "
            f"{no_trade_band * 100:g} percentage points, in which case it trades to the "
            "target exactly. If holding some sleeves while others trade would push total "
            "exposure past 100%, the held sleeves above their target are traded to it, so "
            "the no-leverage cap always holds.\n"
        )
    return lines


def _methodology_section(
    universe: tuple[str, ...],
    cost_bps: float | pd.Series,
    warmup_months: int,
    target_var_min_months: int,
    turnover_penalty: bool = False,
    no_trade_band: float | None = None,
    penalty_holding_months: float = 12.0,
) -> str:
    """Short, fixed disclosure of the conventions every number below depends on."""
    return (
        f"- **Universe:** {', '.join(universe)} (US equity / US aggregate bonds / gold ETFs), "
        "monthly rebalancing; cash earns the 13-week T-bill rate (`^IRX`), using each "
        "month's rate as observed at the end of the prior month (the rate known when the "
        "month starts, not its own month-end yield). SPX = 100% SPY.\n"
        "- **No leverage, no shorting:** every strategy is long-only with total invested "
        "exposure capped at 100%; any uninvested residual (VolTimed only) sits in cash at "
        "the risk-free rate.\n"
        "- **VolTimed:** per-asset sleeves, base weight 1/N each, scaled by "
        "`target_var / prior-month realized variance`, each sleeve capped at 2x base, then "
        "scaled down if the total exceeds 100%.\n"
        "- **target_var convention (walk-forward, no look-ahead):** each sleeve's "
        "`target_var` for month t is the expanding-window variance of that asset's monthly "
        "returns through month t-1 only (annualized), so both the scale constant and the "
        "timing signal use only data available at the start of month t. It needs "
        f"{target_var_min_months} past months before it is valid, a {target_var_min_months}"
        "-month warm-up that ends well before the reported track record starts.\n"
        + _costs_line(cost_bps)
        + _turnover_control_lines(turnover_penalty, no_trade_band, penalty_holding_months)
        + f"- **Warm-up:** risk parity and shrinkage-GMV need a {warmup_months}-month trailing "
        "covariance, so the reported track record starts only after that warm-up, on the "
        "same dates for every strategy.\n"
        "- **Significance:** Sharpe ratios *and* the Jobson-Korkie-Memmel tests both use "
        "excess-of-risk-free returns; labels use a 5% two-sided threshold. The Deflated "
        "Sharpe Ratio uses monthly-unit Sharpes and counts only the non-SPX strategies as "
        "trials.\n"
        "- **Limitations:** ETF history starts in late 2004 (GLD inception), so the sample "
        "has no pre-2004 regimes (e.g. no 1970s-style stagflation); results are a single "
        "historical path of monthly data, and sub-period tests rest on far fewer "
        "observations than the full-period ones.\n"
    )


def build_report(
    backtests: dict[str, pd.DataFrame],
    rf: pd.Series,
    *,
    universe: tuple[str, ...] = ("SPY", "AGG", "GLD"),
    cost_bps: float | pd.Series = 5.0,
    turnover_penalty: bool = False,
    no_trade_band: float | None = None,
    penalty_holding_months: float = 12.0,
    warmup_months: int = 36,
    target_var_min_months: int = 24,
) -> str:
    """Build the project's markdown report from per-strategy `run_backtest` outputs.

    `backtests` maps strategy name (including `"SPX"`) to a DataFrame with `net_return` and
    `turnover` columns, as produced by `mavt.backtest.run_backtest`. `rf` is the risk-free
    rate series used for Sharpe ratios. `universe`, `cost_bps`, `warmup_months` and
    `target_var_min_months` only feed
    the "Methodology & limitations" disclosure at the top of the report (defaults are the
    project's settled conventions).

    Sections: (a) full-period stats table, (b) per-strategy JKM test vs. SPX with the fixed
    three-way honest-labelling rule, (c) Deflated Sharpe Ratio for the best-Sharpe strategy
    variant across the non-SPX strategies compared (SPX is the benchmark, not a trial), (d) the same stats table *and* a JKM
    comparison vs. SPX (same three-way rule), repeated for each of the three fixed
    sub-periods (Global Constraints) — a strategy can be labelled differently in different
    regimes, per DESIGN.md's goal of stating clearly "whether and when" a strategy beats
    SPX, not just a single full-period verdict. The Deflated Sharpe Ratio is *not* repeated
    per sub-period: it corrects for how many strategy variants were tried, which is not a
    regime-dependent concept, and splitting it per sub-period would only starve it of
    observations for no statistical benefit.
    """
    sections = ["# Multi-Asset Vol-Timing — Backtest Report\n"]

    sections.append("## Methodology & limitations\n")
    sections.append(
        _methodology_section(
            tuple(universe), cost_bps, warmup_months, target_var_min_months,
            turnover_penalty=turnover_penalty,
            no_trade_band=no_trade_band,
            penalty_holding_months=penalty_holding_months,
        )
    )

    sections.append("## Charts\n")
    sections.append(
        "![Cumulative growth of $1](plots/equity_curves.png)\n\n"
        "![Drawdowns](plots/drawdowns.png)\n\n"
        "![VolTimed exposure over time](plots/voltimed_exposure.png)\n\n"
        "![RiskParity exposure over time](plots/risk_parity_exposure.png)\n\n"
        "![Annualized Sharpe ratio by sub-period](plots/sharpe_by_period.png)\n"
    )

    sections.append("## Full-period performance\n")
    sections.append(_stats_table(backtests, rf))

    sections.append("\n## Statistical significance vs SPX (Jobson-Korkie-Memmel, full period)\n")
    sections.append(_jkm_section(backtests, rf))

    sections.append("\n## Deflated Sharpe Ratio (full period)\n")
    sections.append(_dsr_section(backtests, rf))

    sections.append("\n## Sub-period breakdown\n")
    for label, start, end in SUB_PERIODS:
        period_backtests = {name: _slice_period(df, start, end) for name, df in backtests.items()}
        sections.append(f"\n### {label}\n")
        sections.append(_stats_table(period_backtests, rf))
        sections.append(f"\n**Statistical significance vs SPX ({label}):**\n\n")
        sections.append(_jkm_section(period_backtests, rf))

    return "\n".join(sections) + "\n"
