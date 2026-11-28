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
    """Markdown table: Sharpe, max drawdown, CVaR (signed loss), avg turnover per strategy."""
    header = (
        "| Strategy | Annualized Sharpe | Max Drawdown | "
        "CVaR (95%, monthly, signed loss) | Avg Monthly Turnover |\n"
        "|---|---|---|---|---|\n"
    )
    rows = []
    for name, df in backtests.items():
        net = df["net_return"]
        if len(net) < 2:
            # Too little history in this slice (e.g. a sub-period the backtest hasn't
            # reached yet) to estimate a standard deviation; say so explicitly rather than
            # rendering a misleading "nan%" that a reader could misread as a real zero-ish
            # outcome.
            rows.append(f"| {name} | insufficient data | insufficient data | insufficient data | insufficient data |")
            continue
        rf_aligned = rf.reindex(net.index)
        sharpe = annualized_sharpe(net, rf_aligned)
        mdd = max_drawdown(net)
        cvar = historical_cvar(net, level=0.95)
        turnover = float(df["turnover"].mean())
        rows.append(f"| {name} | {sharpe:.3f} | {mdd:.2%} | {cvar:.2%} | {turnover:.2%} |")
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
    """Compute the Deflated Sharpe Ratio inputs for the best-Sharpe strategy among
    `backtests`, per the project's settled convention:

    - `n_trials` = number of strategies compared (`len(backtests)`).
    - `sharpe_variance_across_trials` = sample variance (ddof=1) of every strategy's own
      `annualized_sharpe`.
    - `skew`/`kurtosis` (regular, non-excess convention) = of the best-Sharpe strategy's net
      monthly returns.

    Returns `(best_name, best_sharpe, n_obs, n_trials, variance_across_trials, skew, kurtosis)`.
    """
    sharpes = {
        name: annualized_sharpe(df["net_return"], rf.reindex(df.index))
        for name, df in backtests.items()
    }
    # NaN-safe argmax: a strategy with too little history (NaN Sharpe) must never be
    # preferred over one with a real, finite Sharpe.
    best_name = max(sharpes, key=lambda k: sharpes[k] if np.isfinite(sharpes[k]) else -np.inf)
    best_sharpe = sharpes[best_name]
    n_trials = len(backtests)
    variance_across_trials = float(np.var(list(sharpes.values()), ddof=1))

    best_returns = backtests[best_name]["net_return"]
    n_obs = int(len(best_returns))
    skew = float(scipy_skew(best_returns)) if n_obs else float("nan")
    kurtosis = float(scipy_kurtosis(best_returns, fisher=False)) if n_obs else float("nan")

    return best_name, best_sharpe, n_obs, n_trials, variance_across_trials, skew, kurtosis


def _dsr_section(backtests: dict[str, pd.DataFrame], rf: pd.Series) -> str:
    best_name, best_sharpe, n_obs, n_trials, variance_across_trials, skew, kurtosis = (
        _dsr_inputs_for_period(backtests, rf)
    )
    dsr = deflated_sharpe_ratio(
        sharpe=best_sharpe,
        n_obs=n_obs,
        n_trials=n_trials,
        sharpe_variance_across_trials=variance_across_trials,
        skew=skew,
        kurtosis=kurtosis,
    )
    return (
        f"Best-Sharpe strategy: **{best_name}** "
        f"(Sharpe = {best_sharpe:.3f}, n_obs = {n_obs}, n_trials = {n_trials}, "
        f"skew = {skew:.3f}, kurtosis = {kurtosis:.3f}).\n\n"
        f"Deflated Sharpe Ratio = {dsr:.3f} — the probability that this Sharpe is "
        f"genuinely positive after correcting for having tried {n_trials} strategy "
        "variants and for non-normal returns.\n"
    )


def build_report(backtests: dict[str, pd.DataFrame], rf: pd.Series) -> str:
    """Build the project's markdown report from per-strategy `run_backtest` outputs.

    `backtests` maps strategy name (including `"SPX"`) to a DataFrame with `net_return` and
    `turnover` columns, as produced by `mavt.backtest.run_backtest`. `rf` is the risk-free
    rate series used for Sharpe ratios.

    Sections: (a) full-period stats table, (b) per-strategy JKM test vs. SPX with the fixed
    three-way honest-labelling rule, (c) Deflated Sharpe Ratio for the best-Sharpe strategy
    across all `len(backtests)` strategies compared, (d) the same stats table *and* a JKM
    comparison vs. SPX (same three-way rule), repeated for each of the three fixed
    sub-periods (Global Constraints) — a strategy can be labelled differently in different
    regimes, per DESIGN.md's goal of stating clearly "whether and when" a strategy beats
    SPX, not just a single full-period verdict. The Deflated Sharpe Ratio is *not* repeated
    per sub-period: it corrects for how many strategy variants were tried, which is not a
    regime-dependent concept, and splitting it per sub-period would only starve it of
    observations for no statistical benefit.
    """
    sections = ["# Multi-Asset Vol-Timing — Backtest Report\n"]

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
