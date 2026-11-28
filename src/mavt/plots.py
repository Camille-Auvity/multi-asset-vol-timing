"""Output charts for the report (pure visualization, no new numbers).

Every function here takes the same per-strategy data `mavt.report` already consumes (the
`backtests` dict of `run_backtest` outputs, or a strategy's own weights DataFrame), draws one
matplotlib figure, saves it as a PNG to the given path, and returns that path. No statistic
is computed here beyond simple, visual transforms of numbers `mavt.stats`/`mavt.backtest`
already produced (cumulative growth of $1, running drawdown, a stacked weight sum) --
anything that looks numerically off belongs to those modules, not to a chart.

Uses the non-interactive `Agg` backend (no display needed, safe for a headless CLI run).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

# Consistent per-strategy colors across every chart that shows more than one strategy, so a
# reader can track e.g. "VolTimed" by color between the equity-curve and drawdown charts.
# Unknown strategy names (not in this fixed set) fall back to matplotlib's default color cycle.
_STRATEGY_COLORS: dict[str, str] = {
    "SPX": "#4c72b0",
    "1/N": "#dd8452",
    "60/40": "#55a868",
    "RiskParity": "#c44e52",
    "ShrinkageGMV": "#8172b3",
    "VolTimed": "#937860",
}

# Consistent per-asset colors for the exposure stackplots; "Cash" is always the implicit
# residual (1 - weights.sum(axis=1)).
_ASSET_COLORS: dict[str, str] = {
    "SPY": "#4c72b0",
    "AGG": "#55a868",
    "GLD": "#ccb974",
    "Cash": "#b0b0b0",
}

_FIGSIZE = (10, 6)
_DPI = 140


def _strategy_color(name: str, fallback_cycle: list[str], i: int) -> str:
    return _STRATEGY_COLORS.get(name, fallback_cycle[i % len(fallback_cycle)])


def _style_axes(ax: plt.Axes) -> None:
    ax.grid(True, which="major", axis="both", alpha=0.3, linestyle="-", linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _savefig(fig: plt.Figure, out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=_DPI)
    plt.close(fig)
    return out_path


def plot_equity_curves(backtests: dict[str, pd.DataFrame], out_path: Path) -> Path:
    """Cumulative growth of $1 for every strategy in `backtests` (same dict `build_report`
    consumes), on a log-scale y-axis -- the right default given the multi-decade horizon and
    the wide spread between strategies' terminal values."""
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    fallback_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (name, df) in enumerate(backtests.items()):
        growth = (1.0 + df["net_return"]).cumprod()
        ax.plot(
            growth.index, growth.to_numpy(),
            label=name, color=_strategy_color(name, fallback_cycle, i), linewidth=1.6,
        )
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _pos: f"${v:,.2f}"))
    ax.set_title("Cumulative growth of $1")
    ax.set_xlabel("Date")
    ax.set_ylabel("Growth of $1 (log scale)")
    _style_axes(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    return _savefig(fig, out_path)


def plot_drawdowns(backtests: dict[str, pd.DataFrame], out_path: Path) -> Path:
    """Underwater plot: running peak-to-trough drawdown (negative, as a percentage) for every
    strategy in `backtests`, over the same period as `plot_equity_curves`. Meant to make
    VolTimed's much shallower drawdowns visually obvious against SPX."""
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    fallback_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (name, df) in enumerate(backtests.items()):
        cum = (1.0 + df["net_return"]).cumprod()
        drawdown = cum / cum.cummax() - 1.0
        color = _strategy_color(name, fallback_cycle, i)
        ax.plot(drawdown.index, drawdown.to_numpy() * 100.0, label=name, color=color, linewidth=1.4)
        ax.fill_between(drawdown.index, drawdown.to_numpy() * 100.0, 0.0, color=color, alpha=0.08)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title("Drawdowns (underwater plot)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown from prior peak (%)")
    _style_axes(ax)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    return _savefig(fig, out_path)


def _plot_asset_exposure(weights: pd.DataFrame, title: str, out_path: Path) -> Path:
    """Shared stacked-area exposure chart: each asset column in `weights` plus the implicit
    cash residual `1 - weights.sum(axis=1)`, over time."""
    assets = list(weights.columns)
    cash = (1.0 - weights.sum(axis=1)).clip(lower=0.0)
    stacked = pd.concat([weights, cash.rename("Cash")], axis=1)

    fig, ax = plt.subplots(figsize=_FIGSIZE)
    fallback_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = [
        _ASSET_COLORS.get(col, fallback_cycle[i % len(fallback_cycle)])
        for i, col in enumerate(stacked.columns)
    ]
    ax.stackplot(
        stacked.index,
        [stacked[col].to_numpy() for col in stacked.columns],
        labels=list(stacked.columns),
        colors=colors,
        alpha=0.85,
    )
    ax.set_ylim(0.0, 1.05)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Weight")
    _style_axes(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=len(stacked.columns))
    return _savefig(fig, out_path)


def plot_voltimed_exposure(weights: pd.DataFrame, out_path: Path) -> Path:
    """Stacked area chart of VolTimed's actual weights (SPY/AGG/GLD columns) plus the
    implicit cash residual, over time. `weights` should already be sliced to the evaluation
    window, the same way `backtests` is (e.g. `weight_sources["VolTimed"].loc[eval_start:]`).
    Expected to visually show de-risking into cash during volatile periods (2008, 2020)."""
    return _plot_asset_exposure(weights, "VolTimed exposure over time (incl. implicit cash)", out_path)


def plot_risk_parity_exposure(weights: pd.DataFrame, out_path: Path) -> Path:
    """Stacked area chart of RiskParity's SPY/AGG/GLD weights over time, showing it is not a
    flat 1/N line (low-vol bonds carry the largest weight under equal risk contribution)."""
    return _plot_asset_exposure(weights, "RiskParity exposure over time", out_path)


def plot_sharpe_by_period(
    backtests: dict[str, pd.DataFrame],
    rf: pd.Series,
    sub_periods: list[tuple[str, str, str | None]],
    out_path: Path,
) -> Path:
    """Grouped bar chart: annualized (excess-of-rf) Sharpe ratio per strategy, one group of
    bars per period. `sub_periods` is `(label, start, end)` tuples in the same `(start, end)`
    convention as `mavt.report.SUB_PERIODS` (`end=None` means "through the end of the data");
    "Full period" should be included by the caller as one of the entries (or passed alongside
    the full, unsliced `backtests`) if it's wanted as the first group.

    Does not show statistical significance (that's the JKM table, not a bar height) -- this
    is the standard Sharpe-by-strategy-by-regime comparison chart.
    """
    import numpy as np

    from mavt.stats import annualized_sharpe

    strategy_names = list(backtests)
    n_groups = len(sub_periods)
    n_bars = len(strategy_names)

    sharpes = np.full((n_groups, n_bars), np.nan)
    for g, (_label, start, end) in enumerate(sub_periods):
        for b, name in enumerate(strategy_names):
            df = backtests[name]
            sliced = df.loc[start:end] if end is not None else df.loc[start:]
            net = sliced["net_return"]
            if len(net) < 2:
                continue
            rf_aligned = rf.reindex(net.index)
            sharpes[g, b] = annualized_sharpe(net, rf_aligned)

    fig, ax = plt.subplots(figsize=_FIGSIZE)
    fallback_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    group_centers = np.arange(n_groups)
    bar_width = 0.8 / n_bars
    for b, name in enumerate(strategy_names):
        offsets = group_centers + (b - (n_bars - 1) / 2.0) * bar_width
        ax.bar(
            offsets, sharpes[:, b], width=bar_width * 0.95,
            label=name, color=_strategy_color(name, fallback_cycle, b),
        )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(group_centers)
    ax.set_xticklabels([label for label, _s, _e in sub_periods], rotation=15, ha="right")
    ax.set_title("Annualized Sharpe ratio by sub-period")
    ax.set_ylabel("Annualized Sharpe ratio (excess of risk-free)")
    _style_axes(ax)
    ax.legend(loc="best", frameon=False, fontsize=9, ncol=min(n_bars, 3))
    return _savefig(fig, out_path)
