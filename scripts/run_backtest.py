"""End-to-end CLI script: wires every `mavt` module into the project's actual report.

Pipeline: `data` (fetch prices/risk-free) -> `returns`/`vol_timing` (daily -> monthly
returns, realized variance, vol-timed sleeve weights) -> `strategies` (static and
rolling baseline weight sources) -> `backtest.run_backtest` (one run per strategy,
over that strategy's own full available history) -> `report.build_report`.

No new statistics, optimization, or data-fetching logic lives here -- every
computation beyond plain composition belongs to an earlier module.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from mavt import data
from mavt.backtest import run_backtest
from mavt.plots import (
    plot_drawdowns,
    plot_equity_curves,
    plot_risk_parity_exposure,
    plot_sharpe_by_period,
    plot_voltimed_exposure,
)
from mavt.report import SUB_PERIODS, build_report
from mavt.returns import (
    MONTHS_PER_YEAR,
    daily_log_returns,
    monthly_realized_variance,
    monthly_returns,
)
from mavt.strategies import (
    equal_weight,
    risk_parity_weights,
    shrinkage_gmv_weights,
    sixty_forty,
)
from mavt.vol_timing import vol_timed_weights

# Where the pipeline writes output charts, relative to the current working directory (same
# convention as the default `results/report.md` path).
PLOTS_DIR = Path("results/plots")

# Universe (MVP, Global Constraints): equity = SPY, bonds = AGG, gold = GLD.
UNIVERSE = ["SPY", "AGG", "GLD"]

# Trailing window for the risk-parity / shrinkage-GMV baselines (Task 4 default).
WARMUP_WINDOW = 36

# Minimum number of past monthly returns before the walk-forward (expanding-window)
# `target_var` is considered valid. Smaller than WARMUP_WINDOW because it is a univariate
# variance, not a full covariance matrix.
TARGET_VAR_MIN_MONTHS = 24

# One-way transaction cost per asset, in basis points, charged on each asset's own turnover
# for every strategy. Ordered by liquidity: the equity ETF is cheapest to trade, the bond ETF
# a little dearer, the gold ETF dearest. The cash leg is free.
ASSET_COST_BPS = pd.Series({"SPY": 2.0, "AGG": 3.0, "GLD": 5.0})

# VolTimed no-trade band, in weight units (2 percentage points): a sleeve keeps last month's
# weight unless its new target is at least this far away. VolTimed is closed-form, not an
# optimizer, so this stands in for the cost penalty applied to the two optimized baselines.
NO_TRADE_BAND = 0.02

# Holding period (months) over which the turnover penalty of RiskParity / ShrinkageGMV
# amortizes each trade's one-off cost, i.e. the penalty uses ASSET_COST_BPS / 12. Only the
# optimizer's trade decision sees this; run_backtest charges the full ASSET_COST_BPS.
PENALTY_HOLDING_MONTHS = 12.0


def _today_month_start() -> str:
    """The first day of the current calendar month, used as the fetch end date so the
    downloaded sample never includes a still-in-progress (incomplete) month."""
    today = date.today()
    return date(today.year, today.month, 1).isoformat()


def _target_var(monthly_rets: pd.DataFrame) -> pd.DataFrame:
    """Walk-forward annualized target variance of each ticker's monthly *simple* returns.

    Row `t` of the result is the target variance *for month t's weight*: the expanding-window
    sample variance (``ddof=1``) of monthly returns through month ``t-1`` only, times 12, and
    NaN until at least `TARGET_VAR_MIN_MONTHS` past months are available. Concretely,
    ``monthly_rets.expanding(min_periods=24).var(ddof=1) * 12`` has, at row ``t``, a variance
    that *includes* row ``t``'s own return; the trailing ``.shift(1)`` moves it down one row
    so the value used at month ``t`` covers rows ``0..t-1`` only. It is therefore known at the
    start of month ``t``, the same information set as the prior-month realized variance it is
    paired with inside `vol_timed_weights` (no look-ahead, not even in the scale constant).

    The `* 12` puts `target_var` in the same annualized-variance units as
    `monthly_realized_variance` (sum of squared daily log returns, also `* 12`), so the
    `target_var / realized_var.shift(1)` ratio inside `vol_timed_weights` is unit-free and
    averages ~1 when realized vol tracks its long-run level. Without it every sleeve runs at
    ~1/12 of its intended exposure.
    """
    expanding_var = (
        monthly_rets.expanding(min_periods=TARGET_VAR_MIN_MONTHS).var(ddof=1) * MONTHS_PER_YEAR
    )
    return expanding_var.shift(1)


def _monthly_riskfree(rf_raw: pd.Series) -> pd.Series:
    """Month-end-indexed cash return for each month, using the rate known at its *start*.

    `fetch_riskfree` returns a (daily-observed) monthly-decimal rate that it never resamples.
    Taking each month's last observation gives the yield observed at the *end* of month `t`;
    a cash investor only locks in the rate available at the start of month `t`, i.e. the
    yield observed at the end of month ``t-1``, hence the ``.shift(1)``. The shift leaves the
    first month with no prior-month rate; that single leading row is dropped (rather than
    left as NaN) so it simply falls outside every strategy's aligned window -- the same way
    other warm-up months are excluded -- instead of tripping `run_backtest`'s NaN check.
    Any *interior* missing month is kept as NaN so that check still fires on a real gap.
    """
    return rf_raw.resample("ME").last().shift(1).iloc[1:]


def run_pipeline(
    data_start: str = "2004-11-18",
    eval_start: str = "2008-01-01",
    cache_dir: Path = Path("data/cache"),
) -> tuple[dict[str, pd.DataFrame | pd.Series], dict[str, pd.DataFrame], pd.Series]:
    """Fetch data and run all six strategies; return `(weight_sources, backtests, rf)`.

    `weight_sources` maps strategy name to its weights (static Series or time-varying
    DataFrame, over each strategy's full history); `backtests` maps strategy name to its
    `run_backtest` output sliced to `eval_start`; `rf` is the month-end-indexed cash return,
    each month using the rate known at its start (see `_monthly_riskfree`).

    Each strategy's backtest is run over its own full available history (immediately
    for the always-available strategies, after the warm-up for the rolling baselines),
    and only sliced to `eval_start` *after* `run_backtest` -- never before -- so the
    one-time "full move from all-cash" turnover/cost spike that `run_backtest` charges
    on a strategy's very first row lands in the discarded warm-up period instead of
    contaminating the first reported comparison month for every strategy.
    """
    cache_dir = Path(cache_dir)
    end = _today_month_start()

    prices = data.fetch_prices(UNIVERSE, data_start, end, cache_dir)
    rf_raw = data.fetch_riskfree(data_start, end, cache_dir)
    rf = _monthly_riskfree(rf_raw)

    daily_rets = daily_log_returns(prices)
    monthly_rets = monthly_returns(daily_rets)
    realized_var = monthly_realized_variance(daily_rets)
    target_var = _target_var(monthly_rets)

    weight_sources = {
        "SPX": equal_weight(["SPY"]),
        "1/N": equal_weight(UNIVERSE),
        "60/40": sixty_forty(),
        # Turnover-penalized (course ch. 3.8, method 2): each month's optimization pays
        # ASSET_COST_BPS / PENALTY_HOLDING_MONTHS on its move away from the strategy's own
        # previous-month weights.
        "RiskParity": risk_parity_weights(
            monthly_rets,
            window=WARMUP_WINDOW,
            cost_bps=ASSET_COST_BPS,
            holding_period_months=PENALTY_HOLDING_MONTHS,
        ),
        "ShrinkageGMV": shrinkage_gmv_weights(
            monthly_rets,
            window=WARMUP_WINDOW,
            cost_bps=ASSET_COST_BPS,
            holding_period_months=PENALTY_HOLDING_MONTHS,
        ),
        "VolTimed": vol_timed_weights(realized_var, target_var, no_trade_band=NO_TRADE_BAND),
    }

    backtests = {}
    for name, weights in weight_sources.items():
        full_result = run_backtest(monthly_rets, weights, rf, cost_bps=ASSET_COST_BPS)
        backtests[name] = full_result.loc[eval_start:]

    return weight_sources, backtests, rf


def generate_plots(
    weight_sources: dict[str, pd.DataFrame | pd.Series],
    backtests: dict[str, pd.DataFrame],
    rf: pd.Series,
    eval_start: str,
    plots_dir: Path = PLOTS_DIR,
) -> dict[str, Path]:
    """Render every output chart (Charts 1-5) to `plots_dir` and return their paths, keyed by
    the same basenames `build_report` links to (`plots/<name>.png`).

    `backtests` is the same `{name: run_backtest-output}` dict `build_report` consumes
    (already sliced to `eval_start`). The exposure charts (VolTimed, RiskParity) need the raw
    weights DataFrames instead, from `weight_sources` (`run_pipeline`'s first return value),
    sliced to `eval_start` the same way `backtests` is -- `weight_sources` itself covers each
    strategy's *full* history (warm-up included), which is not what should be plotted.
    """
    plots_dir = Path(plots_dir)
    paths = {
        "equity_curves": plot_equity_curves(backtests, plots_dir / "equity_curves.png"),
        "drawdowns": plot_drawdowns(backtests, plots_dir / "drawdowns.png"),
        "voltimed_exposure": plot_voltimed_exposure(
            weight_sources["VolTimed"].loc[eval_start:], plots_dir / "voltimed_exposure.png"
        ),
        "sharpe_by_period": plot_sharpe_by_period(
            backtests, rf, [("Full period", eval_start, None), *SUB_PERIODS], plots_dir / "sharpe_by_period.png"
        ),
    }
    if "RiskParity" in weight_sources:
        paths["risk_parity_exposure"] = plot_risk_parity_exposure(
            weight_sources["RiskParity"].loc[eval_start:], plots_dir / "risk_parity_exposure.png"
        )
    return paths


def main(
    data_start: str = "2004-11-18",
    eval_start: str = "2008-01-01",
    cache_dir: Path = Path("data/cache"),
    out_path: Path = Path("results/report.md"),
    plots_dir: Path = PLOTS_DIR,
) -> Path:
    """Run all six strategies end-to-end (`run_pipeline`), render the output charts, and
    write the markdown report (which links to them) to `out_path`."""
    out_path = Path(out_path)
    weight_sources, backtests, rf = run_pipeline(data_start, eval_start, cache_dir)

    generate_plots(weight_sources, backtests, rf, eval_start, plots_dir)

    report_text = build_report(
        backtests,
        rf,
        universe=tuple(UNIVERSE),
        cost_bps=ASSET_COST_BPS,
        turnover_penalty=True,
        no_trade_band=NO_TRADE_BAND,
        penalty_holding_months=PENALTY_HOLDING_MONTHS,
        warmup_months=WARMUP_WINDOW,
        target_var_min_months=TARGET_VAR_MIN_MONTHS,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report_text)
    return out_path


if __name__ == "__main__":
    main()
