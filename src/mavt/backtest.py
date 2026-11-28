"""Backtest engine: runs any weight scheme (static or time-varying) through a shared
cost/turnover accounting pipeline, so every strategy in the comparison is scored the same way."""

from __future__ import annotations

import numpy as np
import pandas as pd


def run_backtest(
    monthly_rets: pd.DataFrame,
    weights: pd.DataFrame | pd.Series,
    cash_rate: pd.Series,
    cost_bps: float = 5.0,
) -> pd.DataFrame:
    """Run a cost- and turnover-aware backtest for a single weight scheme.

    `weights` may be a static `pd.Series` of per-ticker target weights, broadcast to every
    aligned month, or a time-varying `pd.DataFrame` of per-ticker target weights indexed by
    month, used as-is. Either convention may sum to less than 1; the residual
    `cash_weight = 1 - weights.sum()` is held as cash and earns `cash_rate` that month.

    Inputs are aligned to the intersection of `monthly_rets.index` and `cash_rate.index` (and,
    when `weights` is a time-varying DataFrame, `weights.index` too — a static Series applies
    to every month in that intersection rather than restricting it).

    Turnover is one-way: `(weights_t - weights_{t-1}).abs().sum()`. The prior-period weights
    for the first aligned month are all zero (the MVP treats every strategy as starting from
    all cash); for later months they are the previous *aligned* month's target weights. This
    MVP does not model intra-month drift between rebalances — weights are reset to target
    every month.

    Returns a DataFrame indexed by month with columns `gross_return`, `cost`, `net_return`,
    `turnover`.
    """
    if isinstance(weights, pd.Series):
        common_index = monthly_rets.index.intersection(cash_rate.index).sort_values()
        tickers = weights.index
        weights_aligned = pd.DataFrame(
            np.tile(weights.to_numpy(dtype=float), (len(common_index), 1)),
            index=common_index,
            columns=tickers,
        )
    else:
        common_index = (
            monthly_rets.index.intersection(cash_rate.index)
            .intersection(weights.index)
            .sort_values()
        )
        tickers = weights.columns
        weights_aligned = weights.loc[common_index, tickers]

    rets_aligned = monthly_rets.loc[common_index, tickers]
    cash_aligned = cash_rate.loc[common_index]

    # Fail loudly on any missing input inside the aligned window. A row-wise `.sum()` skips
    # NaN, so a NaN sleeve return would otherwise be booked as a silent 0% return (with no
    # cash credit for that weight), and a NaN weight or cash rate would corrupt the cash
    # residual -- a biased result rather than an error.
    for label, frame in (
        ("weights", weights_aligned),
        ("monthly returns", rets_aligned),
        ("cash rate", cash_aligned.to_frame("cash_rate")),
    ):
        missing = frame.isna()
        if missing.any().any():
            bad_months = [str(d.date()) for d in frame.index[missing.any(axis=1)]]
            bad_cols = [str(c) for c in frame.columns[missing.any(axis=0)]]
            raise ValueError(
                f"run_backtest: NaN {label} for {bad_cols} in aligned month(s) "
                f"{bad_months[:5]}{' ...' if len(bad_months) > 5 else ''}; refusing to "
                "compute a silently biased return."
            )

    cash_weight = 1.0 - weights_aligned.sum(axis=1)
    gross_return = (weights_aligned * rets_aligned).sum(axis=1) + cash_weight * cash_aligned

    prior_weights = weights_aligned.shift(1).fillna(0.0)
    turnover = (weights_aligned - prior_weights).abs().sum(axis=1)
    cost = turnover * cost_bps / 10000.0
    net_return = gross_return - cost

    return pd.DataFrame(
        {
            "gross_return": gross_return,
            "cost": cost,
            "net_return": net_return,
            "turnover": turnover,
        },
        index=common_index,
    )
