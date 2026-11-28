"""Vol-timed sleeve weights (Approach A): per-asset weight scaled inversely to prior-month
realized variance, capped per sleeve, and scaled down row-wise to respect a 100% exposure cap
(no leverage, no shorting). Cash is the implicit residual, never held explicitly."""

from __future__ import annotations

import pandas as pd


def vol_timed_weights(
    realized_var: pd.DataFrame,
    target_var: pd.Series,
    base_weight: float = 1 / 3,
    sleeve_cap_mult: float = 2.0,
) -> pd.DataFrame:
    """Compute per-ticker vol-timed sleeve weights from realized variance.

    For each ticker and month, the raw weight is
    ``base_weight * target_var[ticker] / realized_var[ticker].shift(1)`` — i.e. it uses the
    *prior* month's realized variance, never the current month's (no look-ahead). The raw
    weight is capped at ``base_weight * sleeve_cap_mult`` per ticker. If the row-sum of capped
    weights exceeds 1.0, the whole row is scaled down by ``1 / row_sum`` so total invested
    exposure never exceeds 100% (no leverage, no shorting). The implicit cash weight is the
    residual ``1 - weights.sum(axis=1)``, which is never negative by construction.

    A ticker with NaN realized variance (e.g. no data that month) yields a NaN weight for that
    ticker in that month; the row-sum and scaling (which use skipna semantics) are computed
    from the other tickers' weights and are unaffected.

    The first row is dropped, since there is no prior-month realized variance to time off yet.
    """
    prior_realized_var = realized_var.shift(1)
    raw_weights = base_weight * target_var / prior_realized_var

    sleeve_cap = base_weight * sleeve_cap_mult
    capped_weights = raw_weights.clip(upper=sleeve_cap)

    row_sum = capped_weights.sum(axis=1)
    scale = (1.0 / row_sum).clip(upper=1.0)
    weights = capped_weights.mul(scale, axis=0)

    return weights.iloc[1:]
