"""Vol-timed sleeve weights (Approach A): per-asset weight scaled inversely to prior-month
realized variance, capped per sleeve, and scaled down row-wise to respect a 100% exposure cap
(no leverage, no shorting). Cash is the implicit residual, never held explicitly."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _apply_no_trade_band(target: pd.DataFrame, band: float) -> pd.DataFrame:
    """Sequential per-ticker no-trade band over already-capped target weights.

    Walks the months in order, tracking the weight actually *held*. For each ticker, if
    ``|target_t - held_{t-1}| < band`` the old weight is kept (no trade), otherwise the ticker
    trades to ``target_t`` exactly. `held_{t-1}` may itself be a held-over value, so this is
    stateful and cannot be vectorized over `target` alone. Before the first row nothing is
    held (NaN); ``|x - NaN| < band`` is False, so a ticker coming out of a NaN/undefined
    state always trades to its new target (and a NaN target stays NaN, as without a band).

    Exposure guard. Mixing held-over and freshly traded sleeves can push total exposure past
    100% even though every target row respects it (e.g. one sleeve kept 1.5pp above its
    target while another trades up). When the banded row would exceed 100%, every *held*
    ticker whose held weight is above its target is traded to its target. Then the row sum
    is at most the target row's sum (traded tickers equal their target, the remaining held
    ones are at or below theirs), so it never exceeds the 100% cap. The per-sleeve cap holds
    by construction: every value is either a past capped target or the current one.
    """
    values = target.to_numpy(dtype=float)
    held = np.empty_like(values)
    prev = np.full(values.shape[1], np.nan)
    for t, row in enumerate(values):
        keep = np.abs(row - prev) < band  # NaN on either side -> False -> trade
        new = np.where(keep, prev, row)
        if np.nansum(new) > 1.0 + 1e-12:
            snap = keep & (prev > row)
            new[snap] = row[snap]
        held[t] = new
        prev = new
    return pd.DataFrame(held, index=target.index, columns=target.columns)


def vol_timed_weights(
    realized_var: pd.DataFrame,
    target_var: pd.DataFrame,
    base_weight: float = 1 / 3,
    sleeve_cap_mult: float = 2.0,
    no_trade_band: float = 0.0,
) -> pd.DataFrame:
    """Compute per-ticker vol-timed sleeve weights from realized and walk-forward target variance.

    `realized_var` and `target_var` must share the same month index and ticker columns.
    `realized_var.loc[t]` is month `t`'s own realized variance (known only at the end of
    month `t`). `target_var.loc[t]` is the target variance *to be used for month t's weight*:
    the caller is responsible for building it from data through month `t-1` only (in the
    pipeline, an expanding-window variance of monthly returns shifted by one month), so it is
    already "known as of the end of month t-1". This function uses it as-is, without shifting.

    For each ticker and month `t`, the raw weight is
    ``base_weight * target_var.loc[t, ticker] / realized_var.shift(1).loc[t, ticker]`` — i.e.
    month `t`'s own walk-forward target paired with the *prior* month's realized variance.
    Both inputs are therefore known at the start of month `t` (no look-ahead). The raw weight
    is capped at ``base_weight * sleeve_cap_mult`` per ticker. If the row-sum of capped weights
    exceeds 1.0, the whole row is scaled down by ``1 / row_sum`` so total invested exposure
    never exceeds 100% (no leverage, no shorting). The implicit cash weight is the residual
    ``1 - weights.sum(axis=1)``, which is never negative by construction.

    A ticker with NaN realized or target variance in a month yields a NaN weight for that
    ticker in that month; the row-sum and scaling (which use skipna semantics) are computed
    from the other tickers' weights and are unaffected.

    Leading warm-up rows in which no ticker has a weight yet (the first month, which has no
    prior-month realized variance, and any months before `target_var` becomes valid) are
    dropped, so the output starts at the first month the strategy can actually trade.

    `no_trade_band` (weight units, e.g. 0.02 = 2 percentage points; default 0 = off) is a
    practical analog of a transaction-cost penalty for this closed-form rule: after the
    target above is computed, a ticker only trades when its target differs from the weight
    actually held the previous month by at least the band, otherwise the old weight is kept
    (see `_apply_no_trade_band`, including its 100%-exposure guard). The first output month
    always takes the target directly (a full move from cash).
    """
    if no_trade_band < 0:
        raise ValueError("vol_timed_weights: no_trade_band must be >= 0.")
    if not (
        target_var.index.equals(realized_var.index)
        and target_var.columns.equals(realized_var.columns)
    ):
        raise ValueError(
            "vol_timed_weights: target_var must have the same index and columns as "
            "realized_var (one walk-forward target per ticker per month)."
        )

    prior_realized_var = realized_var.shift(1)
    raw_weights = base_weight * target_var / prior_realized_var

    sleeve_cap = base_weight * sleeve_cap_mult
    capped_weights = raw_weights.clip(upper=sleeve_cap)

    row_sum = capped_weights.sum(axis=1)
    scale = (1.0 / row_sum).clip(upper=1.0)
    weights = capped_weights.mul(scale, axis=0)

    first_valid = weights.first_valid_index()
    if first_valid is None:
        return weights.iloc[0:0]
    weights = weights.loc[first_valid:]
    if no_trade_band > 0:
        weights = _apply_no_trade_band(weights, no_trade_band)
    return weights
