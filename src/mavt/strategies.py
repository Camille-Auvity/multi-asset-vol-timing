"""Baseline comparison strategies: static 1/N and 60/40, plus rolling risk parity and
shrinkage-GMV. All four are long-only and fully invested (weights sum to exactly 1, no cash
residual), unlike the vol-timed sleeves in `vol_timing.py`."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

_SLSQP_OPTIONS = {"maxiter": 1000, "ftol": 1e-12}


def equal_weight(tickers: list[str]) -> pd.Series:
    """Static 1/N weights across the given tickers."""
    n = len(tickers)
    return pd.Series(1.0 / n, index=tickers)


def sixty_forty() -> pd.Series:
    """Static 60/40 stock/bond weights: 60% SPY, 40% AGG."""
    return pd.Series({"SPY": 0.6, "AGG": 0.4})


def _long_only_sum_to_one_constraints(n: int) -> tuple[tuple, list[dict]]:
    bounds = tuple((0.0, 1.0) for _ in range(n))
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    return bounds, constraints


# Largest allowed gap between any asset's relative risk contribution and 1/n after an ERC
# solve; a larger gap means the solver did not actually reach equal risk contributions.
_ERC_RC_TOLERANCE = 1e-4


def _relative_risk_contributions(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Each asset's fraction of portfolio variance: ``w_i * (cov @ w)_i / (w' cov w)``."""
    return w * (cov @ w) / (w @ cov @ w)


def _erc_log_barrier_objective(y: np.ndarray, cov: np.ndarray) -> float:
    """Convex ERC formulation (Spinu 2013; Maillard, Roncalli & Teiletche 2010):
    ``0.5 * y' cov y - (1/n) * sum(log y)`` over ``y > 0``. Its unique minimizer satisfies
    ``y_i * (cov @ y)_i = 1/n`` for every i, i.e. equal risk contributions, and
    ``w = y / sum(y)`` is the long-only ERC portfolio."""
    return float(0.5 * y @ cov @ y - np.log(y).sum() / len(y))


def _erc_log_barrier_gradient(y: np.ndarray, cov: np.ndarray) -> np.ndarray:
    return cov @ y - 1.0 / (len(y) * y)


def _solve_erc_weights(cov: np.ndarray, n: int, month: pd.Timestamp) -> np.ndarray:
    """Long-only equal-risk-contribution weights for covariance `cov`.

    Two robustness choices, both prompted by real monthly data:

    - The covariance is first rescaled to unit average variance. ERC weights are invariant
      to a positive rescaling of `cov`, but solver tolerances are not: on raw monthly
      covariances (variances ~1e-4 to 1e-3) an objective built from risk contributions is
      so small that SLSQP's `ftol` check passes at the 1/N starting point, reporting success
      without moving.
    - It solves the strictly convex log-barrier problem rather than least-squares on risk
      contributions. The least-squares form is non-convex and, with negatively correlated
      assets, has spurious boundary minima (e.g. a zero weight on bonds) that SLSQP also
      reports as "successful".

    The result is then checked: if relative risk contributions are not all within
    `_ERC_RC_TOLERANCE` of 1/n, it raises instead of returning a non-ERC portfolio.
    """
    diag = np.diag(cov)
    scale = float(diag.mean())
    cov_scaled = cov / scale if np.isfinite(scale) and scale > 0 else cov
    y0 = 1.0 / np.sqrt(np.diag(cov_scaled))  # inverse-vol start, exact for diagonal cov
    result = minimize(
        _erc_log_barrier_objective,
        y0,
        args=(cov_scaled,),
        jac=_erc_log_barrier_gradient,
        method="SLSQP",
        bounds=tuple((1e-12, None) for _ in range(n)),
        options=_SLSQP_OPTIONS,
    )
    if not result.success:
        raise RuntimeError(
            f"risk_parity_weights: SLSQP failed to converge for month {month.date()}: "
            f"{result.message}"
        )
    w = np.clip(result.x, 0.0, None)
    w = w / w.sum()
    rc_gap = float(np.max(np.abs(_relative_risk_contributions(w, cov_scaled) - 1.0 / n)))
    if not np.isfinite(rc_gap) or rc_gap > _ERC_RC_TOLERANCE:
        raise RuntimeError(
            f"risk_parity_weights: solution for month {month.date()} does not equalize risk "
            f"contributions (max gap {rc_gap:.2e} from 1/n)"
        )
    return w


def _gmv_objective(w: np.ndarray, cov: np.ndarray) -> float:
    return float(w @ cov @ w)


def _solve_gmv_weights(cov: np.ndarray, n: int, month: pd.Timestamp) -> np.ndarray:
    w0 = np.full(n, 1.0 / n)
    bounds, constraints = _long_only_sum_to_one_constraints(n)
    result = minimize(
        _gmv_objective,
        w0,
        args=(cov,),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options=_SLSQP_OPTIONS,
    )
    if not result.success:
        raise RuntimeError(
            f"shrinkage_gmv_weights: SLSQP failed to converge for month {month.date()}: "
            f"{result.message}"
        )
    return np.clip(result.x, 0.0, None)


# ---------------------------------------------------------------------------
# Transaction-cost-aware turnover penalty (EDHEC QPM, Uppal, ch. 3.8, "method 2"): add
# ``sum_i TC_i * |w_i - w_prev_i|`` to the myopic objective, where TC_i is asset i's one-way
# cost as a decimal and w_prev is last month's solved weight. The L1 term is not smooth at
# w_i = w_prev_i -- exactly where it matters -- so each |w_i - w_prev_i| is split into
# p_i + m_i with w_i - w_prev_i = p_i - m_i, p_i, m_i >= 0 (the standard LP/QP
# reformulation): the penalty becomes a linear term sum_i TC_i (p_i + m_i), and the problem
# is smooth for SLSQP. At an optimum at most one of p_i, m_i is non-zero (TC_i > 0), so
# p_i + m_i = |w_i - w_prev_i| exactly.
# ---------------------------------------------------------------------------

# Largest allowed violation of the w - w_prev = p - m split after a penalized solve.
_SPLIT_TOLERANCE = 1e-8


def _cost_rates(cost_bps: pd.Series, tickers: pd.Index, caller: str) -> np.ndarray:
    """Per-ticker one-way cost as a plain decimal (bps / 1e4), in `tickers` order."""
    rates = cost_bps.reindex(tickers)
    if rates.isna().any():
        missing = [str(c) for c in rates.index[rates.isna()]]
        raise ValueError(f"{caller}: no cost rate for {missing} in cost_bps.")
    return rates.to_numpy(dtype=float) / 10000.0


# A rebalanced position is assumed to be held for about a year, so a trade's one-off cost is
# weighed against ~12 months of risk improvement, not just the current month's.
DEFAULT_HOLDING_PERIOD_MONTHS = 12.0


def _amortized_cost_rates(
    cost_bps: pd.Series, tickers: pd.Index, holding_period_months: float, caller: str
) -> np.ndarray:
    """Per-ticker penalty rate ``TC_i / holding_period_months`` (decimal).

    The myopic method-2 objective compares a one-off cost with *one month* of benefit
    (variance reduction), while a rebalanced position's benefit lasts for as long as it is
    held. Without amortization the penalty overweights costs by roughly the holding horizon
    and the weights freeze (no trade in ~80-90% of real months). Dividing the one-way cost by
    an assumed holding period puts cost and benefit on the same per-month footing. This is a
    modelling device inside the optimizer only: `run_backtest` still charges the full rate.
    """
    if not holding_period_months > 0:
        raise ValueError(f"{caller}: holding_period_months must be > 0.")
    return _cost_rates(cost_bps, tickers, caller) / holding_period_months


def _split_start(w: np.ndarray, w_prev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    diff = w - w_prev
    return np.clip(diff, 0.0, None), np.clip(-diff, 0.0, None)


def _best_penalized_run(
    objective, x0s: list[np.ndarray], bounds, constraints, caller: str, month: pd.Timestamp
) -> np.ndarray:
    """Run SLSQP from each start; return the lowest-objective successful solution.

    The penalized problems are not guaranteed convex (the ERC one composes the penalty with
    ``y / sum(y)``), so several starts are used -- the unpenalized optimum and last month's
    weights -- and the result must be no worse than every start it was given.
    """
    best = None
    messages = []
    for x0 in x0s:
        result = minimize(
            objective,
            x0,
            jac=True,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options=_SLSQP_OPTIONS,
        )
        messages.append(str(result.message))
        if result.success and (best is None or result.fun < best.fun):
            best = result
    if best is None:
        raise RuntimeError(
            f"{caller}: SLSQP failed to converge on the turnover-penalized problem for month "
            f"{month.date()}: {messages}"
        )
    start_values = [objective(x0)[0] for x0 in x0s]
    if best.fun > min(start_values) + 1e-10:
        raise RuntimeError(
            f"{caller}: turnover-penalized solve for month {month.date()} ended worse than "
            f"its starting point ({best.fun:.6g} > {min(start_values):.6g})"
        )
    return best.x


def _solve_gmv_weights_penalized(
    cov: np.ndarray, n: int, month: pd.Timestamp, w_prev: np.ndarray, tc: np.ndarray
) -> np.ndarray:
    """Long-only, sum-to-one ``argmin w' cov w + sum_i tc_i |w_i - w_prev_i|``.

    Variables are ``x = [w, p, m]`` (see the L1 split above). Objective and penalty are
    divided by the same positive constant (the mean variance) for solver conditioning; the
    minimizer is unchanged.
    """
    scale = float(np.diag(cov).mean())
    cov_s = cov / scale
    tc_s = tc / scale

    def objective(x):
        w, p, m = x[:n], x[n : 2 * n], x[2 * n :]
        cw = cov_s @ w
        value = float(w @ cw + tc_s @ (p + m))
        return value, np.concatenate([2.0 * cw, tc_s, tc_s])

    eye = np.eye(n)
    split_jac = np.hstack([eye, -eye, eye])
    sum_jac = np.concatenate([np.ones(n), np.zeros(2 * n)])
    constraints = [
        {"type": "eq", "fun": lambda x: x[:n].sum() - 1.0, "jac": lambda x: sum_jac},
        {
            "type": "eq",
            "fun": lambda x: x[:n] - x[n : 2 * n] + x[2 * n :] - w_prev,
            "jac": lambda x: split_jac,
        },
    ]
    bounds = tuple([(0.0, 1.0)] * n + [(0.0, None)] * (2 * n))

    w_free = _solve_gmv_weights(cov, n, month)
    w_free = w_free / w_free.sum()
    x0s = [
        np.concatenate([w_free, *_split_start(w_free, w_prev)]),
        np.concatenate([w_prev, np.zeros(2 * n)]),
    ]
    x = _best_penalized_run(objective, x0s, bounds, constraints, "shrinkage_gmv_weights", month)
    w, p, m = x[:n], x[n : 2 * n], x[2 * n :]
    if np.max(np.abs(w - w_prev - p + m)) > _SPLIT_TOLERANCE:
        raise RuntimeError(
            f"shrinkage_gmv_weights: L1 split not satisfied for month {month.date()}"
        )
    return np.clip(w, 0.0, None)


def _solve_erc_weights_penalized(
    cov: np.ndarray, n: int, month: pd.Timestamp, w_prev: np.ndarray, tc: np.ndarray
) -> np.ndarray:
    """ERC log-barrier objective plus ``sum_i tc_i |w_i - w_prev_i|``, ``w = y / sum(y)``.

    The penalty is on the *final* weights ``w = y / sum(y)``, not on the raw barrier
    variable ``y``: `y`'s scale is arbitrary (set only by the barrier weight and the
    covariance scale), so ``|y_i - w_prev_i|`` would compare quantities in different units
    and would also distort the scale of `y`. Because ``y / sum(y)`` is scale-free, the
    penalty only tilts the *direction* of `y`; the barrier still pins its scale.

    Units. The barrier objective's level is arbitrary (any barrier weight ``c`` gives the
    same ERC portfolio), so the penalty is only meaningful once that objective is put in
    commensurate units. With ``sigma2 = w_erc' cov w_erc`` (the unpenalized ERC portfolio's
    monthly variance) and barrier weight ``c = sigma2 / n``, the minimizer of
    ``y' cov y - 2c sum(log y)`` is exactly ``y = w_erc`` (it sums to one), so near the
    optimum ``y' cov y`` is the portfolio's monthly variance -- the same units as the GMV
    objective ``w' cov w``. This is the same Spinu log-barrier as `_solve_erc_weights`
    (``0.5 y'Sy - (1/n) sum log y``), up to a rescaling of `y` and of the objective, which
    leaves its minimizer unchanged. The objective solved is that, divided by ``sigma2`` for
    conditioning:

        y' cov y / sigma2 - (2/n) sum(log y) + sum_i (tc_i / sigma2) (p_i + m_i),
        subject to  y / sum(y) - w_prev = p - m,  y > 0,  p, m >= 0.

    The result is deliberately *not* checked for equal risk contributions: with a binding
    penalty it trades off ERC against turnover by design.
    """
    w_erc = _solve_erc_weights(cov, n, month)
    sigma2 = float(w_erc @ cov @ w_erc)
    cov_s = cov / sigma2
    tc_s = tc / sigma2

    def objective(x):
        y, p, m = x[:n], x[n : 2 * n], x[2 * n :]
        cy = cov_s @ y
        value = float(y @ cy - 2.0 * np.log(y).sum() / n + tc_s @ (p + m))
        return value, np.concatenate([2.0 * cy - 2.0 / (n * y), tc_s, tc_s])

    eye = np.eye(n)

    def split_fun(x):
        y = x[:n]
        return y / y.sum() - w_prev - x[n : 2 * n] + x[2 * n :]

    def split_jac(x):
        y = x[:n]
        total = y.sum()
        dw_dy = eye / total - np.outer(y, np.ones(n)) / total**2
        return np.hstack([dw_dy, -eye, eye])

    constraints = [{"type": "eq", "fun": split_fun, "jac": split_jac}]
    bounds = tuple([(1e-12, None)] * n + [(0.0, None)] * (2 * n))

    # Start 2: last month's direction at its barrier-optimal scale, sqrt(sigma2 / w'cov w).
    y_prev = w_prev * np.sqrt(sigma2 / float(w_prev @ cov @ w_prev))
    x0s = [
        np.concatenate([w_erc, *_split_start(w_erc, w_prev)]),
        np.concatenate([np.clip(y_prev, 1e-12, None), np.zeros(2 * n)]),
    ]
    x = _best_penalized_run(objective, x0s, bounds, constraints, "risk_parity_weights", month)
    if np.max(np.abs(split_fun(x))) > _SPLIT_TOLERANCE:
        raise RuntimeError(f"risk_parity_weights: L1 split not satisfied for month {month.date()}")
    y = np.clip(x[:n], 0.0, None)
    return y / y.sum()


def _require_complete_window(trailing: pd.DataFrame, caller: str, month: pd.Timestamp) -> None:
    """Fail loudly on NaN in a trailing estimation window, instead of silently estimating a
    covariance from pairwise-deleted (`DataFrame.cov`) data or hitting Ledoit-Wolf's bare
    `ValueError`."""
    if trailing.isna().any().any():
        bad = [str(c) for c in trailing.columns[trailing.isna().any()]]
        raise ValueError(
            f"{caller}: NaN monthly returns for {bad} in the trailing window ending before "
            f"{month.date()}; refusing to estimate a covariance from incomplete data."
        )


def risk_parity_weights(
    monthly_rets: pd.DataFrame,
    window: int = 36,
    cost_bps: pd.Series | None = None,
    holding_period_months: float = DEFAULT_HOLDING_PERIOD_MONTHS,
) -> pd.DataFrame:
    """Rolling equal-risk-contribution (long-only, sum-to-one) weights.

    For each month `t >= window`, the weights minimize the dispersion of per-asset risk
    contributions under the trailing `window`-month sample covariance ending at `t-1` (no
    look-ahead). Months before a full trailing window exists are excluded from the output
    entirely rather than emitted as NaN rows.

    `cost_bps` (per-ticker one-way cost in bps, optional): when given, every month after the
    first adds the turnover penalty ``sum_i TC_i |w_i - w_prev_i|`` (TC in decimal, w_prev =
    this strategy's own previous-month weight, so strictly backward-looking) to the ERC
    log-barrier objective -- see `_solve_erc_weights_penalized`. The first month has no
    previous weight and is solved unpenalized. `None` (default) gives pure ERC every month.

    `holding_period_months`: the penalty uses ``TC_i / holding_period_months`` (see
    `_amortized_cost_rates`); it only shapes the trade decision, it is not what is charged.
    """
    tickers = monthly_rets.columns
    n = len(tickers)
    tc = (
        None
        if cost_bps is None
        else _amortized_cost_rates(cost_bps, tickers, holding_period_months, "risk_parity_weights")
    )
    rows = {}
    w_prev = None
    for i in range(window, len(monthly_rets)):
        month = monthly_rets.index[i]
        trailing = monthly_rets.iloc[i - window : i]
        _require_complete_window(trailing, "risk_parity_weights", month)
        cov = trailing.cov().values
        if tc is None or w_prev is None:
            w = _solve_erc_weights(cov, n, month)
        else:
            w = _solve_erc_weights_penalized(cov, n, month, w_prev, tc)
        w = w / w.sum()
        rows[month] = w
        w_prev = w
    return pd.DataFrame.from_dict(rows, orient="index", columns=tickers)


def shrinkage_gmv_weights(
    monthly_rets: pd.DataFrame,
    window: int = 36,
    cost_bps: pd.Series | None = None,
    holding_period_months: float = DEFAULT_HOLDING_PERIOD_MONTHS,
) -> pd.DataFrame:
    """Rolling long-only global-minimum-variance weights from a Ledoit-Wolf shrunk covariance.

    For each month `t >= window`, the weights minimize portfolio variance under the
    Ledoit-Wolf-shrunk trailing `window`-month sample covariance ending at `t-1` (no
    look-ahead). Months before a full trailing window exists are excluded from the output
    entirely rather than emitted as NaN rows.

    `cost_bps` (per-ticker one-way cost in bps, optional): when given, every month after the
    first solves ``min w' cov w + sum_i TC_i |w_i - w_prev_i|`` instead (TC in decimal,
    w_prev = this strategy's own previous-month weight, so strictly backward-looking) -- see
    `_solve_gmv_weights_penalized`. The first month has no previous weight and is solved
    unpenalized. `None` (default) gives pure GMV every month.

    `holding_period_months`: the penalty uses ``TC_i / holding_period_months`` (see
    `_amortized_cost_rates`); it only shapes the trade decision, it is not what is charged.
    """
    tickers = monthly_rets.columns
    n = len(tickers)
    tc = (
        None
        if cost_bps is None
        else _amortized_cost_rates(cost_bps, tickers, holding_period_months, "shrinkage_gmv_weights")
    )
    rows = {}
    w_prev = None
    for i in range(window, len(monthly_rets)):
        month = monthly_rets.index[i]
        trailing = monthly_rets.iloc[i - window : i]
        _require_complete_window(trailing, "shrinkage_gmv_weights", month)
        cov = LedoitWolf().fit(trailing.values).covariance_
        if tc is None or w_prev is None:
            w = _solve_gmv_weights(cov, n, month)
        else:
            w = _solve_gmv_weights_penalized(cov, n, month, w_prev, tc)
        w = w / w.sum()
        rows[month] = w
        w_prev = w
    return pd.DataFrame.from_dict(rows, orient="index", columns=tickers)
