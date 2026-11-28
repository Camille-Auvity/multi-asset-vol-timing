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


def risk_parity_weights(monthly_rets: pd.DataFrame, window: int = 36) -> pd.DataFrame:
    """Rolling equal-risk-contribution (long-only, sum-to-one) weights.

    For each month `t >= window`, the weights minimize the dispersion of per-asset risk
    contributions under the trailing `window`-month sample covariance ending at `t-1` (no
    look-ahead). Months before a full trailing window exists are excluded from the output
    entirely rather than emitted as NaN rows.
    """
    tickers = monthly_rets.columns
    n = len(tickers)
    rows = {}
    for i in range(window, len(monthly_rets)):
        month = monthly_rets.index[i]
        trailing = monthly_rets.iloc[i - window : i]
        _require_complete_window(trailing, "risk_parity_weights", month)
        cov = trailing.cov().values
        w = _solve_erc_weights(cov, n, month)
        w = w / w.sum()
        rows[month] = w
    return pd.DataFrame.from_dict(rows, orient="index", columns=tickers)


def shrinkage_gmv_weights(monthly_rets: pd.DataFrame, window: int = 36) -> pd.DataFrame:
    """Rolling long-only global-minimum-variance weights from a Ledoit-Wolf shrunk covariance.

    For each month `t >= window`, the weights minimize portfolio variance under the
    Ledoit-Wolf-shrunk trailing `window`-month sample covariance ending at `t-1` (no
    look-ahead). Months before a full trailing window exists are excluded from the output
    entirely rather than emitted as NaN rows.
    """
    tickers = monthly_rets.columns
    n = len(tickers)
    rows = {}
    for i in range(window, len(monthly_rets)):
        month = monthly_rets.index[i]
        trailing = monthly_rets.iloc[i - window : i]
        _require_complete_window(trailing, "shrinkage_gmv_weights", month)
        cov = LedoitWolf().fit(trailing.values).covariance_
        w = _solve_gmv_weights(cov, n, month)
        w = w / w.sum()
        rows[month] = w
    return pd.DataFrame.from_dict(rows, orient="index", columns=tickers)
