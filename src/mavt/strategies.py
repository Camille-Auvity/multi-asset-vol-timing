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


def _erc_objective(w: np.ndarray, cov: np.ndarray) -> float:
    """Dispersion of *relative* risk contributions around 1/n:
    ``sum((w_i * (cov @ w)_i / (w' cov w) - 1/n)^2)``.

    Using relative (fraction-of-total) contributions makes the objective exactly invariant
    to the covariance's overall scale. An absolute-contribution objective scales with
    ``cov**2``: on real monthly covariances (variances ~1e-4 to 1e-3) it is ~1e-9 at the
    1/N starting point, which SLSQP's ``ftol`` check accepts immediately, reporting
    success without ever moving off 1/N. The relative form is O(1) regardless of the
    returns' units, so the solver actually optimizes.
    """
    n = len(w)
    portfolio_var = w @ cov @ w
    relative_contributions = w * (cov @ w) / portfolio_var
    return float(np.sum((relative_contributions - 1.0 / n) ** 2))


def _solve_erc_weights(cov: np.ndarray, n: int, month: pd.Timestamp) -> np.ndarray:
    w0 = np.full(n, 1.0 / n)
    bounds, constraints = _long_only_sum_to_one_constraints(n)
    result = minimize(
        _erc_objective,
        w0,
        args=(cov,),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options=_SLSQP_OPTIONS,
    )
    if not result.success:
        raise RuntimeError(
            f"risk_parity_weights: SLSQP failed to converge for month {month.date()}: "
            f"{result.message}"
        )
    return np.clip(result.x, 0.0, None)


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
