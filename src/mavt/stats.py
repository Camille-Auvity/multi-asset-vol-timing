"""Performance statistics and significance tests.

These functions turn `run_backtest` output (a `net_return` series per strategy) into the
project's actual conclusions: whether a strategy's Sharpe is distinguishable from the SPX
benchmark's (`jkm_sharpe_diff_test`), and whether that is distinguishable from pure luck once
several variants have been tried (`deflated_sharpe_ratio`). Correctness matters more here than
almost anywhere else in the project, including on small, noisy samples (as few as ~8 monthly
observations in tests) where naive formulas can divide by zero or report false significance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

# Euler-Mascheroni constant, used in the expected-maximum-Sharpe term of the deflated Sharpe
# ratio (Bailey & Lopez de Prado 2014).
_EULER_MASCHERONI = 0.5772156649015329

# Below this, a variance estimate is treated as numerically zero/degenerate rather than a
# genuine small positive number, to avoid division blow-ups and spurious "significance" driven
# by floating-point noise rather than real dispersion.
_VARIANCE_FLOOR = 1e-12

# Fewest paired (non-NaN, same-date) observations for which `jkm_sharpe_diff_test` estimates
# anything; below it the test degrades to "no evidence" (z=0, p=1).
_MIN_PAIRED_OBS = 2


def annualized_sharpe(net_returns: pd.Series, rf: pd.Series) -> float:
    """Annualized Sharpe ratio of `net_returns` in excess of `rf`, assuming monthly data.

    `(excess.mean() * 12) / (excess.std(ddof=1) * sqrt(12))` where `excess = net_returns - rf`.
    """
    excess = net_returns - rf
    return float((excess.mean() * 12) / (excess.std(ddof=1) * np.sqrt(12)))


def max_drawdown(net_returns: pd.Series) -> float:
    """Maximum peak-to-trough drawdown of the cumulative return path, as a negative fraction."""
    cum = (1.0 + net_returns).cumprod()
    drawdown = cum / cum.cummax() - 1.0
    return float(drawdown.min())


def historical_cvar(net_returns: pd.Series, level: float = 0.95) -> float:
    """Historical (empirical) CVaR at `level`: the mean return at or below the `(1-level)`
    empirical quantile of `net_returns`."""
    q = net_returns.quantile(1.0 - level)
    tail = net_returns[net_returns <= q]
    return float(tail.mean())


def jkm_sharpe_diff_test(
    returns_a: pd.Series, returns_b: pd.Series, rf: pd.Series | float
) -> tuple[float, float]:
    """Memmel (2003)-corrected Jobson-Korkie test of equal Sharpe ratios between two paired
    (same-dates) return series. Returns `(z_stat, p_value)` for a two-sided test.

    The test is run on *excess* returns, ``returns - rf``, for both legs -- the same
    convention as `annualized_sharpe`, so the sign of `z` always agrees with the sign of the
    Sharpe-ratio difference reported alongside it. (On raw returns a mostly-cash portfolio
    looks like a high-Sharpe asset, because cash has a positive mean and ~zero volatility.)
    `rf` is a per-period risk-free series (aligned on dates with both legs; only dates
    present in all three are used) or a scalar; pass `rf=0.0` to test raw returns.

    Memmel's variance of the (unannualized) Sharpe-ratio-difference estimator, for sample size
    n, means mu_a/mu_b, standard deviations sigma_a/sigma_b and covariance sigma_ab:

        theta = (1/n) * [ 2*sigma_a^2*sigma_b^2 - 2*sigma_a*sigma_b*sigma_ab
                           + 0.5*mu_a^2*sigma_b^2 + 0.5*mu_b^2*sigma_a^2
                           - (mu_a*mu_b / (sigma_a*sigma_b)) * sigma_ab^2 ]

        z = (sigma_b*mu_a - sigma_a*mu_b) / sqrt(theta)
        p = 2 * (1 - Phi(|z|))

    For two identical (or otherwise degenerate) series theta is exactly 0 (the numerator is 0
    too, so a literal implementation divides 0/0), which this function special-cases: whenever
    theta is at or below a small numerical floor (or either series has ~zero variance, which
    would otherwise divide by zero inside theta), there is no evidence of a Sharpe difference,
    so it returns `(0.0, 1.0)` rather than NaN or a spuriously "significant" result.

    Dates where either excess-return leg is NaN are dropped *pairwise* before any moment is
    estimated; if fewer than `_MIN_PAIRED_OBS` paired observations remain, the same
    `(0.0, 1.0)` degenerate-case result is returned.
    """
    if isinstance(rf, pd.Series):
        paired = pd.concat({"a": returns_a, "b": returns_b, "rf": rf}, axis=1, join="inner")
        a = paired["a"] - paired["rf"]
        b = paired["b"] - paired["rf"]
    else:
        a, b = returns_a.align(returns_b, join="inner")
        a, b = a - float(rf), b - float(rf)

    # Explicitly keep only dates where both excess-return legs are observed, so mu/sigma/
    # sigma_ab are all estimated on the same paired sample (pandas' per-statistic skipna
    # would otherwise silently estimate each moment on a different subset of dates).
    paired_excess = pd.concat({"a": a, "b": b}, axis=1).dropna()
    a, b = paired_excess["a"], paired_excess["b"]
    n = len(a)
    if n < _MIN_PAIRED_OBS:
        return 0.0, 1.0

    mu_a, mu_b = float(a.mean()), float(b.mean())
    sigma_a, sigma_b = float(a.std(ddof=1)), float(b.std(ddof=1))

    if not np.isfinite(sigma_a) or not np.isfinite(sigma_b):
        return 0.0, 1.0
    if sigma_a <= np.sqrt(_VARIANCE_FLOOR) or sigma_b <= np.sqrt(_VARIANCE_FLOOR):
        # Zero (or ~zero) variance in either series makes the mu_a*mu_b/(sigma_a*sigma_b) term
        # in theta blow up; a constant/near-constant series carries no Sharpe-difference
        # evidence we can estimate, so treat it the same as the degenerate theta<=0 case below.
        return 0.0, 1.0

    sigma_ab = float(a.cov(b))

    theta = (1.0 / n) * (
        2.0 * sigma_a**2 * sigma_b**2
        - 2.0 * sigma_a * sigma_b * sigma_ab
        + 0.5 * mu_a**2 * sigma_b**2
        + 0.5 * mu_b**2 * sigma_a**2
        - (mu_a * mu_b / (sigma_a * sigma_b)) * sigma_ab**2
    )

    if not np.isfinite(theta) or theta <= _VARIANCE_FLOOR:
        return 0.0, 1.0

    z = (sigma_b * mu_a - sigma_a * mu_b) / np.sqrt(theta)
    if not np.isfinite(z):
        return 0.0, 1.0

    p = 2.0 * (1.0 - norm.cdf(abs(z)))
    return float(z), float(p)


def deflated_sharpe_ratio(
    sharpe: float,
    n_obs: int,
    n_trials: int,
    sharpe_variance_across_trials: float,
    skew: float,
    kurtosis: float,
) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014): the probability that the
    observed `sharpe` is genuinely positive after correcting for having tried `n_trials`
    independent variants and for non-normal returns (`skew`, `kurtosis`).

    Expected maximum Sharpe ratio under the null across `n_trials` independent trials whose
    estimated Sharpes have variance `sharpe_variance_across_trials` (Euler-Mascheroni
    constant gamma, inverse-normal-CDF Z^-1):

        SR0 = sqrt(sharpe_variance_across_trials) *
              [ (1-gamma) * Z^-1(1 - 1/n_trials) + gamma * Z^-1(1 - 1/(n_trials*e)) ]

    Standard error of the Sharpe ratio estimator adjusted for skew/kurtosis (Mertens 2002, as
    used in Bailey & Lopez de Prado's PSR/DSR):

        se = sqrt( (1 - skew*sharpe + ((kurtosis-1)/4)*sharpe^2) / (n_obs - 1) )

        DSR = Phi( (sharpe - SR0) / se )

    With `n_trials <= 1` there is no multiple-testing selection to correct for (a literal
    `1 - 1/n_trials == 0` term would send `Z^-1` to -inf), so `SR0` is taken as 0 in that case.
    Non-positive/degenerate variance terms (from a tiny `n_obs`, or extreme `skew`/`kurtosis`
    inputs) are floored rather than left to divide by zero or produce NaN, per this task's
    small-sample-robustness requirement.
    """
    if n_trials is not None and n_trials > 1:
        z_term = (1.0 - _EULER_MASCHERONI) * norm.ppf(1.0 - 1.0 / n_trials) + \
            _EULER_MASCHERONI * norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        variance_across_trials = max(float(sharpe_variance_across_trials), 0.0)
        expected_max_sharpe = float(np.sqrt(variance_across_trials) * z_term)
    else:
        expected_max_sharpe = 0.0

    denom_variance = 1.0 - skew * sharpe + ((kurtosis - 1.0) / 4.0) * sharpe**2
    denom_variance = max(denom_variance, _VARIANCE_FLOOR)
    effective_n = max(n_obs - 1, 1)
    se = float(np.sqrt(denom_variance / effective_n))

    if not np.isfinite(se) or se <= 0:
        return 1.0 if sharpe > expected_max_sharpe else 0.0

    z = (sharpe - expected_max_sharpe) / se
    if not np.isfinite(z):
        return 1.0 if sharpe > expected_max_sharpe else 0.0

    return float(norm.cdf(z))
