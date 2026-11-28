import numpy as np
import pandas as pd
import pytest

from mavt.stats import (
    annualized_sharpe,
    deflated_sharpe_ratio,
    historical_cvar,
    jkm_sharpe_diff_test,
    max_drawdown,
)


def test_annualized_sharpe_matches_hand_calculation():
    idx = pd.date_range("2020-01-31", periods=4, freq="ME")
    rets = pd.Series([0.01, 0.02, -0.01, 0.015], index=idx)
    rf = pd.Series(0.0, index=idx)
    expected = (rets.mean() * 12) / (rets.std(ddof=1) * np.sqrt(12))
    assert annualized_sharpe(rets, rf) == pytest.approx(expected)


def test_max_drawdown_on_a_known_path():
    idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    rets = pd.Series([0.10, -0.20, 0.05], index=idx)  # 1.10 -> 0.88 -> 0.924
    dd = max_drawdown(rets)
    assert dd == pytest.approx(0.88 / 1.10 - 1.0, rel=1e-6)


def test_historical_cvar_is_mean_of_tail_at_or_below_quantile():
    idx = pd.date_range("2020-01-31", periods=5, freq="ME")
    rets = pd.Series([0.05, -0.10, 0.02, -0.03, 0.01], index=idx)
    level = 0.80  # 1 - level = 0.20 quantile -> tail is one observation
    q = rets.quantile(1.0 - level)
    expected = rets[rets <= q].mean()
    cvar = historical_cvar(rets, level=level)
    assert cvar == pytest.approx(expected, rel=1e-9)


def test_jkm_test_gives_zero_z_stat_for_identical_series():
    idx = pd.date_range("2020-01-31", periods=30, freq="ME")
    rng = np.random.default_rng(2)
    rets = pd.Series(rng.normal(0.01, 0.03, 30), index=idx)
    z, p = jkm_sharpe_diff_test(rets, rets.copy(), rf=0.0)
    assert z == pytest.approx(0.0, abs=1e-9)
    assert p == pytest.approx(1.0, abs=1e-6)


def test_jkm_test_detects_a_real_sharpe_difference():
    idx = pd.date_range("2020-01-31", periods=120, freq="ME")
    rng = np.random.default_rng(3)
    a = pd.Series(rng.normal(0.02, 0.02, 120), index=idx)
    b = pd.Series(rng.normal(0.00, 0.02, 120), index=idx)
    z, p = jkm_sharpe_diff_test(a, b, rf=0.0)
    assert np.isfinite(z) and 0.0 <= p <= 1.0
    # a has a materially higher mean at the same vol, over a long enough sample this
    # should read as a (positive) z-stat with a low p-value, not noise.
    assert z > 0
    assert p < 0.10


def test_deflated_sharpe_ratio_is_between_zero_and_one():
    dsr = deflated_sharpe_ratio(sharpe=0.5, n_obs=226, n_trials=6,
                                 sharpe_variance_across_trials=0.05, skew=0.0, kurtosis=3.0)
    assert 0.0 <= dsr <= 1.0


def test_deflated_sharpe_ratio_penalizes_more_trials():
    # More trials -> a higher bar (expected max Sharpe under the null rises) -> the DSR for
    # the same observed Sharpe should not increase as n_trials grows.
    dsr_few = deflated_sharpe_ratio(sharpe=0.5, n_obs=226, n_trials=2,
                                     sharpe_variance_across_trials=0.05, skew=0.0, kurtosis=3.0)
    dsr_many = deflated_sharpe_ratio(sharpe=0.5, n_obs=226, n_trials=50,
                                      sharpe_variance_across_trials=0.05, skew=0.0, kurtosis=3.0)
    assert dsr_many <= dsr_few


def test_jkm_and_dsr_degrade_gracefully_on_small_noisy_samples_instead_of_raising():
    idx = pd.date_range("2020-01-31", periods=8, freq="ME")  # a short, noisy sample
    rng = np.random.default_rng(5)
    a = pd.Series(rng.normal(0.01, 0.05, 8), index=idx)
    b = pd.Series(rng.normal(0.01, 0.05, 8), index=idx)
    z, p = jkm_sharpe_diff_test(a, b, rf=0.0)  # must not raise even with n=8
    assert np.isfinite(z) and 0.0 <= p <= 1.0
    dsr = deflated_sharpe_ratio(sharpe=0.3, n_obs=8, n_trials=6,
                                 sharpe_variance_across_trials=0.05, skew=0.0, kurtosis=3.0)
    assert np.isfinite(dsr) and 0.0 <= dsr <= 1.0


def test_jkm_test_handles_zero_variance_series_without_raising():
    # A degenerate constant-return series has zero variance; the Memmel theta formula
    # divides by sigma_a*sigma_b, so this must be special-cased rather than raising or
    # returning NaN/inf.
    idx = pd.date_range("2020-01-31", periods=10, freq="ME")
    const = pd.Series(0.01, index=idx)
    rng = np.random.default_rng(7)
    noisy = pd.Series(rng.normal(0.01, 0.02, 10), index=idx)
    z, p = jkm_sharpe_diff_test(const, noisy, rf=0.0)
    assert np.isfinite(z) and 0.0 <= p <= 1.0


def test_deflated_sharpe_ratio_handles_single_trial_without_underflow():
    # n_trials=1 means no multiple-testing selection: 1 - 1/n_trials == 0, whose normal
    # quantile is -inf under a literal formula. The expected-max-Sharpe term must be 0 in
    # this case rather than producing -inf/NaN.
    dsr = deflated_sharpe_ratio(sharpe=0.5, n_obs=226, n_trials=1,
                                 sharpe_variance_across_trials=0.05, skew=0.0, kurtosis=3.0)
    assert np.isfinite(dsr) and 0.0 <= dsr <= 1.0


def _mostly_cash_vs_spx(n=226, k=0.1, seed=17):
    """SPX-like series and a 90%-cash strategy `rf + k*(spx - rf)`: its *excess*-return
    Sharpe is exactly SPX's, but its *raw*-return Sharpe is far higher (cash has a positive
    mean and ~zero volatility)."""
    idx = pd.date_range("2008-01-31", periods=n, freq="ME")
    rng = np.random.default_rng(seed)
    rf = pd.Series(0.002 + 0.001 * np.sin(np.arange(n) / 12.0), index=idx)
    spx = pd.Series(rng.normal(0.008, 0.045, n), index=idx)
    mostly_cash = rf + k * (spx - rf)
    return mostly_cash, spx, rf


def test_jkm_uses_excess_returns_so_mostly_cash_strategy_is_not_distinguishable():
    mostly_cash, spx, rf = _mostly_cash_vs_spx()
    assert annualized_sharpe(mostly_cash, rf) == pytest.approx(annualized_sharpe(spx, rf))

    z, p = jkm_sharpe_diff_test(mostly_cash, spx, rf)
    assert p >= 0.05
    assert z == pytest.approx(0.0, abs=1e-6)

    # Sanity: on *raw* returns the same pair looks hugely "significant" -- the exact failure
    # mode the excess-return convention exists to prevent.
    z_raw, p_raw = jkm_sharpe_diff_test(mostly_cash, spx, rf=0.0)
    assert z_raw > 0 and p_raw < 0.05


def test_jkm_z_sign_matches_excess_sharpe_difference_sign():
    idx = pd.date_range("2008-01-31", periods=200, freq="ME")
    rng = np.random.default_rng(23)
    rf = pd.Series(0.003, index=idx)
    spx = pd.Series(rng.normal(0.008, 0.045, 200), index=idx)
    # Low-vol strategy with a higher raw Sharpe but a lower excess Sharpe than SPX.
    strat = rf + 0.2 * (spx - rf) - 0.0006 + pd.Series(rng.normal(0, 0.002, 200), index=idx)
    sr_diff = annualized_sharpe(strat, rf) - annualized_sharpe(spx, rf)
    z, _ = jkm_sharpe_diff_test(strat, spx, rf)
    assert sr_diff < 0
    assert np.sign(z) == np.sign(sr_diff)


def test_jkm_drops_nan_pairs_before_estimating():
    idx = pd.date_range("2008-01-31", periods=60, freq="ME")
    rng = np.random.default_rng(29)
    a = pd.Series(rng.normal(0.01, 0.03, 60), index=idx)
    b = pd.Series(rng.normal(0.005, 0.04, 60), index=idx)
    a_gappy = a.copy()
    a_gappy.iloc[[3, 10, 40]] = np.nan
    keep = a_gappy.notna()
    # Same answer as running on the explicitly-paired subsample.
    assert jkm_sharpe_diff_test(a_gappy, b, 0.0) == pytest.approx(
        jkm_sharpe_diff_test(a[keep], b[keep], 0.0)
    )


def test_jkm_falls_back_to_degenerate_result_when_too_few_pairs_survive_dropna():
    idx = pd.date_range("2008-01-31", periods=5, freq="ME")
    a = pd.Series([0.01, np.nan, np.nan, np.nan, np.nan], index=idx)
    b = pd.Series([0.02, 0.01, -0.01, 0.03, 0.0], index=idx)
    assert jkm_sharpe_diff_test(a, b, 0.0) == (0.0, 1.0)
