"""End-to-end integration test for the Task 8 CLI script.

Monkeypatches `mavt.data.fetch_prices` / `fetch_riskfree` wholesale (not just their
`fetch_fn` hooks) so `main()` runs its full real wiring -- data -> returns/vol_timing ->
strategies -> backtest -> report -- against a small synthetic multi-year daily series,
long enough to clear the 36-month risk-parity/shrinkage-GMV warm-up, with no network
access.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import scripts.run_backtest as run_backtest_script
from scripts.run_backtest import main

_SYNTHETIC_START = "2000-01-01"
_SYNTHETIC_END = "2006-12-31"


def _fake_fetch_prices(tickers, start, end, cache_dir, fetch_fn=None):
    idx = pd.date_range(_SYNTHETIC_START, _SYNTHETIC_END, freq="B")
    rng = np.random.default_rng(42)
    data = {}
    for i, ticker in enumerate(tickers):
        daily_log_rets = rng.normal(0.0003, 0.008, len(idx))
        data[ticker] = 100.0 * np.exp(np.cumsum(daily_log_rets)) + i  # tiny offset per ticker
    return pd.DataFrame(data, index=idx)


def _fake_fetch_riskfree(start, end, cache_dir, fetch_fn=None):
    idx = pd.date_range(_SYNTHETIC_START, _SYNTHETIC_END, freq="B")
    # Already in the "monthly decimal rate" convention fetch_riskfree normally returns,
    # at daily frequency -- matching the real function's (deliberate) lack of resampling.
    return pd.Series(0.001, index=idx, name="rf")


def test_target_var_is_in_the_same_annualized_units_as_realized_var():
    # Constant-vol i.i.d. daily returns: realized variance tracks target variance every month,
    # so each sleeve's target/realized ratio is ~1 and total vol-timed exposure must average
    # ~1 (three sleeves at base 1/3). A unit mismatch (un-annualized target vs. *12
    # realized) would instead put exposure at ~1/12.
    from mavt.returns import daily_log_returns, monthly_realized_variance, monthly_returns
    from mavt.vol_timing import vol_timed_weights
    from scripts.run_backtest import _target_var

    idx = pd.date_range("2005-01-01", "2019-12-31", freq="B")
    rng = np.random.default_rng(0)
    daily_vols = {"SPY": 0.011, "AGG": 0.003, "GLD": 0.012}
    prices = pd.DataFrame(
        {t: 100.0 * np.exp(np.cumsum(rng.normal(0.0, v, len(idx)))) for t, v in daily_vols.items()},
        index=idx,
    )
    daily = daily_log_returns(prices)
    realized_var = monthly_realized_variance(daily)
    target_var = _target_var(monthly_returns(daily))

    # Same units: the long-run level of realized variance matches target variance.
    ratio = realized_var.mean() / target_var
    assert ((ratio > 0.8) & (ratio < 1.25)).all(), ratio

    exposure = vol_timed_weights(realized_var, target_var).sum(axis=1)
    assert 0.85 < exposure.mean() <= 1.0 + 1e-9, exposure.mean()


def test_main_produces_a_report_file_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(run_backtest_script.data, "fetch_prices", _fake_fetch_prices)
    monkeypatch.setattr(run_backtest_script.data, "fetch_riskfree", _fake_fetch_riskfree)

    out = main(
        data_start="2000-01-01",
        eval_start="2003-06-01",
        cache_dir=tmp_path / "cache",
        out_path=tmp_path / "report.md",
    )

    assert out.exists()
    text = out.read_text()
    for name in ("SPX", "1/N", "60/40", "RiskParity", "ShrinkageGMV", "VolTimed"):
        assert name in text


def test_main_fails_loudly_on_a_price_gap_instead_of_booking_a_silent_zero(tmp_path, monkeypatch):
    # GLD stops printing for the final month of the sample (a trailing gap, which
    # `daily_log_returns` deliberately leaves as NaN rather than forward-filling). The
    # rolling baselines' trailing windows never see that month, so the gap only reaches
    # `run_backtest`, whose row-wise sum used to skip it and book GLD's sleeve at a silent 0%.
    # The pipeline must raise instead.
    def gappy_prices(tickers, start, end, cache_dir, fetch_fn=None):
        prices = _fake_fetch_prices(tickers, start, end, cache_dir)
        last_month = prices.index[-1].to_period("M")
        prices.loc[prices.index.to_period("M") == last_month, "GLD"] = np.nan
        return prices

    monkeypatch.setattr(run_backtest_script.data, "fetch_prices", gappy_prices)
    monkeypatch.setattr(run_backtest_script.data, "fetch_riskfree", _fake_fetch_riskfree)

    with pytest.raises(ValueError, match=r"run_backtest: NaN monthly returns for \['GLD'\]"):
        main(
            data_start="2000-01-01",
            eval_start="2003-06-01",
            cache_dir=tmp_path / "cache",
            out_path=tmp_path / "report.md",
        )
    assert not (tmp_path / "report.md").exists()
