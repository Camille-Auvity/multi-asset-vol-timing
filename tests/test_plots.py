"""Tests for mavt.plots: each chart function must run end-to-end on small synthetic data
and write a real (non-trivial, non-empty) PNG file. We don't inspect pixel content -- just
that the function doesn't raise and that a plausible image file lands on disk."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mavt.plots import (
    plot_drawdowns,
    plot_equity_curves,
    plot_risk_parity_exposure,
    plot_sharpe_by_period,
    plot_voltimed_exposure,
)

_MIN_PNG_BYTES = 1024  # anything smaller is almost certainly a blank/broken image

_STRATEGY_NAMES = ("SPX", "1/N", "60/40", "RiskParity", "ShrinkageGMV", "VolTimed")


def _fake_backtests(n_months: int = 36, seed: int = 0) -> dict[str, pd.DataFrame]:
    idx = pd.date_range("2008-01-31", periods=n_months, freq="ME")
    rng = np.random.default_rng(seed)
    backtests = {}
    for i, name in enumerate(_STRATEGY_NAMES):
        mu = 0.004 + 0.001 * i
        sigma = 0.02 + 0.005 * i
        net = rng.normal(mu, sigma, n_months)
        backtests[name] = pd.DataFrame(
            {"net_return": net, "turnover": 0.05, "cost": 0.0001, "gross_return": net + 0.0001},
            index=idx,
        )
    return backtests


def _fake_weights(n_months: int = 36, seed: int = 1) -> pd.DataFrame:
    idx = pd.date_range("2008-01-31", periods=n_months, freq="ME")
    rng = np.random.default_rng(seed)
    # Keep each row's weights summing to <= 1 so the implicit cash residual is sensible.
    raw = rng.uniform(0.05, 0.35, size=(n_months, 3))
    return pd.DataFrame(raw, index=idx, columns=["SPY", "AGG", "GLD"])


def _assert_real_png(path) -> None:
    assert path.exists(), f"{path} was not created"
    size = path.stat().st_size
    assert size > _MIN_PNG_BYTES, f"{path} is only {size} bytes, looks blank/broken"
    with open(path, "rb") as f:
        header = f.read(8)
    assert header == b"\x89PNG\r\n\x1a\n", f"{path} does not have a valid PNG header"


def test_plot_equity_curves_creates_a_real_png(tmp_path):
    backtests = _fake_backtests()
    out = tmp_path / "equity_curves.png"
    result = plot_equity_curves(backtests, out)
    _assert_real_png(out)
    assert result == out


def test_plot_drawdowns_creates_a_real_png(tmp_path):
    backtests = _fake_backtests()
    out = tmp_path / "drawdowns.png"
    result = plot_drawdowns(backtests, out)
    _assert_real_png(out)
    assert result == out


def test_plot_voltimed_exposure_creates_a_real_png(tmp_path):
    weights = _fake_weights()
    out = tmp_path / "voltimed_exposure.png"
    result = plot_voltimed_exposure(weights, out)
    _assert_real_png(out)
    assert result == out


def test_plot_risk_parity_exposure_creates_a_real_png(tmp_path):
    weights = _fake_weights(seed=2)
    out = tmp_path / "risk_parity_exposure.png"
    result = plot_risk_parity_exposure(weights, out)
    _assert_real_png(out)
    assert result == out


def test_plot_sharpe_by_period_creates_a_real_png(tmp_path):
    backtests = _fake_backtests(n_months=60)
    rf = pd.Series(0.001, index=backtests["SPX"].index)
    sub_periods = [
        ("Full period", backtests["SPX"].index[0].strftime("%Y-%m-%d"), None),
        ("First half", backtests["SPX"].index[0].strftime("%Y-%m-%d"),
         backtests["SPX"].index[29].strftime("%Y-%m-%d")),
        ("Second half", backtests["SPX"].index[30].strftime("%Y-%m-%d"), None),
    ]
    out = tmp_path / "sharpe_by_period.png"
    result = plot_sharpe_by_period(backtests, rf, sub_periods, out)
    _assert_real_png(out)
    assert result == out


def test_plot_functions_create_parent_directories(tmp_path):
    # The pipeline writes into results/plots/, which may not exist yet; each plot function
    # should create its own parent directory rather than requiring the caller to mkdir first.
    backtests = _fake_backtests()
    out = tmp_path / "nested" / "dir" / "equity_curves.png"
    plot_equity_curves(backtests, out)
    _assert_real_png(out)


def test_plot_equity_curves_handles_a_single_strategy(tmp_path):
    backtests = {"SPX": _fake_backtests(n_months=12)["SPX"]}
    out = tmp_path / "equity_curves_single.png"
    plot_equity_curves(backtests, out)
    _assert_real_png(out)
