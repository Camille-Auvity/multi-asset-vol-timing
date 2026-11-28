import pandas as pd
import pytest

from mavt.returns import daily_log_returns, monthly_realized_variance, monthly_returns


def test_monthly_returns_compounds_daily_log_returns():
    idx = pd.date_range("2020-01-01", "2020-01-03", freq="D")
    prices = pd.DataFrame({"A": [100.0, 110.0, 99.0]}, index=idx)
    daily = daily_log_returns(prices)
    monthly = monthly_returns(daily)
    assert monthly.loc["2020-01-31", "A"] == pytest.approx(99.0 / 100.0 - 1.0, rel=1e-6)


def test_monthly_realized_variance_is_sum_of_squared_daily_returns_annualized():
    idx = pd.date_range("2020-01-01", "2020-01-03", freq="D")
    prices = pd.DataFrame({"A": [100.0, 101.0, 99.99]}, index=idx)
    daily = daily_log_returns(prices)
    var = monthly_realized_variance(daily)
    expected = (daily["A"] ** 2).sum() * 12
    assert var.loc["2020-01-31", "A"] == pytest.approx(expected, rel=1e-6)
