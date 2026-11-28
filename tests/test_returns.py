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


def test_interior_price_gap_does_not_drop_the_move():
    idx = pd.date_range("2020-01-01", "2020-01-04", freq="D")
    prices = pd.DataFrame({"A": [100.0, float("nan"), 110.0, 110.0]}, index=idx)
    monthly = monthly_returns(daily_log_returns(prices))
    assert monthly.loc["2020-01-31", "A"] == pytest.approx(110.0 / 100.0 - 1.0, rel=1e-6)


def test_ticker_missing_whole_month_is_nan_not_zero():
    jan = pd.date_range("2020-01-01", "2020-01-03", freq="D")
    feb = pd.date_range("2020-02-01", "2020-02-03", freq="D")
    idx = jan.append(feb)
    prices = pd.DataFrame(
        {
            "A": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
            "B": [float("nan")] * 3 + [50.0, 51.0, 52.0],
        },
        index=idx,
    )
    daily = daily_log_returns(prices)
    monthly = monthly_returns(daily)
    var = monthly_realized_variance(daily)
    assert pd.isna(monthly.loc["2020-01-31", "B"])
    assert pd.isna(var.loc["2020-01-31", "B"])
    assert not pd.isna(monthly.loc["2020-02-29", "B"])


def test_trailing_gap_stays_nan_not_zero():
    jan = pd.date_range("2020-01-01", "2020-01-03", freq="D")
    feb = pd.date_range("2020-02-01", "2020-02-03", freq="D")
    idx = jan.append(feb)
    prices = pd.DataFrame({"A": [100.0, 101.0, 102.0] + [float("nan")] * 3}, index=idx)
    daily = daily_log_returns(prices)
    monthly = monthly_returns(daily)
    var = monthly_realized_variance(daily)
    assert monthly.loc["2020-01-31", "A"] == pytest.approx(102.0 / 100.0 - 1.0, rel=1e-6)
    assert pd.isna(monthly.loc["2020-02-29", "A"])
    assert pd.isna(var.loc["2020-02-29", "A"])
