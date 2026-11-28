import pandas as pd
import pytest

from mavt.data import fetch_prices, fetch_riskfree


def test_fetch_prices_caches_and_merges(tmp_path):
    calls = []
    def fake_fetch(tickers, start, end):
        calls.append(tickers)
        idx = pd.date_range("2020-01-01", periods=3, freq="D")
        return pd.DataFrame({t: [1.0, 2.0, 3.0] for t in tickers}, index=idx)
    df1 = fetch_prices(["SPY", "AGG"], "2020-01-01", "2020-01-03", tmp_path, fetch_fn=fake_fetch)
    assert list(df1.columns) == ["SPY", "AGG"]
    assert len(calls) == 1
    df2 = fetch_prices(["SPY", "AGG"], "2020-01-01", "2020-01-03", tmp_path, fetch_fn=fake_fetch)
    assert len(calls) == 1  # second call hits the cache, no new fetch


def test_fetch_riskfree_converts_percent_to_monthly_decimal(tmp_path):
    def fake_fetch(start, end):
        idx = pd.date_range("2020-01-01", periods=2, freq="D")
        return pd.Series([6.0, 6.0], index=idx)  # 6% annualized
    rf = fetch_riskfree("2020-01-01", "2020-01-02", tmp_path, fetch_fn=fake_fetch)
    assert rf.iloc[0] == pytest.approx(0.06 / 12)


def test_fetch_prices_orders_columns_as_requested(tmp_path):
    def fake_fetch(tickers, start, end):
        idx = pd.date_range("2020-01-01", periods=2, freq="D")
        return pd.DataFrame({t: [1.0, 2.0] for t in sorted(tickers)}, index=idx)
    df = fetch_prices(["SPY", "AGG"], "2020-01-01", "2020-01-02", tmp_path, fetch_fn=fake_fetch)
    assert list(df.columns) == ["SPY", "AGG"]


def test_fetch_prices_rejects_empty_result_without_caching(tmp_path):
    def fake_fetch(tickers, start, end):
        return pd.DataFrame()
    with pytest.raises(ValueError):
        fetch_prices(["SPY", "AGG"], "2020-01-01", "2020-01-03", tmp_path, fetch_fn=fake_fetch)
    assert list(tmp_path.glob("*.parquet")) == []


def test_fetch_prices_rejects_all_nan_column_without_caching(tmp_path):
    def fake_fetch(tickers, start, end):
        idx = pd.date_range("2020-01-01", periods=3, freq="D")
        return pd.DataFrame({"SPY": [1.0, 2.0, 3.0], "AGG": [float("nan")] * 3}, index=idx)
    with pytest.raises(ValueError, match="AGG"):
        fetch_prices(["SPY", "AGG"], "2020-01-01", "2020-01-03", tmp_path, fetch_fn=fake_fetch)
    assert list(tmp_path.glob("*.parquet")) == []


def test_fetch_riskfree_rejects_all_nan_without_caching(tmp_path):
    def fake_fetch(start, end):
        idx = pd.date_range("2020-01-01", periods=2, freq="D")
        return pd.Series([float("nan"), float("nan")], index=idx)
    with pytest.raises(ValueError):
        fetch_riskfree("2020-01-01", "2020-01-02", tmp_path, fetch_fn=fake_fetch)
    assert list(tmp_path.glob("*.parquet")) == []
