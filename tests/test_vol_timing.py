import numpy as np
import pandas as pd
import pytest

from mavt.vol_timing import vol_timed_weights


def _const_target(realized_var: pd.DataFrame, values: dict[str, float]) -> pd.DataFrame:
    """A time-varying target_var frame (same index/columns as realized_var), constant per
    ticker -- the walk-forward interface with the old per-ticker constants filled in."""
    return pd.DataFrame(
        {t: [values[t]] * len(realized_var) for t in realized_var.columns},
        index=realized_var.index,
    )


def test_sleeve_weight_scales_inversely_with_prior_month_variance():
    idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    realized_var = pd.DataFrame({"A": [0.04, 0.01, 0.04]}, index=idx)
    target_var = _const_target(realized_var, {"A": 0.04})
    # base_weight=0.1 keeps every raw weight well under the 100% global exposure cap, so this
    # isolates the inverse-variance scaling itself (see test below for the global-cap case).
    w = vol_timed_weights(realized_var, target_var, base_weight=0.1, sleeve_cap_mult=10.0)
    # month 2 (iloc 0) uses month 1's realized var (0.04): weight = 0.1 * 0.04/0.04 = 0.1
    # month 3 (iloc 1) uses month 2's realized var (0.01): weight = 0.1 * 0.04/0.01 = 0.4
    assert w["A"].iloc[0] == pytest.approx(0.1)
    assert w["A"].iloc[1] == pytest.approx(0.4)


def test_each_month_uses_its_own_target_var_with_the_prior_months_realized_var():
    # Time-varying target: month t's weight pairs target_var.loc[t] (already walk-forward,
    # built by the caller from data through t-1) with realized_var.loc[t-1].
    idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    realized_var = pd.DataFrame({"A": [0.04, 0.02, 0.08]}, index=idx)
    target_var = pd.DataFrame({"A": [np.nan, 0.02, 0.06]}, index=idx)
    w = vol_timed_weights(realized_var, target_var, base_weight=0.1, sleeve_cap_mult=10.0)
    # Feb: 0.1 * target(Feb)=0.02 / realized(Jan)=0.04 = 0.05
    # Mar: 0.1 * target(Mar)=0.06 / realized(Feb)=0.02 = 0.30
    assert list(w.index) == list(idx[1:])
    assert w.loc[idx[1], "A"] == pytest.approx(0.05)
    assert w.loc[idx[2], "A"] == pytest.approx(0.30)


def test_single_ticker_weight_is_capped_at_one_even_if_sleeve_cap_allows_more():
    # The per-asset sleeve cap (base_weight * sleeve_cap_mult) is a separate, looser limit than
    # the global no-leverage constraint: even a lone ticker's weight must never exceed 1.0.
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    realized_var = pd.DataFrame({"A": [0.01, 0.01]}, index=idx)
    target_var = _const_target(realized_var, {"A": 0.04})
    # raw = 1.0 * 0.04/0.01 = 4.0, sleeve cap = 1.0*10.0 = 10.0 (not binding), but the row-sum
    # (=4.0) exceeds 1.0, so the row is scaled down to exactly 1.0.
    w = vol_timed_weights(realized_var, target_var, base_weight=1.0, sleeve_cap_mult=10.0)
    assert w["A"].iloc[0] == pytest.approx(1.0)


def test_sleeve_weight_is_capped_and_never_negative():
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    realized_var = pd.DataFrame({"A": [1e-6, 1e-6]}, index=idx)
    target_var = _const_target(realized_var, {"A": 0.04})
    w = vol_timed_weights(realized_var, target_var, base_weight=1 / 3, sleeve_cap_mult=2.0)
    assert w["A"].iloc[0] == pytest.approx((1 / 3) * 2.0)
    assert (w >= 0).all().all()


def test_total_exposure_never_exceeds_one_and_residual_is_cash():
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    realized_var = pd.DataFrame(
        {"A": [1e-6, 1e-6], "B": [1e-6, 1e-6], "C": [1e-6, 1e-6]}, index=idx
    )
    target_var = _const_target(realized_var, {"A": 0.04, "B": 0.04, "C": 0.04})
    w = vol_timed_weights(realized_var, target_var, base_weight=1 / 3, sleeve_cap_mult=2.0)
    total = w.sum(axis=1)
    assert (total <= 1.0 + 1e-9).all()
    cash = 1.0 - total
    assert (cash >= -1e-9).all()


def test_first_row_is_dropped_since_there_is_no_prior_month_variance():
    idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    realized_var = pd.DataFrame({"A": [0.04, 0.01, 0.04]}, index=idx)
    target_var = _const_target(realized_var, {"A": 0.04})
    w = vol_timed_weights(realized_var, target_var, base_weight=1.0, sleeve_cap_mult=10.0)
    assert len(w) == 2
    assert w.index[0] == idx[1]


def test_leading_target_var_warm_up_rows_are_dropped():
    # target_var is NaN for every ticker until its expanding window has enough history; those
    # leading months have no tradeable weight and must not reach run_backtest as NaN rows.
    idx = pd.date_range("2020-01-31", periods=5, freq="ME")
    realized_var = pd.DataFrame({"A": [0.04] * 5, "B": [0.04] * 5}, index=idx)
    target_var = pd.DataFrame(
        {"A": [np.nan, np.nan, np.nan, 0.04, 0.04], "B": [np.nan, np.nan, np.nan, 0.04, 0.04]},
        index=idx,
    )
    w = vol_timed_weights(realized_var, target_var, base_weight=0.1, sleeve_cap_mult=10.0)
    assert list(w.index) == list(idx[3:])
    assert not w.isna().any().any()


def test_target_var_must_share_realized_var_index_and_columns():
    idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    realized_var = pd.DataFrame({"A": [0.04, 0.01, 0.04]}, index=idx)
    with pytest.raises(ValueError, match="same index and columns"):
        vol_timed_weights(realized_var, _const_target(realized_var, {"A": 0.04}).iloc[1:])
    with pytest.raises(ValueError, match="same index and columns"):
        vol_timed_weights(realized_var, pd.DataFrame({"B": [0.04] * 3}, index=idx))


def test_nan_realized_variance_propagates_as_nan_without_corrupting_other_tickers():
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    realized_var = pd.DataFrame(
        {"A": [np.nan, np.nan], "B": [1e-6, 1e-6], "C": [1e-6, 1e-6]}, index=idx
    )
    target_var = _const_target(realized_var, {"A": 0.04, "B": 0.04, "C": 0.04})
    w = vol_timed_weights(realized_var, target_var, base_weight=1 / 3, sleeve_cap_mult=2.0)
    assert pd.isna(w["A"].iloc[0])
    assert w["B"].iloc[0] == pytest.approx(0.5)
    assert w["C"].iloc[0] == pytest.approx(0.5)
    assert w[["B", "C"]].sum(axis=1).iloc[0] == pytest.approx(1.0)


def test_nan_target_variance_propagates_as_nan_without_corrupting_other_tickers():
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    realized_var = pd.DataFrame(
        {"A": [1e-6, 1e-6], "B": [1e-6, 1e-6], "C": [1e-6, 1e-6]}, index=idx
    )
    target_var = pd.DataFrame(
        {"A": [np.nan, np.nan], "B": [0.04, 0.04], "C": [0.04, 0.04]}, index=idx
    )
    w = vol_timed_weights(realized_var, target_var, base_weight=1 / 3, sleeve_cap_mult=2.0)
    assert pd.isna(w["A"].iloc[0])
    assert w["B"].iloc[0] == pytest.approx(0.5)
    assert w["C"].iloc[0] == pytest.approx(0.5)
