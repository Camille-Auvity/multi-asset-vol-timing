import numpy as np
import pandas as pd
import pytest

from mavt.vol_timing import vol_timed_weights


def test_sleeve_weight_scales_inversely_with_prior_month_variance():
    idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    realized_var = pd.DataFrame({"A": [0.04, 0.01, 0.04]}, index=idx)
    target_var = pd.Series({"A": 0.04})
    # base_weight=0.1 keeps every raw weight well under the 100% global exposure cap, so this
    # isolates the inverse-variance scaling itself (see test below for the global-cap case).
    w = vol_timed_weights(realized_var, target_var, base_weight=0.1, sleeve_cap_mult=10.0)
    # month 2 (iloc 0) uses month 1's realized var (0.04): weight = 0.1 * 0.04/0.04 = 0.1
    # month 3 (iloc 1) uses month 2's realized var (0.01): weight = 0.1 * 0.04/0.01 = 0.4
    assert w["A"].iloc[0] == pytest.approx(0.1)
    assert w["A"].iloc[1] == pytest.approx(0.4)


def test_single_ticker_weight_is_capped_at_one_even_if_sleeve_cap_allows_more():
    # The per-asset sleeve cap (base_weight * sleeve_cap_mult) is a separate, looser limit than
    # the global no-leverage constraint: even a lone ticker's weight must never exceed 1.0.
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    realized_var = pd.DataFrame({"A": [0.01, 0.01]}, index=idx)
    target_var = pd.Series({"A": 0.04})
    # raw = 1.0 * 0.04/0.01 = 4.0, sleeve cap = 1.0*10.0 = 10.0 (not binding), but the row-sum
    # (=4.0) exceeds 1.0, so the row is scaled down to exactly 1.0.
    w = vol_timed_weights(realized_var, target_var, base_weight=1.0, sleeve_cap_mult=10.0)
    assert w["A"].iloc[0] == pytest.approx(1.0)


def test_sleeve_weight_is_capped_and_never_negative():
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    realized_var = pd.DataFrame({"A": [1e-6, 1e-6]}, index=idx)
    target_var = pd.Series({"A": 0.04})
    w = vol_timed_weights(realized_var, target_var, base_weight=1 / 3, sleeve_cap_mult=2.0)
    assert w["A"].iloc[0] == pytest.approx((1 / 3) * 2.0)
    assert (w >= 0).all().all()


def test_total_exposure_never_exceeds_one_and_residual_is_cash():
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    realized_var = pd.DataFrame(
        {"A": [1e-6, 1e-6], "B": [1e-6, 1e-6], "C": [1e-6, 1e-6]}, index=idx
    )
    target_var = pd.Series({"A": 0.04, "B": 0.04, "C": 0.04})
    w = vol_timed_weights(realized_var, target_var, base_weight=1 / 3, sleeve_cap_mult=2.0)
    total = w.sum(axis=1)
    assert (total <= 1.0 + 1e-9).all()
    cash = 1.0 - total
    assert (cash >= -1e-9).all()


def test_first_row_is_dropped_since_there_is_no_prior_month_variance():
    idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    realized_var = pd.DataFrame({"A": [0.04, 0.01, 0.04]}, index=idx)
    target_var = pd.Series({"A": 0.04})
    w = vol_timed_weights(realized_var, target_var, base_weight=1.0, sleeve_cap_mult=10.0)
    assert len(w) == 2
    assert w.index[0] == idx[1]


def test_nan_realized_variance_propagates_as_nan_without_corrupting_other_tickers():
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    realized_var = pd.DataFrame(
        {"A": [np.nan, np.nan], "B": [1e-6, 1e-6], "C": [1e-6, 1e-6]}, index=idx
    )
    target_var = pd.Series({"A": 0.04, "B": 0.04, "C": 0.04})
    w = vol_timed_weights(realized_var, target_var, base_weight=1 / 3, sleeve_cap_mult=2.0)
    assert pd.isna(w["A"].iloc[0])
    assert w["B"].iloc[0] == pytest.approx(0.5)
    assert w["C"].iloc[0] == pytest.approx(0.5)
    assert w[["B", "C"]].sum(axis=1).iloc[0] == pytest.approx(1.0)
