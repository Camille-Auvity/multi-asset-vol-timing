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


# ---------------------------------------------------------------------------
# No-trade band (practical analog of the course's ch. 3.8 method-2 cost penalty)
# ---------------------------------------------------------------------------

_BAND = 0.02


def _inputs_for_targets(targets: dict[str, list[float]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """realized_var/target_var whose raw capped target weights (base 0.1, cap 1.0, no row
    scaling while row sums stay <= 1) are exactly `targets`, one output row per list entry.
    A leading month is added because the first month has no prior realized variance."""
    n = len(next(iter(targets.values()))) + 1
    idx = pd.date_range("2020-01-31", periods=n, freq="ME")
    realized_var = pd.DataFrame({t: [0.04] * n for t in targets}, index=idx)
    # raw = 0.1 * target_var / 0.04  =>  target_var = raw * 0.4
    target_var = pd.DataFrame(
        {t: [np.nan] + [w * 0.4 for w in ws] for t, ws in targets.items()}, index=idx
    )
    return realized_var, target_var


def _vt(targets, band=_BAND):
    rv, tv = _inputs_for_targets(targets)
    return vol_timed_weights(rv, tv, base_weight=0.1, sleeve_cap_mult=10.0, no_trade_band=band)


def test_band_holds_the_old_weight_when_the_target_moves_less_than_two_points():
    w = _vt({"A": [0.30, 0.31]})  # 1pp move
    assert w["A"].iloc[0] == pytest.approx(0.30)
    assert w["A"].iloc[1] == pytest.approx(0.30)  # no trade
    # Without the band the same inputs do move.
    assert _vt({"A": [0.30, 0.31]}, band=0.0)["A"].iloc[1] == pytest.approx(0.31)


def test_band_trades_exactly_to_the_new_target_when_it_moves_more_than_two_points():
    w = _vt({"A": [0.30, 0.35]})  # 5pp move
    assert w["A"].iloc[1] == pytest.approx(0.35)


def test_band_compares_against_the_weight_actually_held_not_last_months_target():
    # Small steps accumulate: 0.30 (held) -> 0.31 (hold 0.30) -> 0.315 (still within 2pp
    # of 0.30, hold) -> 0.325 (2.5pp from the *held* 0.30, trade), although each step is
    # under 2pp from the previous month's *target*.
    w = _vt({"A": [0.30, 0.31, 0.315, 0.325]})
    np.testing.assert_allclose(w["A"].to_numpy(), [0.30, 0.30, 0.30, 0.325])


def test_band_is_applied_per_ticker():
    w = _vt({"A": [0.30, 0.31], "B": [0.30, 0.36]})
    assert w["A"].iloc[1] == pytest.approx(0.30)  # held
    assert w["B"].iloc[1] == pytest.approx(0.36)  # traded


def test_first_output_month_takes_the_raw_target_directly():
    rv, tv = _inputs_for_targets({"A": [0.123, 0.5]})
    banded = vol_timed_weights(rv, tv, base_weight=0.1, sleeve_cap_mult=10.0, no_trade_band=0.5)
    assert banded["A"].iloc[0] == pytest.approx(0.123)  # nothing held before -> full move
    assert banded["A"].iloc[1] == pytest.approx(0.123)  # 0.377 < 0.5 band -> hold


def test_band_never_breaches_the_total_exposure_cap_when_sleeves_mix_hold_and_trade():
    # Raw targets sum to 0.99 in both months. Naively, A would be held at 0.40 (1.5pp from
    # its 0.385 target) while B trades up to 0.38 and C down to 0.225: 1.005 > 100%.
    targets = {"A": [0.40, 0.385], "B": [0.30, 0.38], "C": [0.29, 0.225]}
    w = _vt(targets)
    assert w.sum(axis=1).max() <= 1.0 + 1e-12
    # The guard trades the over-target held sleeve (A) to its target; B and C trade anyway.
    np.testing.assert_allclose(w.iloc[1].to_numpy(), [0.385, 0.38, 0.225])


def test_band_never_breaches_sleeve_or_total_caps_on_random_paths():
    rng = np.random.default_rng(31)
    n = 400
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    cols = ["A", "B", "C"]
    # Wide variance swings so both the 2x sleeve cap and the 100% row scaling often bind.
    realized_var = pd.DataFrame(np.exp(rng.normal(np.log(0.03), 0.6, (n, 3))), index=idx, columns=cols)
    target_var = pd.DataFrame(0.03, index=idx, columns=cols)
    banded = vol_timed_weights(realized_var, target_var, no_trade_band=_BAND)
    raw = vol_timed_weights(realized_var, target_var)
    assert banded.index.equals(raw.index)
    assert (banded <= (1 / 3) * 2.0 + 1e-12).all().all()
    assert (banded >= 0).all().all()
    assert (banded.sum(axis=1) <= 1.0 + 1e-12).all()
    # Every held value is either this month's target or the previous month's held value.
    prev = banded.shift(1)
    is_target = np.isclose(banded, raw, rtol=0, atol=1e-15)
    is_held = np.isclose(banded, prev, rtol=0, atol=1e-15)
    assert (is_target | is_held).all()
    # And the band actually suppresses trading.
    assert banded.diff().abs().sum().sum() < raw.diff().abs().sum().sum()


def test_band_transition_out_of_nan_trades_to_the_new_target():
    # pandas/numpy: abs(x - NaN) < band is False, so a NaN prior never "holds".
    assert not (pd.Series([0.3]) - pd.Series([np.nan])).abs().lt(_BAND).iloc[0]
    # B is undefined (NaN target) in the first output month, then valid.
    w = _vt({"A": [0.30, 0.30, 0.30], "B": [np.nan, 0.30, 0.305]})
    assert pd.isna(w["B"].iloc[0])
    assert w["B"].iloc[1] == pytest.approx(0.30)  # trades out of NaN
    assert w["B"].iloc[2] == pytest.approx(0.30)  # then the band applies normally
    # A ticker that goes NaN mid-sample stays NaN (as without the band), and re-entering
    # trades to its new target instead of snapping back to the pre-gap weight.
    w = _vt({"A": [0.30, np.nan, 0.305]})
    assert w["A"].iloc[0] == pytest.approx(0.30)
    assert pd.isna(w["A"].iloc[1])
    assert w["A"].iloc[2] == pytest.approx(0.305)


def test_zero_band_is_the_unbanded_function():
    rng = np.random.default_rng(32)
    idx = pd.date_range("2000-01-31", periods=60, freq="ME")
    rv = pd.DataFrame(np.exp(rng.normal(np.log(0.03), 0.5, (60, 3))), index=idx, columns=list("ABC"))
    tv = pd.DataFrame(0.03, index=idx, columns=list("ABC"))
    pd.testing.assert_frame_equal(vol_timed_weights(rv, tv, no_trade_band=0.0), vol_timed_weights(rv, tv))


def test_negative_band_is_rejected():
    rv, tv = _inputs_for_targets({"A": [0.3]})
    with pytest.raises(ValueError, match="no_trade_band"):
        vol_timed_weights(rv, tv, no_trade_band=-0.01)
