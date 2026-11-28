import pandas as pd
import pytest

from mavt.backtest import run_backtest


def test_static_weights_give_weighted_average_return_before_costs():
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    rets = pd.DataFrame({"A": [0.10, 0.05], "B": [0.0, 0.0]}, index=idx)
    w = pd.Series({"A": 0.5, "B": 0.5})
    cash = pd.Series(0.0, index=idx)
    out = run_backtest(rets, w, cash, cost_bps=0.0)
    assert out["gross_return"].iloc[0] == pytest.approx(0.05)


def test_cash_residual_earns_the_risk_free_rate():
    idx = pd.date_range("2020-01-31", periods=1, freq="ME")
    rets = pd.DataFrame({"A": [0.10]}, index=idx)
    w = pd.Series({"A": 0.5})  # 50% cash residual
    cash = pd.Series({idx[0]: 0.01})
    out = run_backtest(rets, w, cash, cost_bps=0.0)
    assert out["gross_return"].iloc[0] == pytest.approx(0.5 * 0.10 + 0.5 * 0.01)


def test_first_month_turnover_is_the_full_move_from_all_cash():
    idx = pd.date_range("2020-01-31", periods=1, freq="ME")
    rets = pd.DataFrame({"A": [0.0]}, index=idx)
    w = pd.Series({"A": 1.0})
    cash = pd.Series({idx[0]: 0.0})
    out = run_backtest(rets, w, cash, cost_bps=100.0)  # 100 bps = 1%
    assert out["turnover"].iloc[0] == pytest.approx(1.0)
    assert out["cost"].iloc[0] == pytest.approx(0.01)


def test_net_return_is_gross_minus_cost():
    idx = pd.date_range("2020-01-31", periods=1, freq="ME")
    rets = pd.DataFrame({"A": [0.10]}, index=idx)
    w = pd.Series({"A": 1.0})
    cash = pd.Series({idx[0]: 0.0})
    out = run_backtest(rets, w, cash, cost_bps=50.0)
    assert out["net_return"].iloc[0] == pytest.approx(out["gross_return"].iloc[0] - out["cost"].iloc[0])


def test_backtest_aligns_on_the_intersection_when_inputs_cover_different_dates():
    rets_idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    rets = pd.DataFrame({"A": [0.01, 0.02, 0.03]}, index=rets_idx)
    # weights DataFrame is missing the last month, cash_rate is missing the first
    w = pd.DataFrame({"A": [1.0, 1.0]}, index=rets_idx[:2])
    cash = pd.Series({rets_idx[1]: 0.001, rets_idx[2]: 0.001})
    out = run_backtest(rets, w, cash, cost_bps=0.0)
    assert list(out.index) == [rets_idx[1]]  # only the month present in all three inputs


def test_static_weights_have_zero_turnover_after_the_first_month():
    # same target weights every month -> no rebalancing trade after the initial buy-in
    idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    rets = pd.DataFrame({"A": [0.01, 0.02, 0.03], "B": [0.0, 0.0, 0.0]}, index=idx)
    w = pd.Series({"A": 0.5, "B": 0.5})
    cash = pd.Series(0.0, index=idx)
    out = run_backtest(rets, w, cash, cost_bps=5.0)
    assert out["turnover"].iloc[0] == pytest.approx(1.0)  # full move from all cash
    assert out["turnover"].iloc[1] == pytest.approx(0.0)
    assert out["turnover"].iloc[2] == pytest.approx(0.0)


def test_time_varying_weights_turnover_uses_the_previous_aligned_month_as_prior():
    # weights pivot from 100% A to 100% B in month 2 -> one-way turnover of 2.0 that month
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    rets = pd.DataFrame({"A": [0.0, 0.0], "B": [0.0, 0.0]}, index=idx)
    w = pd.DataFrame({"A": [1.0, 0.0], "B": [0.0, 1.0]}, index=idx)
    cash = pd.Series(0.0, index=idx)
    out = run_backtest(rets, w, cash, cost_bps=5.0)
    assert out["turnover"].iloc[0] == pytest.approx(1.0)  # from all-cash into 100% A
    assert out["turnover"].iloc[1] == pytest.approx(2.0)  # sell 100% A, buy 100% B
    assert out["cost"].iloc[1] == pytest.approx(2.0 * 5.0 / 10000.0)


@pytest.mark.parametrize("where", ["returns", "weights", "cash"])
def test_backtest_raises_on_nan_inside_the_aligned_window_instead_of_booking_zero(where):
    idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    rets = pd.DataFrame({"A": [0.01, 0.02, 0.03], "B": [0.0, 0.01, 0.0]}, index=idx)
    w = pd.DataFrame({"A": [0.5, 0.5, 0.5], "B": [0.5, 0.5, 0.5]}, index=idx)
    cash = pd.Series(0.001, index=idx)
    if where == "returns":
        rets.loc[idx[1], "B"] = float("nan")
    elif where == "weights":
        w.loc[idx[1], "A"] = float("nan")
    else:
        cash.loc[idx[1]] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        run_backtest(rets, w, cash, cost_bps=0.0)


def test_backtest_raises_on_nan_return_for_a_static_weight_ticker():
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    rets = pd.DataFrame({"A": [0.01, float("nan")]}, index=idx)
    with pytest.raises(ValueError, match=r"NaN monthly returns.*'A'"):
        run_backtest(rets, pd.Series({"A": 1.0}), pd.Series(0.0, index=idx), cost_bps=0.0)


# ---------------------------------------------------------------------------
# Per-ticker cost schedule (cost_bps as a pd.Series)
# ---------------------------------------------------------------------------


def test_per_ticker_cost_charges_each_tickers_own_rate_on_its_own_turnover():
    # Month 1: buy 60% A + 40% B from cash. Month 2: A 60% -> 30%, B 40% -> 70%.
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    rets = pd.DataFrame({"A": [0.0, 0.0], "B": [0.0, 0.0]}, index=idx)
    w = pd.DataFrame({"A": [0.6, 0.3], "B": [0.4, 0.7]}, index=idx)
    cash = pd.Series(0.0, index=idx)
    rates = pd.Series({"A": 2.0, "B": 5.0})
    out = run_backtest(rets, w, cash, cost_bps=rates)
    # Hand-computed: month 1 = 0.6*2bp + 0.4*5bp = 1.2bp + 2.0bp = 3.2bp
    #                month 2 = 0.3*2bp + 0.3*5bp = 0.6bp + 1.5bp = 2.1bp
    assert out["cost"].iloc[0] == pytest.approx(3.2e-4)
    assert out["cost"].iloc[1] == pytest.approx(2.1e-4)
    # Turnover itself is unchanged by the cost schedule.
    assert out["turnover"].iloc[0] == pytest.approx(1.0)
    assert out["turnover"].iloc[1] == pytest.approx(0.6)
    assert out["net_return"].iloc[1] == pytest.approx(-2.1e-4)


def test_per_ticker_cost_ignores_order_and_extra_tickers_in_the_schedule():
    idx = pd.date_range("2020-01-31", periods=1, freq="ME")
    rets = pd.DataFrame({"SPY": [0.0], "GLD": [0.0]}, index=idx)
    w = pd.Series({"SPY": 0.5, "GLD": 0.5})
    rates = pd.Series({"GLD": 5.0, "AGG": 3.0, "SPY": 2.0})
    out = run_backtest(rets, w, pd.Series(0.0, index=idx), cost_bps=rates)
    assert out["cost"].iloc[0] == pytest.approx((0.5 * 2.0 + 0.5 * 5.0) / 1e4)


def test_uniform_series_matches_the_scalar_cost_path():
    idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    rets = pd.DataFrame({"A": [0.01, -0.02, 0.03], "B": [0.0, 0.01, 0.0]}, index=idx)
    w = pd.DataFrame({"A": [0.2, 0.7, 0.1], "B": [0.5, 0.1, 0.6]}, index=idx)
    cash = pd.Series(0.001, index=idx)
    scalar = run_backtest(rets, w, cash, cost_bps=5.0)
    series = run_backtest(rets, w, cash, cost_bps=pd.Series({"A": 5.0, "B": 5.0}))
    pd.testing.assert_frame_equal(scalar, series)


def test_per_ticker_cost_raises_when_a_traded_ticker_has_no_rate():
    idx = pd.date_range("2020-01-31", periods=1, freq="ME")
    rets = pd.DataFrame({"A": [0.0], "B": [0.0]}, index=idx)
    with pytest.raises(ValueError, match=r"no per-ticker cost rate for \['B'\]"):
        run_backtest(
            rets, pd.Series({"A": 0.5, "B": 0.5}), pd.Series(0.0, index=idx),
            cost_bps=pd.Series({"A": 2.0}),
        )
