import numpy as np
import pandas as pd
import pytest

from mavt.strategies import (
    equal_weight,
    risk_parity_weights,
    shrinkage_gmv_weights,
    sixty_forty,
)


def test_equal_weight_sums_to_one():
    w = equal_weight(["SPY", "AGG", "GLD"])
    assert w.sum() == pytest.approx(1.0)
    assert set(w.index) == {"SPY", "AGG", "GLD"}


def test_sixty_forty_has_no_gold():
    w = sixty_forty()
    assert w["SPY"] == pytest.approx(0.6) and w["AGG"] == pytest.approx(0.4)
    assert "GLD" not in w.index


def test_risk_parity_weights_equalize_risk_contribution_on_diagonal_covariance():
    # independent assets with vols 0.1, 0.2, 0.4 -> ERC weights proportional to 1/vol
    rng = np.random.default_rng(0)
    idx = pd.date_range("2000-01-31", periods=40, freq="ME")
    rets = pd.DataFrame(
        {
            "A": rng.normal(0, 0.10 / np.sqrt(12), 40),
            "B": rng.normal(0, 0.20 / np.sqrt(12), 40),
            "C": rng.normal(0, 0.40 / np.sqrt(12), 40),
        },
        index=idx,
    )
    w = risk_parity_weights(rets, window=36)
    last = w.iloc[-1]
    ratio_ab = last["A"] / last["B"]
    assert ratio_ab == pytest.approx(2.0, rel=0.35)  # 1/0.1 vs 1/0.2, loose tolerance (estimated cov)
    assert last.sum() == pytest.approx(1.0, rel=1e-6)
    assert (last >= -1e-9).all()


def test_erc_solver_moves_off_one_over_n_on_real_scale_monthly_covariance():
    # Realistic *monthly* scale: ~4.5%/month equity, ~1.2%/month bonds, ~5%/month gold ->
    # variances ~2e-3, ~1.4e-4, ~2.5e-3. On a diagonal covariance the exact ERC solution
    # is w_i proportional to 1/vol_i. A solver that stalls at its 1/N starting point on
    # small-magnitude covariances fails this.
    from mavt.strategies import _solve_erc_weights

    vols = np.array([0.045, 0.012, 0.05])
    cov = np.diag(vols**2)
    w = _solve_erc_weights(cov, 3, pd.Timestamp("2010-01-31"))
    w = w / w.sum()
    expected = (1.0 / vols) / (1.0 / vols).sum()
    assert np.max(np.abs(w - 1.0 / 3.0)) > 0.2
    np.testing.assert_allclose(w, expected, atol=1e-4)


def test_erc_solver_avoids_boundary_local_minimum_with_negatively_correlated_bonds():
    # Monthly-scale covariance with bonds negatively correlated to equity and gold (a real
    # pattern). A least-squares risk-contribution objective has a spurious boundary minimum
    # here at w_bonds = 0 (two assets at 1/2 of the risk each); the solver must find the
    # unique interior ERC portfolio instead.
    from mavt.strategies import _solve_erc_weights

    vols = np.array([0.0574, 0.0151, 0.0731])
    corr = np.array([[1.0, -0.244, 0.195], [-0.244, 1.0, -0.207], [0.195, -0.207, 1.0]])
    cov = corr * np.outer(vols, vols)
    w = _solve_erc_weights(cov, 3, pd.Timestamp("2015-10-31"))
    rc = w * (cov @ w) / (w @ cov @ w)
    assert w.sum() == pytest.approx(1.0)
    assert (w > 0.05).all()
    np.testing.assert_allclose(rc, 1.0 / 3.0, atol=1e-4)


def test_risk_parity_weights_differ_from_one_over_n_on_realistic_monthly_returns():
    rng = np.random.default_rng(10)
    n = 60
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    rets = pd.DataFrame(
        {
            "SPY": rng.normal(0.007, 0.045, n),
            "AGG": rng.normal(0.003, 0.012, n),
            "GLD": rng.normal(0.006, 0.05, n),
        },
        index=idx,
    )
    w = risk_parity_weights(rets, window=36)
    # Every month: weights must reflect the very different vols, not sit at 1/N.
    assert (w.sub(1.0 / 3.0).abs().max(axis=1) > 0.15).all()
    assert (w["AGG"] > w["SPY"]).all() and (w["AGG"] > w["GLD"]).all()
    # And they must actually equalize relative risk contributions under the trailing cov.
    last_month_pos = n - 1
    cov = rets.iloc[last_month_pos - 36 : last_month_pos].cov().values
    wl = w.iloc[-1].values
    rc = wl * (cov @ wl) / (wl @ cov @ wl)
    np.testing.assert_allclose(rc, 1.0 / 3.0, atol=1e-3)


def test_shrinkage_gmv_weights_are_long_only_and_sum_to_one():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2000-01-31", periods=40, freq="ME")
    rets = pd.DataFrame(rng.normal(0, 0.03, (40, 3)), columns=["A", "B", "C"], index=idx)
    w = shrinkage_gmv_weights(rets, window=36)
    assert w.iloc[-1].sum() == pytest.approx(1.0, rel=1e-6)
    assert (w.iloc[-1] >= -1e-9).all()


def test_rolling_strategies_exclude_the_warmup_period_instead_of_emitting_nan():
    rng = np.random.default_rng(4)
    idx = pd.date_range("2000-01-31", periods=40, freq="ME")
    rets = pd.DataFrame(rng.normal(0, 0.03, (40, 3)), columns=["A", "B", "C"], index=idx)
    rp = risk_parity_weights(rets, window=36)
    gmv = shrinkage_gmv_weights(rets, window=36)
    # only 40 - 36 = 4 months have a full trailing window
    assert len(rp) == 4 and len(gmv) == 4
    assert not rp.isna().any().any() and not gmv.isna().any().any()
    assert rp.index[0] == idx[36]


class _FakeFailedResult:
    """Stand-in for a scipy OptimizeResult with success=False."""

    def __init__(self, n):
        self.success = False
        self.message = "Iteration limit exceeded"
        self.x = np.full(n, 1.0 / n)


def test_risk_parity_weights_raises_on_slsqp_non_convergence(monkeypatch):
    idx = pd.date_range("2000-01-31", periods=37, freq="ME")
    rets = pd.DataFrame(
        np.random.default_rng(2).normal(0, 0.03, (37, 3)), columns=["A", "B", "C"], index=idx
    )

    def fake_minimize(*args, **kwargs):
        return _FakeFailedResult(3)

    monkeypatch.setattr("mavt.strategies.minimize", fake_minimize)
    with pytest.raises(RuntimeError, match=r"risk_parity_weights.*2003-01-31"):
        risk_parity_weights(rets, window=36)


def test_shrinkage_gmv_weights_raises_on_slsqp_non_convergence(monkeypatch):
    idx = pd.date_range("2000-01-31", periods=37, freq="ME")
    rets = pd.DataFrame(
        np.random.default_rng(3).normal(0, 0.03, (37, 3)), columns=["A", "B", "C"], index=idx
    )

    def fake_minimize(*args, **kwargs):
        return _FakeFailedResult(3)

    monkeypatch.setattr("mavt.strategies.minimize", fake_minimize)
    with pytest.raises(RuntimeError, match=r"shrinkage_gmv_weights.*2003-01-31"):
        shrinkage_gmv_weights(rets, window=36)


@pytest.mark.parametrize("fn", [risk_parity_weights, shrinkage_gmv_weights])
def test_rolling_strategies_raise_clearly_on_nan_in_trailing_window(fn):
    idx = pd.date_range("2000-01-31", periods=40, freq="ME")
    rets = pd.DataFrame(
        np.random.default_rng(6).normal(0, 0.03, (40, 3)), columns=["A", "B", "C"], index=idx
    )
    rets.iloc[20, 1] = np.nan
    with pytest.raises(ValueError, match=r"NaN monthly returns for \['B'\]"):
        fn(rets, window=36)


# ---------------------------------------------------------------------------
# Transaction-cost-aware turnover penalty (course ch. 3.8, method 2)
# ---------------------------------------------------------------------------

from mavt.strategies import (  # noqa: E402
    _solve_erc_weights,
    _solve_erc_weights_penalized,
    _solve_gmv_weights,
    _solve_gmv_weights_penalized,
)

_MONTH = pd.Timestamp("2015-06-30")
# Monthly-scale covariance with negatively correlated bonds (as in the ERC tests above).
_VOLS = np.array([0.0574, 0.0151, 0.0731])
_CORR = np.array([[1.0, -0.244, 0.195], [-0.244, 1.0, -0.207], [0.195, -0.207, 1.0]])
_COV = _CORR * np.outer(_VOLS, _VOLS)
_W_PREV = np.array([0.40, 0.40, 0.20])  # far from both the ERC and the GMV solution
_TICKERS = ["SPY", "AGG", "GLD"]


def _regime_shift_returns(seed: int = 21, n: int = 72) -> pd.DataFrame:
    """Monthly returns whose vols change halfway, so rolling weights keep drifting."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    half = n // 2
    vols_a = np.array([0.045, 0.012, 0.05])
    vols_b = np.array([0.025, 0.02, 0.03])
    draws = np.vstack([rng.normal(0, vols_a, (half, 3)), rng.normal(0, vols_b, (n - half, 3))])
    return pd.DataFrame(draws, index=idx, columns=_TICKERS)


@pytest.mark.parametrize(
    "free_solver, penalized_solver",
    [(_solve_gmv_weights, _solve_gmv_weights_penalized), (_solve_erc_weights, _solve_erc_weights_penalized)],
)
def test_penalized_solution_moves_measurably_less_from_previous_weights(free_solver, penalized_solver):
    w_free = free_solver(_COV, 3, _MONTH)
    w_free = w_free / w_free.sum()
    tc = np.full(3, 10.0 / 1e4)  # 10 bps one-way
    w_pen = penalized_solver(_COV, 3, _MONTH, _W_PREV, tc)
    move_free = np.abs(w_free - _W_PREV).sum()
    move_pen = np.abs(w_pen - _W_PREV).sum()
    assert move_free > 0.3  # the unpenalized solution wants a large trade
    assert move_pen < 0.75 * move_free
    assert w_pen.sum() == pytest.approx(1.0) and (w_pen >= -1e-12).all()
    # Still a real compromise, not a frozen portfolio: it moves towards the free solution.
    assert move_pen > 0.0
    assert np.abs(w_pen - w_free).sum() < np.abs(_W_PREV - w_free).sum()


@pytest.mark.parametrize(
    "free_solver, penalized_solver",
    [(_solve_gmv_weights, _solve_gmv_weights_penalized), (_solve_erc_weights, _solve_erc_weights_penalized)],
)
def test_zero_cost_penalty_recovers_the_unpenalized_solution(free_solver, penalized_solver):
    # With TC = 0 the reformulated problem must reduce to plain GMV / exact ERC -- this pins
    # the ERC barrier rescaling (its unpenalized optimum must be the ERC portfolio itself).
    w_free = free_solver(_COV, 3, _MONTH)
    w_free = w_free / w_free.sum()
    w_pen = penalized_solver(_COV, 3, _MONTH, _W_PREV, np.zeros(3))
    np.testing.assert_allclose(w_pen, w_free, atol=1e-5)


@pytest.mark.parametrize("penalized_solver", [_solve_gmv_weights_penalized, _solve_erc_weights_penalized])
def test_prohibitive_cost_means_no_trade_at_all(penalized_solver):
    w_pen = penalized_solver(_COV, 3, _MONTH, _W_PREV, np.full(3, 0.10))  # 1000 bps
    np.testing.assert_allclose(w_pen, _W_PREV, atol=1e-7)


def test_penalized_gmv_matches_a_brute_force_grid_minimum():
    tc = np.array([2.0, 3.0, 5.0]) / 1e4
    w_pen = _solve_gmv_weights_penalized(_COV, 3, _MONTH, _W_PREV, tc)
    g = np.arange(0.0, 1.0 + 1e-9, 0.002)
    a, b = np.meshgrid(g, g)
    a, b = a.ravel(), b.ravel()
    keep = a + b <= 1.0 + 1e-12
    grid = np.stack([a[keep], b[keep], 1.0 - a[keep] - b[keep]], axis=1)

    def f(w):
        return np.einsum("ij,jk,ik->i", w, _COV, w) + np.abs(w - _W_PREV) @ tc

    assert f(w_pen[None])[0] <= f(grid).min() + 1e-12


@pytest.mark.parametrize("fn", [risk_parity_weights, shrinkage_gmv_weights])
def test_rolling_penalty_cuts_turnover_and_leaves_the_first_month_unpenalized(fn):
    rets = _regime_shift_returns()
    rates = pd.Series({"SPY": 2.0, "AGG": 3.0, "GLD": 5.0})
    free = fn(rets, window=36)
    pen = fn(rets, window=36, cost_bps=rates)
    assert free.index.equals(pen.index)
    # First valid month: no previous weight exists, so it is the plain solution.
    np.testing.assert_allclose(pen.iloc[0].values, free.iloc[0].values, atol=1e-10)
    turnover_free = free.diff().abs().sum(axis=1).iloc[1:].sum()
    turnover_pen = pen.diff().abs().sum(axis=1).iloc[1:].sum()
    # Default 12-month amortization: a real cut in turnover, not a frozen portfolio.
    assert turnover_pen < 0.8 * turnover_free
    assert turnover_pen > 0.2 * turnover_free
    months_traded = (pen.diff().abs().sum(axis=1).iloc[1:] > 1e-6).sum()
    assert months_traded > 0.5 * (len(pen) - 1)
    np.testing.assert_allclose(pen.sum(axis=1), 1.0, atol=1e-9)
    assert (pen >= -1e-12).all().all()


def test_rolling_penalty_uses_the_strategys_own_previous_weight(monkeypatch):
    # w_prev passed at month t must be exactly the weight this function returned at t-1.
    import mavt.strategies as strategies

    seen = []
    real = strategies._solve_gmv_weights_penalized

    def spy(cov, n, month, w_prev, tc):
        seen.append((month, w_prev.copy()))
        return real(cov, n, month, w_prev, tc)

    monkeypatch.setattr(strategies, "_solve_gmv_weights_penalized", spy)
    rets = _regime_shift_returns(n=42)
    out = shrinkage_gmv_weights(rets, window=36, cost_bps=pd.Series({"SPY": 2.0, "AGG": 3.0, "GLD": 5.0}))
    assert [m for m, _ in seen] == list(out.index[1:])
    for (month, w_prev), prev_row in zip(seen, out.iloc[:-1].values):
        np.testing.assert_allclose(w_prev, prev_row, atol=0)


@pytest.mark.parametrize(
    "fn, solver_name",
    [(risk_parity_weights, "_solve_erc_weights"), (shrinkage_gmv_weights, "_solve_gmv_weights")],
)
def test_cost_bps_none_reproduces_the_unpenalized_rolling_solution_exactly(fn, solver_name):
    import mavt.strategies as strategies
    from sklearn.covariance import LedoitWolf

    rets = _regime_shift_returns(n=48)
    out = fn(rets, window=36, cost_bps=None)
    pd.testing.assert_frame_equal(out, fn(rets, window=36))
    solver = getattr(strategies, solver_name)
    for i in range(36, len(rets)):
        trailing = rets.iloc[i - 36 : i]
        cov = trailing.cov().values if fn is risk_parity_weights else LedoitWolf().fit(trailing.values).covariance_
        w = solver(cov, 3, rets.index[i])
        np.testing.assert_array_equal(out.iloc[i - 36].values, w / w.sum())


@pytest.mark.parametrize("fn", [risk_parity_weights, shrinkage_gmv_weights])
def test_penalty_requires_a_cost_rate_for_every_ticker(fn):
    rets = _regime_shift_returns(n=40)
    with pytest.raises(ValueError, match=r"no cost rate for \['GLD'\]"):
        fn(rets, window=36, cost_bps=pd.Series({"SPY": 2.0, "AGG": 3.0}))


@pytest.mark.parametrize("fn", [risk_parity_weights, shrinkage_gmv_weights])
def test_longer_amortization_means_a_weaker_penalty_and_more_turnover(fn):
    rets = _regime_shift_returns()
    rates = pd.Series({"SPY": 2.0, "AGG": 3.0, "GLD": 5.0})

    def turnover(w):
        return w.diff().abs().sum(axis=1).iloc[1:].sum()

    unamortized = turnover(fn(rets, window=36, cost_bps=rates, holding_period_months=1.0))
    amortized = turnover(fn(rets, window=36, cost_bps=rates))  # default: 12 months
    free = turnover(fn(rets, window=36))
    assert unamortized < amortized < free


@pytest.mark.parametrize(
    "fn, solver_name",
    [
        (risk_parity_weights, "_solve_erc_weights_penalized"),
        (shrinkage_gmv_weights, "_solve_gmv_weights_penalized"),
    ],
)
def test_penalty_rate_is_the_one_way_cost_divided_by_the_holding_period(fn, solver_name, monkeypatch):
    import mavt.strategies as strategies

    seen = []
    real = getattr(strategies, solver_name)

    def spy(cov, n, month, w_prev, tc):
        seen.append(tc.copy())
        return real(cov, n, month, w_prev, tc)

    monkeypatch.setattr(strategies, solver_name, spy)
    rets = _regime_shift_returns(n=40)
    rates = pd.Series({"GLD": 5.0, "SPY": 2.0, "AGG": 3.0})  # order must not matter
    assert strategies.DEFAULT_HOLDING_PERIOD_MONTHS == 12.0
    fn(rets, window=36, cost_bps=rates)
    fn(rets, window=36, cost_bps=rates, holding_period_months=6.0)
    np.testing.assert_allclose(seen[0], np.array([2.0, 3.0, 5.0]) / 1e4 / 12.0, rtol=0, atol=1e-18)
    np.testing.assert_allclose(seen[-1], np.array([2.0, 3.0, 5.0]) / 1e4 / 6.0, rtol=0, atol=1e-18)


@pytest.mark.parametrize("fn", [risk_parity_weights, shrinkage_gmv_weights])
def test_holding_period_must_be_positive(fn):
    rets = _regime_shift_returns(n=40)
    with pytest.raises(ValueError, match="holding_period_months"):
        fn(rets, window=36, cost_bps=pd.Series({"SPY": 2.0, "AGG": 3.0, "GLD": 5.0}), holding_period_months=0.0)
