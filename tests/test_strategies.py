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
