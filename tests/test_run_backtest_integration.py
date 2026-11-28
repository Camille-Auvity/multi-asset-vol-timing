"""End-to-end integration test for the Task 8 CLI script.

Monkeypatches `mavt.data.fetch_prices` / `fetch_riskfree` wholesale (not just their
`fetch_fn` hooks) so `main()` runs its full real wiring -- data -> returns/vol_timing ->
strategies -> backtest -> report -- against a small synthetic multi-year daily series,
long enough to clear the 36-month risk-parity/shrinkage-GMV warm-up, with no network
access.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

import scripts.run_backtest as run_backtest_script
from scripts.run_backtest import main

_SYNTHETIC_START = "2000-01-01"
_SYNTHETIC_END = "2006-12-31"


def _fake_fetch_prices(tickers, start, end, cache_dir, fetch_fn=None):
    idx = pd.date_range(_SYNTHETIC_START, _SYNTHETIC_END, freq="B")
    rng = np.random.default_rng(42)
    data = {}
    for i, ticker in enumerate(tickers):
        daily_log_rets = rng.normal(0.0003, 0.008, len(idx))
        data[ticker] = 100.0 * np.exp(np.cumsum(daily_log_rets)) + i  # tiny offset per ticker
    return pd.DataFrame(data, index=idx)


def _fake_fetch_riskfree(start, end, cache_dir, fetch_fn=None):
    idx = pd.date_range(_SYNTHETIC_START, _SYNTHETIC_END, freq="B")
    # Already in the "monthly decimal rate" convention fetch_riskfree normally returns,
    # at daily frequency -- matching the real function's (deliberate) lack of resampling.
    return pd.Series(0.001, index=idx, name="rf")


def test_target_var_is_in_the_same_annualized_units_as_realized_var():
    # Constant-vol i.i.d. daily returns: realized variance tracks target variance every month,
    # so each sleeve's target/realized ratio is ~1 and total vol-timed exposure must average
    # ~1 (three sleeves at base 1/3). A unit mismatch (un-annualized target vs. *12
    # realized) would instead put exposure at ~1/12.
    from mavt.returns import daily_log_returns, monthly_realized_variance, monthly_returns
    from mavt.vol_timing import vol_timed_weights
    from scripts.run_backtest import _target_var

    idx = pd.date_range("2005-01-01", "2019-12-31", freq="B")
    rng = np.random.default_rng(0)
    daily_vols = {"SPY": 0.011, "AGG": 0.003, "GLD": 0.012}
    prices = pd.DataFrame(
        {t: 100.0 * np.exp(np.cumsum(rng.normal(0.0, v, len(idx)))) for t, v in daily_vols.items()},
        index=idx,
    )
    daily = daily_log_returns(prices)
    realized_var = monthly_realized_variance(daily)
    target_var = _target_var(monthly_returns(daily))

    # Same units: the long-run level of realized variance matches the (walk-forward) target
    # variance, both at the end of the sample and on average over the valid months.
    ratio = realized_var.mean() / target_var.iloc[-1]
    assert ((ratio > 0.8) & (ratio < 1.25)).all(), ratio
    ratio_avg = realized_var.mean() / target_var.mean()
    assert ((ratio_avg > 0.8) & (ratio_avg < 1.25)).all(), ratio_avg

    exposure = vol_timed_weights(realized_var, target_var).sum(axis=1)
    assert 0.85 < exposure.mean() <= 1.0 + 1e-9, exposure.mean()


def test_target_var_is_walk_forward_expanding_variance_through_the_prior_month():
    from scripts.run_backtest import TARGET_VAR_MIN_MONTHS, _target_var

    idx = pd.date_range("2010-01-31", periods=40, freq="ME")
    rng = np.random.default_rng(7)
    rets = pd.DataFrame({"A": rng.normal(0.01, 0.04, 40), "B": rng.normal(0.0, 0.02, 40)}, index=idx)
    tv = _target_var(rets)

    assert tv.index.equals(rets.index) and tv.columns.equals(rets.columns)
    # NaN until TARGET_VAR_MIN_MONTHS *past* returns exist: rows 0..24 are NaN, row 24 is the
    # first valid one and uses rows 0..23 (exactly 24 months), never row 24 itself.
    assert TARGET_VAR_MIN_MONTHS == 24
    assert tv.iloc[:TARGET_VAR_MIN_MONTHS].isna().all().all()
    assert tv.iloc[TARGET_VAR_MIN_MONTHS:].notna().all().all()
    for t in range(TARGET_VAR_MIN_MONTHS, 40):
        for col in rets.columns:
            expected = np.var(rets[col].iloc[:t], ddof=1) * 12
            assert tv[col].iloc[t] == pytest.approx(expected), (t, col)


def test_target_var_at_month_t_ignores_month_t_and_later_returns():
    from scripts.run_backtest import _target_var

    idx = pd.date_range("2010-01-31", periods=36, freq="ME")
    rng = np.random.default_rng(8)
    rets = pd.DataFrame({"A": rng.normal(0.0, 0.03, 36)}, index=idx)
    t = 30
    shocked = rets.copy()
    shocked.iloc[t:] = 0.5  # huge returns from month t onward
    base, alt = _target_var(rets), _target_var(shocked)
    # Through month t, nothing changes; month t+1 is the first to see month t's return.
    pd.testing.assert_series_equal(base["A"].iloc[: t + 1], alt["A"].iloc[: t + 1])
    assert alt["A"].iloc[t + 1] != pytest.approx(base["A"].iloc[t + 1])


def test_monthly_riskfree_uses_the_rate_known_at_the_start_of_each_month():
    from scripts.run_backtest import _monthly_riskfree

    idx = pd.to_datetime(["2020-01-15", "2020-01-31", "2020-02-14", "2020-02-28", "2020-03-31"])
    raw = pd.Series([0.001, 0.002, 0.003, 0.004, 0.005], index=idx, name="rf")
    rf = _monthly_riskfree(raw)
    # Jan has no prior-month rate, so it is dropped (not left as NaN); Feb earns Jan's
    # month-end rate, Mar earns Feb's month-end rate.
    assert list(rf.index) == list(pd.to_datetime(["2020-02-29", "2020-03-31"]))
    assert rf.iloc[0] == pytest.approx(0.002)
    assert rf.iloc[1] == pytest.approx(0.004)
    assert not rf.isna().any()


def test_generate_plots_includes_a_full_period_group_in_the_sharpe_chart(tmp_path, monkeypatch):
    # The real pipeline must prepend a "Full period" group to SUB_PERIODS before calling
    # plot_sharpe_by_period -- otherwise the chart silently drops the single most-referenced
    # number in the report (the full-period Sharpe), even though the function itself supports
    # a full-period bar when the caller asks for one.
    captured = {}

    def fake_plot_sharpe_by_period(backtests, rf, sub_periods, out_path):
        captured["sub_periods"] = sub_periods
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 2000)
        return out_path

    monkeypatch.setattr(run_backtest_script.data, "fetch_prices", _fake_fetch_prices)
    monkeypatch.setattr(run_backtest_script.data, "fetch_riskfree", _fake_fetch_riskfree)
    monkeypatch.setattr(run_backtest_script, "plot_sharpe_by_period", fake_plot_sharpe_by_period)

    main(
        data_start="2000-01-01",
        eval_start="2003-06-01",
        cache_dir=tmp_path / "cache",
        out_path=tmp_path / "report.md",
        plots_dir=tmp_path / "plots",
    )

    sub_periods = captured["sub_periods"]
    assert sub_periods[0][0] == "Full period"
    assert sub_periods[0][1] == "2003-06-01"
    assert sub_periods[0][2] is None
    assert sub_periods[1:] == run_backtest_script.SUB_PERIODS


def test_main_produces_a_report_file_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(run_backtest_script.data, "fetch_prices", _fake_fetch_prices)
    monkeypatch.setattr(run_backtest_script.data, "fetch_riskfree", _fake_fetch_riskfree)

    out = main(
        data_start="2000-01-01",
        eval_start="2003-06-01",
        cache_dir=tmp_path / "cache",
        out_path=tmp_path / "report.md",
        plots_dir=tmp_path / "plots",
    )

    assert out.exists()
    text = out.read_text()
    for name in ("SPX", "1/N", "60/40", "RiskParity", "ShrinkageGMV", "VolTimed"):
        assert name in text

    for chart in (
        "equity_curves.png",
        "drawdowns.png",
        "voltimed_exposure.png",
        "risk_parity_exposure.png",
        "sharpe_by_period.png",
    ):
        chart_path = tmp_path / "plots" / chart
        assert chart_path.exists(), f"{chart} was not generated"
        assert chart_path.stat().st_size > 1024, f"{chart} looks blank/broken"
        assert f"plots/{chart}" in text, f"report.md does not link to {chart}"


def test_main_fails_loudly_on_a_price_gap_instead_of_booking_a_silent_zero(tmp_path, monkeypatch):
    # GLD stops printing for the final month of the sample (a trailing gap, which
    # `daily_log_returns` deliberately leaves as NaN rather than forward-filling). The
    # rolling baselines' trailing windows never see that month, so the gap only reaches
    # `run_backtest`, whose row-wise sum used to skip it and book GLD's sleeve at a silent 0%.
    # The pipeline must raise instead.
    def gappy_prices(tickers, start, end, cache_dir, fetch_fn=None):
        prices = _fake_fetch_prices(tickers, start, end, cache_dir)
        last_month = prices.index[-1].to_period("M")
        prices.loc[prices.index.to_period("M") == last_month, "GLD"] = np.nan
        return prices

    monkeypatch.setattr(run_backtest_script.data, "fetch_prices", gappy_prices)
    monkeypatch.setattr(run_backtest_script.data, "fetch_riskfree", _fake_fetch_riskfree)

    with pytest.raises(ValueError, match=r"run_backtest: NaN monthly returns for \['GLD'\]"):
        main(
            data_start="2000-01-01",
            eval_start="2003-06-01",
            cache_dir=tmp_path / "cache",
            out_path=tmp_path / "report.md",
        )
    assert not (tmp_path / "report.md").exists()


# ---------------------------------------------------------------------------
# Realistic-fixture invariants: different per-asset vols, ~16 years of history spanning
# all three reported sub-periods, a non-trivial risk-free rate.
# ---------------------------------------------------------------------------

_REALISTIC_START = "2005-01-01"
_REALISTIC_END = "2020-12-31"
# (daily drift, daily vol): equity-like, bond-like, gold-like.
_REALISTIC_PARAMS = {"SPY": (0.0004, 0.011), "AGG": (0.00012, 0.003), "GLD": (0.0003, 0.012)}


def _realistic_fetch_prices(tickers, start, end, cache_dir, fetch_fn=None):
    idx = pd.date_range(_REALISTIC_START, _REALISTIC_END, freq="B")
    rng = np.random.default_rng(123)
    data = {}
    for ticker in tickers:
        mu, sigma = _REALISTIC_PARAMS[ticker]
        data[ticker] = 100.0 * np.exp(np.cumsum(rng.normal(mu, sigma, len(idx))))
    return pd.DataFrame(data, index=idx)


def _realistic_fetch_riskfree(start, end, cache_dir, fetch_fn=None):
    idx = pd.date_range(_REALISTIC_START, _REALISTIC_END, freq="B")
    # ~1-4% annualized, already in fetch_riskfree's monthly-decimal convention.
    annual = 0.025 + 0.015 * np.sin(np.arange(len(idx)) / 600.0)
    return pd.Series(annual / 12.0, index=idx, name="rf")


@pytest.fixture
def realistic_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(run_backtest_script.data, "fetch_prices", _realistic_fetch_prices)
    monkeypatch.setattr(run_backtest_script.data, "fetch_riskfree", _realistic_fetch_riskfree)
    kwargs = dict(data_start=_REALISTIC_START, eval_start="2008-01-01", cache_dir=tmp_path / "cache")
    weights, backtests, rf = run_backtest_script.run_pipeline(**kwargs)
    out = main(**kwargs, out_path=tmp_path / "report.md", plots_dir=tmp_path / "plots")
    return weights, backtests, rf, out.read_text()


def test_realistic_vol_timed_exposure_averages_close_to_one(realistic_pipeline):
    weights, backtests, _, _ = realistic_pipeline
    exposure = weights["VolTimed"].loc["2008-01-01":].sum(axis=1)
    # Constant-vol assets: realized variance tracks target variance, so sleeves sit near
    # base weight and total exposure near (and never above) 100% -- not ~1/12.
    assert 0.85 < exposure.mean() <= 1.0 + 1e-9, exposure.mean()
    assert exposure.max() <= 1.0 + 1e-9


def test_realistic_vol_timed_warm_up_ends_before_eval_start(realistic_pipeline):
    weights, backtests, _, _ = realistic_pipeline
    vt = weights["VolTimed"]
    # target_var needs 24 *past* monthly returns (2005-01..2006-12), so from a 2005-01 start
    # the first tradeable month is 2007-01 (the one-month realized-var lag is already covered),
    # a year before 2008-01 and well before the 36-month rolling baselines start.
    assert vt.index[0] == pd.Timestamp("2007-01-31")
    assert vt.index[0] < weights["RiskParity"].index[0] <= pd.Timestamp("2008-01-31")
    assert not vt.isna().any().any()
    assert backtests["VolTimed"].index.equals(backtests["SPX"].index)


def test_realistic_risk_parity_is_not_one_over_n(realistic_pipeline):
    weights, _, _, _ = realistic_pipeline
    rp = weights["RiskParity"].loc["2008-01-01":]
    assert len(rp) > 100
    assert (rp.sub(1.0 / 3.0).abs().max(axis=1) > 0.15).all()
    # Low-vol bonds carry the largest weight under equal risk contribution.
    assert (rp["AGG"] > rp["SPY"]).all() and (rp["AGG"] > rp["GLD"]).all()


def _parse_report_sections(text: str) -> list[tuple[dict[str, float], dict[str, tuple[float, str]]]]:
    """For the full period and each sub-period: ({strategy: Sharpe}, {strategy: (z, label)})."""
    table_row = re.compile(r"^\| (?P<name>[^|]+?) \| (?P<sharpe>-?\d+\.\d+) \|", re.M)
    jkm_line = re.compile(
        r"^- \*\*(?P<name>[^*]+)\*\* vs SPX: z = (?P<z>-?\d+\.\d+), p = [\d.]+ — (?P<label>.+)$", re.M
    )
    full_table = text.split("## Full-period performance", 1)[1].split("## Statistical significance", 1)[0]
    full_jkm = text.split("## Statistical significance vs SPX", 1)[1].split("## Deflated Sharpe", 1)[0]
    blocks = [(full_table, full_jkm)]
    for chunk in text.split("\n### ")[1:]:
        table_part, jkm_part = chunk.split("**Statistical significance vs SPX", 1)
        blocks.append((table_part, jkm_part))
    parsed = []
    for table_part, jkm_part in blocks:
        sharpes = {m["name"]: float(m["sharpe"]) for m in table_row.finditer(table_part)}
        labels = {m["name"]: (float(m["z"]), m["label"]) for m in jkm_line.finditer(jkm_part)}
        parsed.append((sharpes, labels))
    return parsed


def test_realistic_jkm_labels_agree_in_sign_with_the_sharpe_table(realistic_pipeline):
    *_, text = realistic_pipeline
    sections = _parse_report_sections(text)
    assert len(sections) == 4  # full period + 3 sub-periods
    for sharpes, labels in sections:
        assert set(labels) == {"1/N", "60/40", "RiskParity", "ShrinkageGMV", "VolTimed"}
        spx = sharpes["SPX"]
        for name, (z, label) in labels.items():
            diff = sharpes[name] - spx
            if "better than SPX" in label:
                assert diff > 0, (name, sharpes[name], spx, label)
            if "worse than SPX" in label:
                assert diff < 0, (name, sharpes[name], spx, label)
            if abs(diff) > 0.005 and z != 0.0:
                assert np.sign(z) == np.sign(diff), (name, z, diff)


def test_realistic_no_trade_band_guard_fires_and_never_flickers(realistic_pipeline):
    # On this realistic path the per-ticker band alone would push exposure past 100% in
    # several months, so the exposure guard must actually fire here (not only in a toy case).
    from mavt.returns import daily_log_returns, monthly_realized_variance, monthly_returns
    from mavt.vol_timing import vol_timed_weights

    weights, *_ = realistic_pipeline
    band = run_backtest_script.NO_TRADE_BAND
    held = weights["VolTimed"]
    daily = daily_log_returns(_realistic_fetch_prices(run_backtest_script.UNIVERSE, None, None, None))
    raw = vol_timed_weights(
        monthly_realized_variance(daily), run_backtest_script._target_var(monthly_returns(daily))
    )
    assert raw.index.equals(held.index)
    raw_v, held_v = raw.to_numpy(), held.to_numpy()

    # (a) The guard fires (a naive band row would exceed 100%) and the invariant holds.
    naive_breaches = 0
    for t in range(1, len(raw_v)):
        keep = np.abs(raw_v[t] - held_v[t - 1]) < band
        naive_breaches += np.where(keep, held_v[t - 1], raw_v[t]).sum() > 1.0 + 1e-12
    assert naive_breaches > 0
    assert held.sum(axis=1).max() <= 1.0 + 1e-12

    # (b) No flicker from the guard alone. A trade smaller than the band can only come from
    # the guard, which only ever moves a sleeve *down* to its target. So every sub-band move
    # is a decrease, and any move back up afterwards is a genuine band crossing (>= band).
    moves = np.diff(held_v, axis=0)
    sub_band = (np.abs(moves) > 1e-15) & (np.abs(moves) < band)
    assert sub_band.any()
    assert (moves[sub_band] < 0).all()
    ups = moves > 1e-15
    assert (moves[ups] >= band - 1e-12).all()


def test_turnover_penalty_amortization_does_not_change_the_cost_actually_charged(realistic_pipeline):
    # The penalty uses ASSET_COST_BPS / PENALTY_HOLDING_MONTHS inside the optimizer only;
    # run_backtest must still charge the full per-asset one-way rate on realized turnover.
    weights, backtests, *_ = realistic_pipeline
    assert run_backtest_script.PENALTY_HOLDING_MONTHS == 12.0
    for name in ("RiskParity", "ShrinkageGMV", "VolTimed"):
        w = weights[name]
        per_ticker = (w - w.shift(1).fillna(0.0)).abs()
        expected = (per_ticker * run_backtest_script.ASSET_COST_BPS / 1e4).sum(axis=1)
        bt = backtests[name]
        np.testing.assert_allclose(bt["cost"].to_numpy(), expected.loc[bt.index].to_numpy(), atol=1e-15)
