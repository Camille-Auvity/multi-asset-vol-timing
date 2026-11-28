import re

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import skew as scipy_skew

from mavt.report import _dsr_inputs_for_period, _label_vs_spx, build_report
from mavt.stats import annualized_sharpe


def test_report_contains_required_sections_and_never_says_bare_beats():
    idx = pd.date_range("2008-01-31", periods=24, freq="ME")
    rng = np.random.default_rng(3)

    def fake_bt(mu):
        r = rng.normal(mu, 0.03, 24)
        return pd.DataFrame({"net_return": r, "turnover": 0.1}, index=idx)

    backtests = {"SPX": fake_bt(0.006), "1/N": fake_bt(0.005), "VolTimed": fake_bt(0.007)}
    rf = pd.Series(0.001, index=idx)
    report = build_report(backtests, rf)
    assert "Sharpe" in report and "Deflated Sharpe" in report
    assert "statistically distinguishable" in report or "not statistically distinguishable" in report
    assert "beats SPX" not in report.lower().replace("not statistically", "")


def test_report_never_contains_bare_beats_or_loses_language():
    idx = pd.date_range("2008-01-31", periods=24, freq="ME")
    rng = np.random.default_rng(11)

    def fake_bt(mu):
        r = rng.normal(mu, 0.03, 24)
        return pd.DataFrame({"net_return": r, "turnover": 0.1}, index=idx)

    backtests = {"SPX": fake_bt(0.006), "1/N": fake_bt(0.005), "VolTimed": fake_bt(0.007)}
    rf = pd.Series(0.001, index=idx)
    report = build_report(backtests, rf)
    lowered = report.lower()
    assert "beats spx" not in lowered
    assert "loses to spx" not in lowered
    assert "underperforms spx" not in lowered
    assert "outperforms spx" not in lowered


# ---------------------------------------------------------------------------
# Honest-labelling policy: the three-way rule, each direction
# ---------------------------------------------------------------------------


def test_label_vs_spx_better_when_p_below_threshold_and_z_positive():
    assert _label_vs_spx(z=2.5, p=0.01) == "statistically distinguishable better than SPX"


def test_label_vs_spx_worse_when_p_below_threshold_and_z_negative():
    assert _label_vs_spx(z=-2.5, p=0.01) == "statistically distinguishable worse than SPX"


def test_label_vs_spx_not_distinguishable_when_p_at_or_above_threshold():
    # Not distinguishable regardless of the sign of z, since p >= 0.05.
    assert _label_vs_spx(z=2.5, p=0.05) == "not statistically distinguishable from SPX"
    assert _label_vs_spx(z=-2.5, p=0.90) == "not statistically distinguishable from SPX"


def test_report_fires_all_three_labels_in_the_actual_report_text():
    # Construct three non-SPX strategies against a common SPX series, each engineered to
    # land in one of the three label buckets (large n for genuine statistical power so the
    # "better"/"worse" cases are not noise-driven flukes).
    idx = pd.date_range("2000-01-31", periods=150, freq="ME")
    rng = np.random.default_rng(42)

    spx = pd.Series(rng.normal(0.004, 0.03, 150), index=idx)
    better = pd.Series(rng.normal(0.014, 0.03, 150), index=idx)  # materially higher mean, same vol
    worse = pd.Series(rng.normal(-0.006, 0.03, 150), index=idx)  # materially lower mean, same vol
    same = spx.copy()  # identical series -> z=0, p=1 -> not distinguishable

    def as_df(net):
        return pd.DataFrame({"net_return": net, "turnover": 0.1}, index=idx)

    backtests = {
        "SPX": as_df(spx),
        "Better": as_df(better),
        "Worse": as_df(worse),
        "Same": as_df(same),
    }
    rf = pd.Series(0.0, index=idx)
    report = build_report(backtests, rf)

    def line_for(name):
        match = re.search(rf"\*\*{re.escape(name)}\*\*.*", report)
        assert match, f"no JKM line found for {name} in report:\n{report}"
        return match.group(0)

    better_line = line_for("Better")
    worse_line = line_for("Worse")
    same_line = line_for("Same")

    assert "statistically distinguishable better than SPX" in better_line
    assert "worse" not in better_line.split("better than SPX")[0]

    assert "statistically distinguishable worse than SPX" in worse_line

    assert "not statistically distinguishable from SPX" in same_line


# ---------------------------------------------------------------------------
# Deflated Sharpe Ratio input convention
# ---------------------------------------------------------------------------


def _section_after(report: str, heading: str) -> str:
    """Return the report text between `heading` and the next '##'/'###' heading."""
    start = report.index(heading)
    rest = report[start + len(heading):]
    cut_points = [i for i in (rest.find("\n### "), rest.find("\n## ")) if i != -1]
    if cut_points:
        rest = rest[: min(cut_points)]
    return rest


def test_jkm_label_is_computed_per_subperiod_not_repeated_from_full_period():
    # A single non-SPX strategy ("Regime") whose relationship to SPX genuinely differs by
    # regime: materially better in the GFC sub-period, identical (not distinguishable) in
    # the calm-bull sub-period, materially worse in the COVID+ sub-period. If the report
    # just repeated one blanket full-period label three times, these three sections could
    # not legitimately show three different labels.
    rng = np.random.default_rng(21)

    idx_a = pd.date_range("2008-01-31", periods=24, freq="ME")  # GFC window
    idx_b = pd.date_range("2010-01-31", periods=120, freq="ME")  # calm-bull window
    idx_c = pd.date_range("2020-01-31", periods=48, freq="ME")  # COVID+ window

    spx_a = pd.Series(rng.normal(0.004, 0.02, 24), index=idx_a)
    regime_a = pd.Series(rng.normal(0.004 + 0.03, 0.02, 24), index=idx_a)  # better

    spx_b = pd.Series(rng.normal(0.004, 0.02, 120), index=idx_b)
    regime_b = spx_b.copy()  # identical -> not distinguishable

    spx_c = pd.Series(rng.normal(0.004, 0.02, 48), index=idx_c)
    regime_c = pd.Series(rng.normal(0.004 - 0.03, 0.02, 48), index=idx_c)  # worse

    spx_net = pd.concat([spx_a, spx_b, spx_c])
    regime_net = pd.concat([regime_a, regime_b, regime_c])

    def as_df(net):
        return pd.DataFrame({"net_return": net, "turnover": 0.1}, index=net.index)

    backtests = {"SPX": as_df(spx_net), "Regime": as_df(regime_net)}
    rf = pd.Series(0.0, index=spx_net.index)
    report = build_report(backtests, rf)

    gfc_section = _section_after(report, "### 2008-01 to 2009-12 (GFC)")
    bull_section = _section_after(report, "### 2010-01 to 2019-12 (calm bull)")
    covid_section = _section_after(report, "### 2020-01 to latest (COVID + rate-hike regime)")

    assert "statistically distinguishable better than SPX" in gfc_section
    assert "not statistically distinguishable from SPX" in bull_section
    assert "statistically distinguishable worse than SPX" in covid_section

    # Not just one blanket label copy-pasted three times.
    labels_seen = {
        label
        for label in (
            "statistically distinguishable better than SPX",
            "statistically distinguishable worse than SPX",
            "not statistically distinguishable from SPX",
        )
        if label in gfc_section or label in bull_section or label in covid_section
    }
    assert len(labels_seen) == 3


def test_jkm_subperiod_section_flags_insufficient_data_instead_of_a_spurious_verdict():
    # "Late" strategy only has history starting in 2015 (e.g. a 36-month-warm-up baseline
    # whose first valid weights land after the GFC sub-period entirely) -> the GFC
    # sub-period slice for "Late" is empty. The JKM comparison for that sub-period must say
    # so explicitly, not silently report "not statistically distinguishable from SPX" as if
    # a real (if null) comparison had been run.
    idx_full = pd.date_range("2008-01-31", periods=180, freq="ME")
    idx_late = pd.date_range("2015-01-31", periods=96, freq="ME")  # starts well after GFC
    rng = np.random.default_rng(31)

    spx_net = pd.Series(rng.normal(0.006, 0.03, 180), index=idx_full)
    late_net = pd.Series(rng.normal(0.006, 0.03, 96), index=idx_late)

    backtests = {
        "SPX": pd.DataFrame({"net_return": spx_net, "turnover": 0.1}, index=idx_full),
        "Late": pd.DataFrame({"net_return": late_net, "turnover": 0.1}, index=idx_late),
    }
    rf = pd.Series(0.001, index=idx_full)
    report = build_report(backtests, rf)

    gfc_section = _section_after(report, "### 2008-01 to 2009-12 (GFC)")
    assert "insufficient data" in gfc_section
    assert "not statistically distinguishable from SPX" not in gfc_section

    # The later sub-periods, where "Late" does have history, must still get a real verdict.
    bull_section = _section_after(report, "### 2010-01 to 2019-12 (calm bull)")
    covid_section = _section_after(report, "### 2020-01 to latest (COVID + rate-hike regime)")
    assert "insufficient data for a JKM comparison" not in bull_section
    assert "insufficient data for a JKM comparison" not in covid_section


def test_dsr_inputs_use_best_sharpe_strategy_and_correct_n_trials_skew_kurtosis():
    idx = pd.date_range("2000-01-31", periods=48, freq="ME")
    rng = np.random.default_rng(7)

    def as_df(net):
        return pd.DataFrame({"net_return": net, "turnover": 0.1}, index=idx)

    spx_net = pd.Series(rng.normal(0.004, 0.03, 48), index=idx)
    low_net = pd.Series(rng.normal(0.001, 0.03, 48), index=idx)
    high_net = pd.Series(rng.normal(0.02, 0.025, 48), index=idx)  # should be best Sharpe

    backtests = {"SPX": as_df(spx_net), "Low": as_df(low_net), "High": as_df(high_net)}
    rf = pd.Series(0.0005, index=idx)

    best_name, best_sharpe, n_obs, n_trials, variance_across_trials, sk, ku = (
        _dsr_inputs_for_period(backtests, rf)
    )

    # SPX is the benchmark, not a strategy variant: it is excluded from the trial set.
    trial_sharpes = {
        name: annualized_sharpe(df["net_return"], rf.reindex(df.index))
        for name, df in backtests.items()
        if name != "SPX"
    }
    expected_best_name = max(trial_sharpes, key=lambda k: trial_sharpes[k])

    assert best_name == expected_best_name == "High"
    assert best_sharpe == pytest.approx(trial_sharpes["High"])
    assert n_trials == len(backtests) - 1 == 2
    assert n_obs == len(backtests[best_name]["net_return"]) == 48

    expected_variance = np.var(list(trial_sharpes.values()), ddof=1)
    assert variance_across_trials == pytest.approx(expected_variance)

    expected_skew = scipy_skew(backtests[best_name]["net_return"])
    expected_kurtosis = scipy_kurtosis(backtests[best_name]["net_return"], fisher=False)
    assert sk == pytest.approx(expected_skew)
    assert ku == pytest.approx(expected_kurtosis)


def test_dsr_receives_de_annualized_sharpe_and_variance(monkeypatch):
    # deflated_sharpe_ratio's Mertens standard error is in per-observation units, and n_obs
    # counts *monthly* returns, so the report must pass the monthly Sharpe
    # (annualized / sqrt(12)) and the monthly cross-trial variance (annualized / 12).
    import mavt.report as report_mod

    idx = pd.date_range("2008-01-31", periods=120, freq="ME")
    rng = np.random.default_rng(41)

    def as_df(net):
        return pd.DataFrame({"net_return": net, "turnover": 0.1}, index=idx)

    backtests = {
        "SPX": as_df(pd.Series(rng.normal(0.006, 0.04, 120), index=idx)),
        "A": as_df(pd.Series(rng.normal(0.004, 0.02, 120), index=idx)),
        "B": as_df(pd.Series(rng.normal(0.009, 0.03, 120), index=idx)),
    }
    rf = pd.Series(0.001, index=idx)
    _, ann_sharpe, n_obs, n_trials, ann_var, _, _ = _dsr_inputs_for_period(backtests, rf)

    captured = {}

    def spy_dsr(**kwargs):
        captured.update(kwargs)
        return 0.5

    monkeypatch.setattr(report_mod, "deflated_sharpe_ratio", spy_dsr)
    build_report(backtests, rf)

    assert captured["sharpe"] == pytest.approx(ann_sharpe / np.sqrt(12))
    assert captured["sharpe_variance_across_trials"] == pytest.approx(ann_var / 12)
    assert captured["n_obs"] == n_obs == 120
    assert captured["n_trials"] == n_trials == 2


def test_report_includes_full_period_and_three_subperiod_tables():
    # Long enough history to span all three fixed sub-periods plus the full-period table.
    idx = pd.date_range("2008-01-31", periods=180, freq="ME")  # 2008-01 .. 2022-12
    rng = np.random.default_rng(5)

    def fake_bt(mu):
        r = rng.normal(mu, 0.03, 180)
        return pd.DataFrame({"net_return": r, "turnover": 0.1}, index=idx)

    backtests = {"SPX": fake_bt(0.006), "1/N": fake_bt(0.005)}
    rf = pd.Series(0.001, index=idx)
    report = build_report(backtests, rf)

    assert "2008" in report and "2009" in report
    assert "2010" in report and "2019" in report
    assert "2020" in report
    # four stats tables expected: full period + 3 sub-periods, each with a CVaR column.
    assert report.count("CVaR") >= 4


def test_report_does_not_crash_and_labels_insufficient_data_for_unreached_subperiod():
    # Only 24 months starting 2008-01: the 2010-19 and 2020-latest sub-periods have zero
    # observations in this slice. Must not crash, and must not render a misleading "nan%".
    idx = pd.date_range("2008-01-31", periods=24, freq="ME")
    rng = np.random.default_rng(13)

    def fake_bt(mu):
        r = rng.normal(mu, 0.03, 24)
        return pd.DataFrame({"net_return": r, "turnover": 0.1}, index=idx)

    backtests = {"SPX": fake_bt(0.006), "1/N": fake_bt(0.005)}
    rf = pd.Series(0.001, index=idx)
    report = build_report(backtests, rf)
    assert "nan%" not in report
    assert "insufficient data" in report


def test_cvar_is_labelled_and_signed_in_report_table():
    idx = pd.date_range("2008-01-31", periods=24, freq="ME")
    rng = np.random.default_rng(9)

    def fake_bt(mu):
        r = rng.normal(mu, 0.03, 24)
        return pd.DataFrame({"net_return": r, "turnover": 0.1}, index=idx)

    backtests = {"SPX": fake_bt(0.006), "1/N": fake_bt(0.005)}
    rf = pd.Series(0.001, index=idx)
    report = build_report(backtests, rf)
    assert "CVaR" in report
    # The CVaR column header must make the signed-loss convention explicit.
    assert re.search(r"CVaR[^\n|]*sign", report, re.IGNORECASE)


def _line_for(report: str, name: str, section: str | None = None) -> str:
    text = _section_after(report, section) if section else report
    match = re.search(rf"- \*\*{re.escape(name)}\*\* vs SPX.*", text)
    assert match, f"no JKM line for {name}"
    return match.group(0)


def test_mostly_cash_strategy_with_equal_excess_sharpe_is_not_distinguishable_from_spx():
    # A 90%-cash strategy rf + 0.1*(spx - rf): identical *excess* Sharpe to SPX, but a much
    # higher *raw*-return Sharpe. The report's JKM verdict must follow the excess-return
    # convention used by its own Sharpe table, i.e. "not statistically distinguishable".
    n = 226
    idx = pd.date_range("2008-01-31", periods=n, freq="ME")
    rng = np.random.default_rng(17)
    rf = pd.Series(0.002 + 0.001 * np.sin(np.arange(n) / 12.0), index=idx)
    spx = pd.Series(rng.normal(0.008, 0.045, n), index=idx)
    mostly_cash = rf + 0.1 * (spx - rf)

    def as_df(net):
        return pd.DataFrame({"net_return": net, "turnover": 0.1}, index=idx)

    report = build_report({"SPX": as_df(spx), "VolTimed": as_df(mostly_cash)}, rf)
    full_line = _line_for(report, "VolTimed", "## Statistical significance vs SPX")
    assert "not statistically distinguishable from SPX" in full_line
    assert "better than SPX" not in report


def test_report_opens_with_methodology_and_limitations_disclosure():
    idx = pd.date_range("2008-01-31", periods=24, freq="ME")
    rng = np.random.default_rng(3)
    backtests = {
        name: pd.DataFrame({"net_return": rng.normal(0.005, 0.03, 24), "turnover": 0.1}, index=idx)
        for name in ("SPX", "1/N", "VolTimed")
    }
    report = build_report(backtests, pd.Series(0.001, index=idx), cost_bps=5.0)
    assert "## Methodology & limitations" in report
    # Disclosure comes before any results.
    assert report.index("## Methodology & limitations") < report.index("## Full-period performance")
    section = _section_after(report, "## Methodology & limitations").lower()
    for must_mention in ("spy", "agg", "gld", "no leverage", "5 bps", "36-month",
                         "excess-of-risk-free", "target_var", "expanding-window", "month t-1",
                         "24 past months", "no look-ahead", "end of the prior month"):
        assert must_mention in section, must_mention
    # The old full-sample target_var look-ahead disclosure is gone (it is no longer true).
    assert "full-sample" not in section and "disclosed look-ahead" not in section


def test_methodology_states_the_per_asset_cost_schedule_when_given_a_series():
    idx = pd.date_range("2008-01-31", periods=24, freq="ME")
    rng = np.random.default_rng(5)
    backtests = {
        name: pd.DataFrame(
            {"net_return": rng.normal(0.005, 0.03, 24), "turnover": 0.1, "cost": 2.5e-5},
            index=idx,
        )
        for name in ("SPX", "VolTimed")
    }
    schedule = pd.Series({"SPY": 2.0, "AGG": 3.0, "GLD": 5.0})
    report = build_report(backtests, pd.Series(0.001, index=idx), cost_bps=schedule)
    section = _section_after(report, "## Methodology & limitations")
    assert "SPY 2 bps, AGG 3 bps, GLD 5 bps" in section
    assert "5 bps per unit of one-way turnover" not in section
    # The stats table reports each strategy's average monthly cost (2.5e-5 = 0.25 bps).
    assert "Avg Monthly Cost" in report
    assert re.search(r"^\| VolTimed \|.*\| 0\.25 bps \|$", report, re.M)


def test_methodology_discloses_the_turnover_penalty_only_when_active():
    idx = pd.date_range("2008-01-31", periods=24, freq="ME")
    rng = np.random.default_rng(6)
    backtests = {
        name: pd.DataFrame({"net_return": rng.normal(0.005, 0.03, 24), "turnover": 0.1}, index=idx)
        for name in ("SPX", "RiskParity")
    }
    rf = pd.Series(0.001, index=idx)
    on = _section_after(build_report(backtests, rf, turnover_penalty=True), "## Methodology & limitations")
    off = _section_after(build_report(backtests, rf), "## Methodology & limitations")
    assert "Turnover penalty" in on and "method 2" in on and "|w_i - w_prev,i|" in on
    assert "12-month holding period" in on and "full one-way rate is what is charged" in on
    assert "Turnover penalty" not in off


def test_methodology_discloses_the_no_trade_band_only_when_active():
    idx = pd.date_range("2008-01-31", periods=24, freq="ME")
    rng = np.random.default_rng(7)
    backtests = {
        name: pd.DataFrame({"net_return": rng.normal(0.005, 0.03, 24), "turnover": 0.1}, index=idx)
        for name in ("SPX", "VolTimed")
    }
    rf = pd.Series(0.001, index=idx)
    on = _section_after(build_report(backtests, rf, no_trade_band=0.02), "## Methodology & limitations")
    off = _section_after(build_report(backtests, rf), "## Methodology & limitations")
    assert "No-trade band (VolTimed)" in on and "2 percentage points" in on
    assert "No-trade band" not in off
