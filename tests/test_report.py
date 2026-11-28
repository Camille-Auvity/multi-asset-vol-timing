import re

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import skew as scipy_skew

from mavt.report import _dsr_inputs_for_period, _label_vs_spx, build_report
from mavt.stats import annualized_sharpe


def test_report_contains_required_sections_and_never_says_bare_beats():
    idx = pd.date_range("2008-01-31", periods=24, freq="M")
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
    idx = pd.date_range("2008-01-31", periods=24, freq="M")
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
    idx = pd.date_range("2000-01-31", periods=150, freq="M")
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


def test_dsr_inputs_use_best_sharpe_strategy_and_correct_n_trials_skew_kurtosis():
    idx = pd.date_range("2000-01-31", periods=48, freq="M")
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

    sharpes = {
        name: annualized_sharpe(df["net_return"], rf.reindex(df.index))
        for name, df in backtests.items()
    }
    expected_best_name = max(sharpes, key=lambda k: sharpes[k])

    assert best_name == expected_best_name == "High"
    assert best_sharpe == pytest.approx(sharpes["High"])
    assert n_trials == len(backtests) == 3
    assert n_obs == len(backtests[best_name]["net_return"]) == 48

    expected_variance = np.var(list(sharpes.values()), ddof=1)
    assert variance_across_trials == pytest.approx(expected_variance)

    expected_skew = scipy_skew(backtests[best_name]["net_return"])
    expected_kurtosis = scipy_kurtosis(backtests[best_name]["net_return"], fisher=False)
    assert sk == pytest.approx(expected_skew)
    assert ku == pytest.approx(expected_kurtosis)


def test_report_includes_full_period_and_three_subperiod_tables():
    # Long enough history to span all three fixed sub-periods plus the full-period table.
    idx = pd.date_range("2008-01-31", periods=180, freq="M")  # 2008-01 .. 2022-12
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
    idx = pd.date_range("2008-01-31", periods=24, freq="M")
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
    idx = pd.date_range("2008-01-31", periods=24, freq="M")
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
