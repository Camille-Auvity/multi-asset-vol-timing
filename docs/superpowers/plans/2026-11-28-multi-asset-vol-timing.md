# Multi-Asset Vol-Timing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone, tested Python engine that backtests a per-asset volatility-managed multi-asset portfolio (equity/bonds/gold) against SPX, 1/N, 60/40, risk parity and shrinkage-GMV, with honest statistical reporting on whether it beats SPX.

**Architecture:** A small `mavt` package with one module per responsibility (data → returns/vol → strategies → backtest → stats → report), driven by one CLI script that produces a markdown report. All strategies share the same backtest loop and cost model so comparisons are apples-to-apples.

**Tech Stack:** Python 3.11+, pandas, numpy, scipy (optimization), yfinance (data), matplotlib (plots), pytest.

**Spec:** [`DESIGN.md`](../../../DESIGN.md)

## Global Constraints

- No leverage, no shorting: every strategy's total invested exposure is capped at 100%; any shortfall sits in cash earning the risk-free rate (DESIGN.md, "Decided").
- Free data only: yfinance daily adjusted close for tickers, no paid feeds.
- Universe (MVP): equity = `SPY`, bonds = `AGG`, gold = `GLD`. The 60/40 benchmark uses `SPY`/`AGG` only (classic definition), not gold.
- Risk-free proxy: `^IRX` (13-week T-bill, quoted as an annualized percent yield).
- Rebalancing: monthly.
- Transaction cost: 5 bps per unit of one-way turnover, charged every rebalance to every strategy.
- Vol-timing mechanics (Approach A, decided): per-asset sleeves, weight `w_i,t = min(base_i * target_var_i / realized_var_i,(t-1), 2*base_i)` with `base_i = 1/3`; if `sum(w_t) > 1`, scale all sleeves down proportionally to sum to 1; otherwise the remainder is held in cash. `target_var_i` is the full-sample variance of asset *i*'s monthly log returns (Moreira-Muir convention, accepted mild look-ahead on the scale constant only — documented, not hidden).
- Data download starts at `2004-11-18` (GLD inception). Strategy comparison (the reported track record) starts `2008-01`, once a 36-month trailing window is available for the risk-parity and shrinkage-GMV baselines, and runs through the latest fully completed month.
- Reporting policy (decided): no strategy vs. SPX comparison is ever reported as a bare "beats/doesn't beat" — always Sharpe difference + Jobson-Korkie-Memmel (Memmel 2003) p-value/CI, labelled "statistically distinguishable better/worse" or "not statistically distinguishable," plus the Deflated Sharpe Ratio (Bailey & López de Prado 2014) computed across the 6 strategies compared (SPX, 1/N, 60/40, risk parity, shrinkage-GMV, vol-timed sleeves).
- Sub-periods for the regime breakdown: `2008-01–2009-12` (GFC), `2010-01–2019-12` (calm bull), `2020-01–latest` (COVID + rate-hike regime).

## Review Focus

- Missing/misaligned data: a ticker has a gap or a different trading calendar than the others on some date — monthly alignment across `SPY`/`AGG`/`GLD`/`^IRX` must not silently drop or misalign a month.
- Near-zero realized variance in a very calm month — the vol-timing weight formula (`target_var / realized_var`) must not blow up or divide by zero; the cap must visibly bind.
- Warm-up boundary — before 36 months of history exist, risk parity and shrinkage-GMV have no valid trailing covariance; the backtest must not emit NaN weights or silently start comparisons at different dates per strategy.
- First-period turnover — the very first rebalance has no prior weights to diff against; the cost model must have one explicit, tested convention (treat prior weights as all-cash) rather than an accidental NaN or an inflated/deflated cost.
- Small-sample statistics — the Jobson-Korkie-Memmel test and Deflated Sharpe Ratio run on ~226 monthly observations; they must degrade to "not statistically distinguishable" rather than crash or silently report false significance when variance estimates are noisy.

---

### Task 1: Data layer

**Files:**
- Create: `src/mavt/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Produces: `fetch_prices(tickers: list[str], start: str, end: str, cache_dir: Path, fetch_fn: Callable[[list[str], str, str], pd.DataFrame] | None = None) -> pd.DataFrame` — returns a date-indexed DataFrame of adjusted close, one column per ticker, cached as parquet under `cache_dir`; `fetch_fn` defaults to a yfinance-backed function and is injectable for tests.
- Produces: `fetch_riskfree(start: str, end: str, cache_dir: Path, fetch_fn: Callable[[str, str], pd.Series] | None = None) -> pd.Series` — monthly risk-free rate (decimal, not percent) derived from `^IRX` percent yield divided by 100 and by 12.

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_data.py -v`
Expected: FAIL with "fetch_prices not defined" / "fetch_riskfree not defined"

- [ ] **Step 3: Implement `fetch_prices` and `fetch_riskfree` in `src/mavt/data.py`**

Default `fetch_fn` wraps `yfinance.download(tickers, start=start, end=end)["Adj Close"]`; default risk-free fetch wraps `yfinance.download("^IRX", start=start, end=end)["Adj Close"]`. Cache as `cache_dir/prices.parquet` / `cache_dir/riskfree.parquet`, keyed by a hash of (tickers, start, end) in the filename so different requests don't collide.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_data.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/mavt/data.py tests/test_data.py
git commit -m "feat: add data layer with caching for prices and risk-free rate"
```

---

### Task 2: Returns and realized variance

**Files:**
- Create: `src/mavt/returns.py`
- Test: `tests/test_returns.py`

**Interfaces:**
- Consumes: a price DataFrame shaped like `fetch_prices`'s output (Task 1).
- Produces: `daily_log_returns(prices: pd.DataFrame) -> pd.DataFrame`; `monthly_returns(daily_rets: pd.DataFrame) -> pd.DataFrame` (compounded simple return per calendar month, indexed by month-end); `monthly_realized_variance(daily_rets: pd.DataFrame) -> pd.DataFrame` (sum of squared daily log returns within each calendar month, annualized by `* 12`).

- [ ] **Step 1: Write the failing tests**

```python
def test_monthly_returns_compounds_daily_log_returns():
    idx = pd.date_range("2020-01-01", "2020-01-03", freq="D")
    prices = pd.DataFrame({"A": [100.0, 110.0, 99.0]}, index=idx)
    daily = daily_log_returns(prices)
    monthly = monthly_returns(daily)
    assert monthly.loc["2020-01-31", "A"] == pytest.approx(99.0 / 100.0 - 1.0, rel=1e-6)

def test_monthly_realized_variance_is_sum_of_squared_daily_returns_annualized():
    idx = pd.date_range("2020-01-01", "2020-01-03", freq="D")
    prices = pd.DataFrame({"A": [100.0, 101.0, 99.99]}, index=idx)
    daily = daily_log_returns(prices)
    var = monthly_realized_variance(daily)
    expected = (daily["A"] ** 2).sum() * 12
    assert var.loc["2020-01-31", "A"] == pytest.approx(expected, rel=1e-6)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_returns.py -v`
Expected: FAIL with "daily_log_returns not defined"

- [ ] **Step 3: Implement the three functions in `src/mavt/returns.py`**

`daily_log_returns` = `np.log(prices).diff()`. `monthly_returns` resamples daily log returns with `resample("M").sum()` then `np.exp(x) - 1`. `monthly_realized_variance` resamples with `resample("M").apply(lambda s: (s**2).sum() * 12)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_returns.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/mavt/returns.py tests/test_returns.py
git commit -m "feat: add return and realized-variance utilities"
```

---

### Task 3: Vol-timed sleeve weights (Approach A)

**Files:**
- Create: `src/mavt/vol_timing.py`
- Test: `tests/test_vol_timing.py`

**Interfaces:**
- Consumes: `monthly_realized_variance` output (Task 2); a `target_var: pd.Series` indexed by ticker.
- Produces: `vol_timed_weights(realized_var: pd.DataFrame, target_var: pd.Series, base_weight: float = 1/3, sleeve_cap_mult: float = 2.0) -> pd.DataFrame` — for each month `t > first`, uses `realized_var.shift(1)` (prior month, no look-ahead), returns a DataFrame of weights per ticker plus an implicit cash residual (`1 - weights.sum(axis=1)`, never negative by construction).

- [ ] **Step 1: Write the failing tests**

```python
def test_sleeve_weight_scales_inversely_with_prior_month_variance():
    idx = pd.date_range("2020-01-31", periods=3, freq="M")
    realized_var = pd.DataFrame({"A": [0.04, 0.01, 0.04]}, index=idx)
    target_var = pd.Series({"A": 0.04})
    w = vol_timed_weights(realized_var, target_var, base_weight=1.0, sleeve_cap_mult=10.0)
    # month 3 uses month 2's realized var (0.01): weight = 1.0 * 0.04/0.01 = 4.0, capped at 10 -> 4.0
    assert w["A"].iloc[2] == pytest.approx(4.0)

def test_sleeve_weight_is_capped_and_never_negative():
    idx = pd.date_range("2020-01-31", periods=2, freq="M")
    realized_var = pd.DataFrame({"A": [1e-6, 1e-6]}, index=idx)
    target_var = pd.Series({"A": 0.04})
    w = vol_timed_weights(realized_var, target_var, base_weight=1/3, sleeve_cap_mult=2.0)
    assert w["A"].iloc[1] == pytest.approx((1/3) * 2.0)
    assert (w >= 0).all().all()

def test_total_exposure_never_exceeds_one_and_residual_is_cash():
    idx = pd.date_range("2020-01-31", periods=2, freq="M")
    realized_var = pd.DataFrame({"A": [1e-6, 1e-6], "B": [1e-6, 1e-6], "C": [1e-6, 1e-6]}, index=idx)
    target_var = pd.Series({"A": 0.04, "B": 0.04, "C": 0.04})
    w = vol_timed_weights(realized_var, target_var, base_weight=1/3, sleeve_cap_mult=2.0)
    total = w.sum(axis=1)
    assert (total <= 1.0 + 1e-9).all()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_vol_timing.py -v`
Expected: FAIL with "vol_timed_weights not defined"

- [ ] **Step 3: Implement `vol_timed_weights` in `src/mavt/vol_timing.py`**

For each ticker: `raw = base_weight * target_var[ticker] / realized_var[ticker].shift(1)`, then `capped = raw.clip(upper=base_weight * sleeve_cap_mult)`. Row-wise, if `capped.sum(axis=1) > 1`, scale that row by `1 / row_sum`. Drop the first row (no prior-month variance yet).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_vol_timing.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/mavt/vol_timing.py tests/test_vol_timing.py
git commit -m "feat: add per-asset vol-timed sleeve weights (Approach A)"
```

---

### Task 4: Baseline strategies (1/N, 60/40, risk parity, shrinkage-GMV)

**Files:**
- Create: `src/mavt/strategies.py`
- Test: `tests/test_strategies.py`

**Interfaces:**
- Consumes: `monthly_returns` output (Task 2), a trailing window length in months.
- Produces:
  - `equal_weight(tickers: list[str]) -> pd.Series` — static 1/N weights.
  - `sixty_forty() -> pd.Series` — static `{"SPY": 0.6, "AGG": 0.4}` (no `GLD` key).
  - `risk_parity_weights(monthly_rets: pd.DataFrame, window: int = 36) -> pd.DataFrame` — for each month `t >= window`, equal-risk-contribution weights (long-only, sum to 1) from the trailing `window`-month sample covariance ending at `t-1`.
  - `shrinkage_gmv_weights(monthly_rets: pd.DataFrame, window: int = 36) -> pd.DataFrame` — for each month `t >= window`, long-only global-minimum-variance weights from the Ledoit-Wolf-shrunk trailing covariance ending at `t-1`.

- [ ] **Step 1: Write the failing tests**

```python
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
    idx = pd.date_range("2000-01-31", periods=40, freq="M")
    rets = pd.DataFrame({
        "A": rng.normal(0, 0.10 / np.sqrt(12), 40),
        "B": rng.normal(0, 0.20 / np.sqrt(12), 40),
        "C": rng.normal(0, 0.40 / np.sqrt(12), 40),
    }, index=idx)
    w = risk_parity_weights(rets, window=36)
    last = w.iloc[-1]
    ratio_ab = last["A"] / last["B"]
    assert ratio_ab == pytest.approx(2.0, rel=0.35)  # 1/0.1 vs 1/0.2, loose tolerance (estimated cov)
    assert last.sum() == pytest.approx(1.0, rel=1e-6)
    assert (last >= -1e-9).all()

def test_shrinkage_gmv_weights_are_long_only_and_sum_to_one():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2000-01-31", periods=40, freq="M")
    rets = pd.DataFrame(rng.normal(0, 0.03, (40, 3)), columns=["A", "B", "C"], index=idx)
    w = shrinkage_gmv_weights(rets, window=36)
    assert w.iloc[-1].sum() == pytest.approx(1.0, rel=1e-6)
    assert (w.iloc[-1] >= -1e-9).all()

def test_rolling_strategies_exclude_the_warmup_period_instead_of_emitting_nan():
    rng = np.random.default_rng(4)
    idx = pd.date_range("2000-01-31", periods=40, freq="M")
    rets = pd.DataFrame(rng.normal(0, 0.03, (40, 3)), columns=["A", "B", "C"], index=idx)
    rp = risk_parity_weights(rets, window=36)
    gmv = shrinkage_gmv_weights(rets, window=36)
    # only 40 - 36 = 4 months have a full trailing window
    assert len(rp) == 4 and len(gmv) == 4
    assert not rp.isna().any().any() and not gmv.isna().any().any()
    assert rp.index[0] == idx[36]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_strategies.py -v`
Expected: FAIL with "equal_weight not defined"

- [ ] **Step 3: Implement the four functions in `src/mavt/strategies.py`**

`risk_parity_weights`: per month, minimize `sum((w_i * (Σw)_i / w'Σw - 1/n)^2)` over long-only `w` summing to 1, via `scipy.optimize.minimize` with `SLSQP`, starting from equal weight. `shrinkage_gmv_weights`: per month, compute Ledoit-Wolf shrunk covariance via `sklearn.covariance.LedoitWolf` (add to dependencies) on the trailing window of returns, then minimize `w'Σw` subject to long-only/sum-to-1 via `scipy.optimize.minimize`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_strategies.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/mavt/strategies.py tests/test_strategies.py
git commit -m "feat: add 1/N, 60/40, risk-parity and shrinkage-GMV baselines"
```

---

### Task 5: Backtest engine

**Files:**
- Create: `src/mavt/backtest.py`
- Test: `tests/test_backtest.py`

**Interfaces:**
- Consumes: `monthly_returns` (Task 2), a weights DataFrame (static or time-varying, from Task 3/4), `cash_rate: pd.Series` (from `fetch_riskfree`, Task 1).
- Produces: `run_backtest(monthly_rets: pd.DataFrame, weights: pd.DataFrame | pd.Series, cash_rate: pd.Series, cost_bps: float = 5.0) -> pd.DataFrame` — a DataFrame indexed by month with columns `gross_return`, `cost`, `net_return`, `turnover`, aligned to the intersection of all inputs' dates; a static `weights: pd.Series` is broadcast to every month with turnover computed against the prior month's realized drift-adjusted weights (buy-and-hold drift between rebalances is out of scope for the MVP — weights are reset to target every month).

- [ ] **Step 1: Write the failing tests**

```python
def test_static_weights_give_weighted_average_return_before_costs():
    idx = pd.date_range("2020-01-31", periods=2, freq="M")
    rets = pd.DataFrame({"A": [0.10, 0.05], "B": [0.0, 0.0]}, index=idx)
    w = pd.Series({"A": 0.5, "B": 0.5})
    cash = pd.Series(0.0, index=idx)
    out = run_backtest(rets, w, cash, cost_bps=0.0)
    assert out["gross_return"].iloc[0] == pytest.approx(0.05)

def test_cash_residual_earns_the_risk_free_rate():
    idx = pd.date_range("2020-01-31", periods=1, freq="M")
    rets = pd.DataFrame({"A": [0.10]}, index=idx)
    w = pd.Series({"A": 0.5})  # 50% cash residual
    cash = pd.Series({idx[0]: 0.01})
    out = run_backtest(rets, w, cash, cost_bps=0.0)
    assert out["gross_return"].iloc[0] == pytest.approx(0.5 * 0.10 + 0.5 * 0.01)

def test_first_month_turnover_is_the_full_move_from_all_cash():
    idx = pd.date_range("2020-01-31", periods=1, freq="M")
    rets = pd.DataFrame({"A": [0.0]}, index=idx)
    w = pd.Series({"A": 1.0})
    cash = pd.Series({idx[0]: 0.0})
    out = run_backtest(rets, w, cash, cost_bps=100.0)  # 100 bps = 1%
    assert out["turnover"].iloc[0] == pytest.approx(1.0)
    assert out["cost"].iloc[0] == pytest.approx(0.01)

def test_net_return_is_gross_minus_cost():
    idx = pd.date_range("2020-01-31", periods=1, freq="M")
    rets = pd.DataFrame({"A": [0.10]}, index=idx)
    w = pd.Series({"A": 1.0})
    cash = pd.Series({idx[0]: 0.0})
    out = run_backtest(rets, w, cash, cost_bps=50.0)
    assert out["net_return"].iloc[0] == pytest.approx(out["gross_return"].iloc[0] - out["cost"].iloc[0])

def test_backtest_aligns_on_the_intersection_when_inputs_cover_different_dates():
    rets_idx = pd.date_range("2020-01-31", periods=3, freq="M")
    rets = pd.DataFrame({"A": [0.01, 0.02, 0.03]}, index=rets_idx)
    # weights DataFrame is missing the last month, cash_rate is missing the first
    w = pd.DataFrame({"A": [1.0, 1.0]}, index=rets_idx[:2])
    cash = pd.Series({rets_idx[1]: 0.001, rets_idx[2]: 0.001})
    out = run_backtest(rets, w, cash, cost_bps=0.0)
    assert list(out.index) == [rets_idx[1]]  # only the month present in all three inputs
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_backtest.py -v`
Expected: FAIL with "run_backtest not defined"

- [ ] **Step 3: Implement `run_backtest` in `src/mavt/backtest.py`**

Align `monthly_rets`, `weights` (reindex-forward if static), and `cash_rate` to a common monthly index (inner join). Per month: `cash_weight = 1 - weights.sum()`, `gross_return = (weights * rets).sum() + cash_weight * cash_rate`. Turnover: `prior = zeros` for the first row, else the previous row's target weights (MVP ignores intra-month drift); `turnover = (weights - prior).abs().sum()`; `cost = turnover * cost_bps / 10000`; `net_return = gross_return - cost`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_backtest.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/mavt/backtest.py tests/test_backtest.py
git commit -m "feat: add backtest engine with cash residual and turnover costs"
```

---

### Task 6: Performance statistics and significance tests

**Files:**
- Create: `src/mavt/stats.py`
- Test: `tests/test_stats.py`

**Interfaces:**
- Consumes: `net_return` columns from `run_backtest` outputs (Task 5), one per strategy, plus the SPX benchmark's net returns.
- Produces:
  - `annualized_sharpe(net_returns: pd.Series, rf: pd.Series) -> float`.
  - `max_drawdown(net_returns: pd.Series) -> float`.
  - `historical_cvar(net_returns: pd.Series, level: float = 0.95) -> float`.
  - `jkm_sharpe_diff_test(returns_a: pd.Series, returns_b: pd.Series) -> tuple[float, float]` — `(z_stat, p_value)` for the Memmel (2003)-corrected Jobson-Korkie test of equal Sharpe ratios between two paired return series.
  - `deflated_sharpe_ratio(sharpe: float, n_obs: int, n_trials: int, sharpe_variance_across_trials: float, skew: float, kurtosis: float) -> float` — probability the observed Sharpe is genuinely positive after correcting for `n_trials` comparisons (Bailey & López de Prado 2014).

- [ ] **Step 1: Write the failing tests**

```python
def test_annualized_sharpe_matches_hand_calculation():
    idx = pd.date_range("2020-01-31", periods=4, freq="M")
    rets = pd.Series([0.01, 0.02, -0.01, 0.015], index=idx)
    rf = pd.Series(0.0, index=idx)
    expected = (rets.mean() * 12) / (rets.std(ddof=1) * np.sqrt(12))
    assert annualized_sharpe(rets, rf) == pytest.approx(expected)

def test_max_drawdown_on_a_known_path():
    idx = pd.date_range("2020-01-31", periods=3, freq="M")
    rets = pd.Series([0.10, -0.20, 0.05], index=idx)  # 1.10 -> 0.88 -> 0.924
    dd = max_drawdown(rets)
    assert dd == pytest.approx(0.88 / 1.10 - 1.0, rel=1e-6)

def test_jkm_test_gives_zero_z_stat_for_identical_series():
    idx = pd.date_range("2020-01-31", periods=30, freq="M")
    rng = np.random.default_rng(2)
    rets = pd.Series(rng.normal(0.01, 0.03, 30), index=idx)
    z, p = jkm_sharpe_diff_test(rets, rets.copy())
    assert z == pytest.approx(0.0, abs=1e-9)
    assert p == pytest.approx(1.0, abs=1e-6)

def test_deflated_sharpe_ratio_is_between_zero_and_one():
    dsr = deflated_sharpe_ratio(sharpe=0.5, n_obs=226, n_trials=6,
                                 sharpe_variance_across_trials=0.05, skew=0.0, kurtosis=3.0)
    assert 0.0 <= dsr <= 1.0

def test_jkm_and_dsr_degrade_gracefully_on_small_noisy_samples_instead_of_raising():
    idx = pd.date_range("2020-01-31", periods=8, freq="M")  # a short, noisy sample
    rng = np.random.default_rng(5)
    a = pd.Series(rng.normal(0.01, 0.05, 8), index=idx)
    b = pd.Series(rng.normal(0.01, 0.05, 8), index=idx)
    z, p = jkm_sharpe_diff_test(a, b)  # must not raise even with n=8
    assert np.isfinite(z) and 0.0 <= p <= 1.0
    dsr = deflated_sharpe_ratio(sharpe=0.3, n_obs=8, n_trials=6,
                                 sharpe_variance_across_trials=0.05, skew=0.0, kurtosis=3.0)
    assert np.isfinite(dsr) and 0.0 <= dsr <= 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_stats.py -v`
Expected: FAIL with "annualized_sharpe not defined"

- [ ] **Step 3: Implement the five functions in `src/mavt/stats.py`**

`annualized_sharpe`: `(excess.mean() * 12) / (excess.std(ddof=1) * sqrt(12))` where `excess = net_returns - rf`. `max_drawdown`: from the cumulative product of `(1 + net_returns)`, `(cum / cum.cummax() - 1).min()`. `historical_cvar`: mean of returns at or below the `(1-level)` empirical quantile. `jkm_sharpe_diff_test`: implement the Memmel (2003) variance formula for the difference of two Sharpe ratios estimated on paired (same-dates) series, return `(z, 2*(1-Φ(|z|)))`. `deflated_sharpe_ratio`: implement Bailey & López de Prado's formula — expected maximum Sharpe ratio under `n_trials` independent trials with variance `sharpe_variance_across_trials`, then `Φ((sharpe - expected_max) / se)` adjusted for `skew`/`kurtosis` per their published formula.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_stats.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/mavt/stats.py tests/test_stats.py
git commit -m "feat: add Sharpe, drawdown, CVaR, JKM test and deflated Sharpe ratio"
```

---

### Task 7: Report generation

**Files:**
- Create: `src/mavt/report.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: a `dict[str, pd.DataFrame]` of per-strategy `run_backtest` outputs (Task 5), keyed by strategy name including `"SPX"`; the stats functions (Task 6); the sub-period boundaries from Global Constraints.
- Produces: `build_report(backtests: dict[str, pd.DataFrame], rf: pd.Series) -> str` — a markdown string with (a) a full-period table (Sharpe, max drawdown, CVaR, turnover) per strategy, (b) for every non-SPX strategy, its JKM z-stat/p-value vs. `"SPX"` with the fixed three-way label (never a bare yes/no), (c) the Deflated Sharpe Ratio for the best-Sharpe strategy given `n_trials = len(backtests)`, (d) the same full-period table repeated for each of the three fixed sub-periods.

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_report.py -v`
Expected: FAIL with "build_report not defined"

- [ ] **Step 3: Implement `build_report` in `src/mavt/report.py`**

Compose markdown using f-strings/tables from the Task 6 functions; slice each backtest DataFrame by the three fixed sub-period date ranges for section (d); use the labelling rule from Global Constraints verbatim (`"statistically distinguishable better than SPX"` / `"...worse than SPX"` / `"not statistically distinguishable from SPX"` based on the JKM p-value at the 5% threshold).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_report.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/mavt/report.py tests/test_report.py
git commit -m "feat: add markdown report builder with honest-labelling policy"
```

---

### Task 8: End-to-end CLI script

**Files:**
- Create: `scripts/run_backtest.py`
- Test: `tests/test_run_backtest_integration.py`

**Interfaces:**
- Consumes: every module above.
- Produces: a `main(data_start="2004-11-18", eval_start="2008-01-01", cache_dir=Path("data/cache"), out_path=Path("results/report.md")) -> Path` function, called by `if __name__ == "__main__"` with no arguments, that runs all six strategies end-to-end and writes the report.

- [ ] **Step 1: Write the failing integration test**

```python
def test_main_produces_a_report_file_end_to_end(tmp_path, monkeypatch):
    # monkeypatch data.fetch_prices / fetch_riskfree to return a small synthetic
    # multi-year monthly-equivalent daily series for SPY/AGG/GLD and ^IRX,
    # long enough to clear the 36-month warm-up, then run main() and assert
    # the output file exists and contains all six strategy names.
    ...
    out = main(data_start="2000-01-01", eval_start="2003-06-01",
               cache_dir=tmp_path / "cache", out_path=tmp_path / "report.md")
    text = out.read_text()
    for name in ("SPX", "1/N", "60/40", "RiskParity", "ShrinkageGMV", "VolTimed"):
        assert name in text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_run_backtest_integration.py -v`
Expected: FAIL with "main not defined"

- [ ] **Step 3: Implement `main` in `scripts/run_backtest.py`**

Wire the modules in order: `data` → `returns`/`vol_timing` → `strategies` (static weights broadcast via `pd.DataFrame` of repeated rows, time-varying weights used as-is) → `backtest.run_backtest` once per strategy → `report.build_report`. The six strategy weight sources are: `"SPX"` = `equal_weight(["SPY"])` (i.e. 100% SPY, 0% AGG/GLD); `"1/N"` = `equal_weight(["SPY", "AGG", "GLD"])`; `"60/40"` = `sixty_forty()`; `"RiskParity"` = `risk_parity_weights(...)`; `"ShrinkageGMV"` = `shrinkage_gmv_weights(...)`; `"VolTimed"` = `vol_timed_weights(...)`. No new logic beyond composition.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_run_backtest_integration.py -v`
Expected: PASS

- [ ] **Step 5: Run the real thing against live data and commit**

```bash
python scripts/run_backtest.py
git add scripts/run_backtest.py tests/test_run_backtest_integration.py results/report.md
git commit -m "feat: add end-to-end CLI and first real report"
```
