"""Price and risk-free-rate fetching with parquet caching."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

import pandas as pd
import yfinance as yf


def _yf_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    raw = yf.download(tickers, start=start, end=end, auto_adjust=False, progress=False)
    return raw["Adj Close"]


def _yf_riskfree(start: str, end: str) -> pd.Series:
    raw = yf.download("^IRX", start=start, end=end, auto_adjust=False, progress=False)
    return raw["Adj Close"].squeeze("columns")


def _cache_path(cache_dir: Path, name: str, key: list) -> Path:
    digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
    return cache_dir / f"{name}_{digest}.parquet"


def fetch_prices(
    tickers: list[str],
    start: str,
    end: str,
    cache_dir: Path,
    fetch_fn: Callable[[list[str], str, str], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Return date-indexed adjusted closes, one column per ticker, cached as parquet."""
    cache_dir = Path(cache_dir)
    path = _cache_path(cache_dir, "prices", [list(tickers), start, end])
    if path.exists():
        return pd.read_parquet(path)
    df = (fetch_fn or _yf_prices)(list(tickers), start, end)[list(tickers)]
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def fetch_riskfree(
    start: str,
    end: str,
    cache_dir: Path,
    fetch_fn: Callable[[str, str], pd.Series] | None = None,
) -> pd.Series:
    """Return the monthly risk-free rate as a decimal, from the ^IRX annual percent yield."""
    cache_dir = Path(cache_dir)
    path = _cache_path(cache_dir, "riskfree", [start, end])
    if path.exists():
        return pd.read_parquet(path).iloc[:, 0]
    annual_pct = (fetch_fn or _yf_riskfree)(start, end)
    monthly = (annual_pct / 100.0 / 12.0).rename("rf")
    cache_dir.mkdir(parents=True, exist_ok=True)
    monthly.to_frame().to_parquet(path)
    return monthly
