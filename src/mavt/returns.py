"""Daily log returns and monthly aggregates (compounded returns, realized variance)."""

from __future__ import annotations

import numpy as np
import pandas as pd

MONTHS_PER_YEAR = 12


def daily_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Return daily log returns, forward-filling interior gaps so a move across a gap is kept.

    Trailing gaps (after a column's last real price) stay NaN rather than being filled.
    """
    filled = prices.ffill().where(prices.bfill().notna())
    return np.log(filled).diff()


def monthly_returns(daily_rets: pd.DataFrame) -> pd.DataFrame:
    """Compound daily log returns into simple returns per calendar month, indexed by month-end."""
    monthly_log = daily_rets.resample("ME").sum(min_count=1)
    return np.expm1(monthly_log)


def monthly_realized_variance(daily_rets: pd.DataFrame) -> pd.DataFrame:
    """Sum squared daily log returns within each calendar month, annualized by * 12."""
    return daily_rets.pow(2).resample("ME").sum(min_count=1) * MONTHS_PER_YEAR
