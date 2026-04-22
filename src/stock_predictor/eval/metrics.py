from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = (equity / peak) - 1.0
    return float(dd.min())


def sharpe_ratio(daily_returns: pd.Series, risk_free_rate_annual: float = 0.0) -> float:
    dr = daily_returns.dropna()
    if len(dr) < 2:
        return float("nan")
    rf_daily = risk_free_rate_annual / 252.0
    excess = dr - rf_daily
    if excess.std(ddof=1) == 0:
        return float("nan")
    return float(np.sqrt(252.0) * excess.mean() / excess.std(ddof=1))


def cagr(equity: pd.Series) -> float:
    eq = equity.dropna()
    if len(eq) < 2:
        return float("nan")
    start = eq.iloc[0]
    end = eq.iloc[-1]
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    if years <= 0 or start <= 0:
        return float("nan")
    return float((end / start) ** (1 / years) - 1)


@dataclass(frozen=True)
class BacktestSummary:
    total_return: float
    cagr: float
    sharpe: float
    max_drawdown: float

