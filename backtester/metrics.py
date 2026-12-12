"""Performance metrics for an equity curve or a series of daily returns.

All functions assume daily data and 252 trading days per year.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def total_return(equity: pd.Series) -> float:
    if len(equity) < 2:
        return 0.0
    return float(equity.iloc[-1] / equity.iloc[0] - 1.0)


def cagr(equity: pd.Series) -> float:
    if len(equity) < 2:
        return 0.0
    years = (len(equity) - 1) / TRADING_DAYS
    if years <= 0:
        return 0.0
    growth = equity.iloc[-1] / equity.iloc[0]
    if growth <= 0:
        return -1.0
    return float(growth ** (1 / years) - 1.0)


def annual_volatility(returns: pd.Series) -> float:
    if len(returns) < 2:
        return 0.0
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    """Annualized Sharpe ratio. risk_free_rate is a yearly rate, e.g. 0.04 for 4%."""
    if len(returns) < 2:
        return 0.0
    excess = returns - risk_free_rate / TRADING_DAYS
    std = excess.std(ddof=1)
    if np.isnan(std) or std < 1e-12:
        return 0.0
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS))


def sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    if len(returns) < 2:
        return 0.0
    excess = returns - risk_free_rate / TRADING_DAYS
    downside = excess.clip(upper=0)
    downside_dev = np.sqrt((downside**2).mean())
    if downside_dev == 0:
        return 0.0
    return float(excess.mean() / downside_dev * np.sqrt(TRADING_DAYS))


def drawdown_series(equity: pd.Series) -> pd.Series:
    running_peak = equity.cummax()
    return equity / running_peak - 1.0


def max_drawdown(equity: pd.Series) -> float:
    """Most negative peak-to-trough drop, returned as a negative number (e.g. -0.34)."""
    if equity.empty:
        return 0.0
    return float(drawdown_series(equity).min())


def calmar_ratio(equity: pd.Series) -> float:
    mdd = max_drawdown(equity)
    if mdd == 0:
        return 0.0
    return cagr(equity) / abs(mdd)


@dataclass
class Report:
    total_return: float
    cagr: float
    annual_volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    trades: int
    exposure: float

    def to_dict(self) -> dict:
        return asdict(self)


def build_report(
    equity: pd.Series,
    returns: pd.Series,
    positions: pd.Series,
    risk_free_rate: float = 0.0,
) -> Report:
    trades = int((positions.diff().fillna(positions.iloc[0] if len(positions) else 0) != 0).sum())
    exposure = float((positions != 0).mean()) if len(positions) else 0.0
    return Report(
        total_return=total_return(equity),
        cagr=cagr(equity),
        annual_volatility=annual_volatility(returns),
        sharpe=sharpe_ratio(returns, risk_free_rate),
        sortino=sortino_ratio(returns, risk_free_rate),
        max_drawdown=max_drawdown(equity),
        calmar=calmar_ratio(equity),
        trades=trades,
        exposure=exposure,
    )
