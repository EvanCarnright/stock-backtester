"""Trading strategies.

Every strategy takes a price DataFrame (must have a "close" column) and returns a
Series of target positions for each day: 1 = long, 0 = flat, -1 = short.

The engine shifts these by one day before applying them, so a signal computed
from today's close is traded at the next bar. That keeps look-ahead bias out.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd


class Strategy(ABC):
    name: str = "strategy"

    @abstractmethod
    def generate_positions(self, prices: pd.DataFrame) -> pd.Series: ...

    def describe(self) -> str:
        params = ", ".join(f"{k}={v}" for k, v in vars(self).items())
        return f"{self.name}({params})"


@dataclass
class BuyAndHold(Strategy):
    name = "Buy & Hold"

    def generate_positions(self, prices: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0, index=prices.index)


@dataclass
class SMACrossover(Strategy):
    """Long when the fast moving average is above the slow one."""

    fast: int = 50
    slow: int = 200
    allow_short: bool = False
    name = "SMA Crossover"

    def __post_init__(self) -> None:
        if self.fast >= self.slow:
            raise ValueError("fast window must be shorter than slow window")

    def generate_positions(self, prices: pd.DataFrame) -> pd.Series:
        close = prices["close"]
        fast_ma = close.rolling(self.fast).mean()
        slow_ma = close.rolling(self.slow).mean()
        short_value = -1.0 if self.allow_short else 0.0
        pos = np.where(fast_ma > slow_ma, 1.0, short_value)
        pos = pd.Series(pos, index=prices.index)
        pos[slow_ma.isna()] = 0.0
        return pos


@dataclass
class Momentum(Strategy):
    """Time-series momentum: long if the trailing return over `lookback` days is positive."""

    lookback: int = 126
    name = "Momentum"

    def generate_positions(self, prices: pd.DataFrame) -> pd.Series:
        trailing = prices["close"].pct_change(self.lookback)
        pos = (trailing > 0).astype(float)
        pos[trailing.isna()] = 0.0
        return pos


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    # no losses in the window means RSI is 100
    out = out.where(avg_loss != 0, 100.0)
    return out.where(avg_gain.notna())


@dataclass
class RSIMeanReversion(Strategy):
    """Buy when RSI drops below `entry`, sell when it climbs back above `exit`."""

    window: int = 14
    entry: float = 30.0
    exit: float = 55.0
    name = "RSI Mean Reversion"

    def generate_positions(self, prices: pd.DataFrame) -> pd.Series:
        values = rsi(prices["close"], self.window).to_numpy()
        pos = np.zeros(len(values))
        holding = False
        for i, v in enumerate(values):
            if np.isnan(v):
                continue
            if not holding and v < self.entry:
                holding = True
            elif holding and v > self.exit:
                holding = False
            pos[i] = 1.0 if holding else 0.0
        return pd.Series(pos, index=prices.index)


@dataclass
class BollingerReversion(Strategy):
    """Buy when price closes below the lower band, exit when it gets back to the middle band."""

    window: int = 20
    num_std: float = 2.0
    name = "Bollinger Reversion"

    def generate_positions(self, prices: pd.DataFrame) -> pd.Series:
        close = prices["close"]
        mid = close.rolling(self.window).mean()
        std = close.rolling(self.window).std()
        lower = mid - self.num_std * std
        pos = np.zeros(len(close))
        holding = False
        for i in range(len(close)):
            if np.isnan(mid.iloc[i]):
                continue
            c = close.iloc[i]
            if not holding and c < lower.iloc[i]:
                holding = True
            elif holding and c >= mid.iloc[i]:
                holding = False
            pos[i] = 1.0 if holding else 0.0
        return pd.Series(pos, index=prices.index)


REGISTRY: dict[str, type[Strategy]] = {
    "buy_hold": BuyAndHold,
    "sma": SMACrossover,
    "momentum": Momentum,
    "rsi": RSIMeanReversion,
    "bollinger": BollingerReversion,
}
