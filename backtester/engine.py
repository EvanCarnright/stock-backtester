"""Vectorized backtest engine."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .metrics import Report, build_report
from .strategies import Strategy


@dataclass
class BacktestConfig:
    initial_capital: float = 10_000.0
    # cost per unit of turnover, in basis points (5 bps = 0.05%)
    cost_bps: float = 5.0
    risk_free_rate: float = 0.0


@dataclass
class BacktestResult:
    strategy: str
    equity: pd.Series
    returns: pd.Series
    positions: pd.Series
    report: Report
    trades: pd.DataFrame = field(default_factory=pd.DataFrame)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"equity": self.equity, "returns": self.returns, "position": self.positions}
        )


def _trade_log(prices: pd.Series, positions: pd.Series) -> pd.DataFrame:
    """One row per round trip (entry to exit) with the return on that trade."""
    rows = []
    entry_date = None
    entry_price = None
    side = 0.0
    for date, pos in positions.items():
        if pos != side:
            if side != 0 and entry_date is not None:
                exit_price = prices.loc[date]
                ret = (exit_price / entry_price - 1) * side
                rows.append(
                    {
                        "entry": entry_date,
                        "exit": date,
                        "side": "long" if side > 0 else "short",
                        "entry_price": entry_price,
                        "exit_price": exit_price,
                        "return": ret,
                    }
                )
            if pos != 0:
                entry_date, entry_price = date, prices.loc[date]
            else:
                entry_date = entry_price = None
            side = pos
    return pd.DataFrame(rows)


def run_backtest(
    prices: pd.DataFrame, strategy: Strategy, config: BacktestConfig | None = None
) -> BacktestResult:
    if "close" not in prices.columns:
        raise ValueError("prices must have a 'close' column")
    config = config or BacktestConfig()
    prices = prices.sort_index()

    target = strategy.generate_positions(prices).reindex(prices.index).fillna(0.0)
    # trade on the next bar: today's signal earns tomorrow's return
    positions = target.shift(1).fillna(0.0)

    asset_returns = prices["close"].pct_change().fillna(0.0)
    turnover = positions.diff().abs().fillna(positions.abs())
    costs = turnover * config.cost_bps / 10_000
    strat_returns = positions * asset_returns - costs

    equity = config.initial_capital * (1 + strat_returns).cumprod()
    report = build_report(equity, strat_returns, positions, config.risk_free_rate)

    return BacktestResult(
        strategy=strategy.describe(),
        equity=equity.rename("equity"),
        returns=strat_returns.rename("returns"),
        positions=positions.rename("position"),
        report=report,
        trades=_trade_log(prices["close"], positions),
    )


def compare(
    prices: pd.DataFrame, strategies: list[Strategy], config: BacktestConfig | None = None
) -> tuple[pd.DataFrame, dict[str, BacktestResult]]:
    """Run several strategies on the same data. Returns a metrics table and the raw results."""
    results = {s.describe(): run_backtest(prices, s, config) for s in strategies}
    table = pd.DataFrame({name: r.report.to_dict() for name, r in results.items()}).T
    return table.sort_values("sharpe", ascending=False), results
