"""Command line entry point.

    python -m backtester.cli SPY --start 2014-01-01
    python -m backtester.cli --csv my_prices.csv
"""

from __future__ import annotations

import argparse

import pandas as pd

from .data import load_csv, load_yahoo
from .engine import BacktestConfig, compare
from .strategies import BollingerReversion, BuyAndHold, Momentum, RSIMeanReversion, SMACrossover


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Backtest a few classic strategies on daily data")
    p.add_argument("ticker", nargs="?", default="SPY")
    p.add_argument("--start", default="2014-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--csv", help="use a local CSV instead of downloading")
    p.add_argument("--capital", type=float, default=10_000)
    p.add_argument("--cost-bps", type=float, default=5.0)
    p.add_argument("--rf", type=float, default=0.0, help="yearly risk free rate, e.g. 0.04")
    args = p.parse_args(argv)

    prices = load_csv(args.csv) if args.csv else load_yahoo(args.ticker, args.start, args.end)
    config = BacktestConfig(args.capital, args.cost_bps, args.rf)
    strategies = [
        BuyAndHold(),
        SMACrossover(50, 200),
        Momentum(126),
        RSIMeanReversion(),
        BollingerReversion(),
    ]
    table, _ = compare(prices, strategies, config)

    pct_cols = ["total_return", "cagr", "annual_volatility", "max_drawdown", "exposure"]
    out = table.copy()
    out.index = [i.split("(")[0] for i in out.index]
    for c in pct_cols:
        out[c] = (out[c] * 100).map("{:.1f}%".format)
    for c in ["sharpe", "sortino", "calmar"]:
        out[c] = out[c].map("{:.2f}".format)

    span = f"{prices.index[0].date()} to {prices.index[-1].date()}"
    print(f"\n{args.csv or args.ticker.upper()}  |  {span}  |  {len(prices)} trading days\n")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(out)


if __name__ == "__main__":
    main()
