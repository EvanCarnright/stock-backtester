# Stock Strategy Backtester

![CI](https://github.com/EvanCarnright/stock-backtester/actions/workflows/ci.yml/badge.svg)

A backtesting engine for testing trading strategies on daily stock data, with a Streamlit dashboard to compare them side by side.

I built this because I wanted to know if the strategies people post online actually beat just holding the index once you count trading costs and drawdowns. Most of them don't.

## What it does

- Pulls 10+ years of daily prices from Yahoo Finance (split and dividend adjusted), or reads your own CSV
- Runs five strategies: Buy & Hold, SMA Crossover, Momentum, RSI Mean Reversion, Bollinger Band Reversion
- Charges a trading cost on every position change (default 5 bps)
- Reports total return, CAGR, volatility, Sharpe, Sortino, max drawdown, Calmar, number of trades and time in the market
- Keeps a trade log for each strategy (entry, exit, return per trade, win rate)
- Dashboard with Plotly equity curves and drawdown charts

## No look-ahead

Signals are computed on a day's close and only start earning on the next bar. There's a test for this (`test_no_lookahead`) that builds a zigzag price series where a same-day signal would look perfect. The engine has to make it lose money, and it does.

## Run it

```bash
pip install -r requirements.txt

# dashboard
streamlit run app.py

# command line
python -m backtester.cli SPY --start 2014-01-01
python -m backtester.cli --csv my_prices.csv --cost-bps 10 --rf 0.04
```

The command line prints one row per strategy, sorted by Sharpe ratio.

## Use it in code

```python
from backtester import SMACrossover, Momentum, BuyAndHold, compare
from backtester.data import load_yahoo

prices = load_yahoo("QQQ", start="2014-01-01")
table, results = compare(prices, [BuyAndHold(), SMACrossover(50, 200), Momentum(126)])
print(table[["cagr", "sharpe", "max_drawdown"]])
```

Adding a strategy means writing one class with a `generate_positions` method that returns 1 (long), 0 (flat) or -1 (short) for each day.

## Layout

```
backtester/
  data.py        price loading + caching
  strategies.py  strategy classes and RSI
  engine.py      backtest loop, costs, trade log
  metrics.py     Sharpe, Sortino, drawdown, CAGR...
  cli.py         command line
app.py           Streamlit dashboard
tests/           pytest suite
```

## Tests

```bash
pytest -q
ruff check .
```

CI runs both on Python 3.11 and 3.12 for every push.

## Notes

- Sharpe and Sortino assume 252 trading days a year.
- Past results on one ticker don't mean much. Try a strategy on a few different tickers and time periods before trusting it.
- This is a learning project, not investment advice.
