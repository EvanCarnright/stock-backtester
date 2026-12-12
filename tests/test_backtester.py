import numpy as np
import pandas as pd
import pytest

from backtester import (
    BacktestConfig,
    BuyAndHold,
    Momentum,
    RSIMeanReversion,
    SMACrossover,
    compare,
    metrics,
    run_backtest,
)
from backtester.strategies import rsi


def make_prices(returns, start="2020-01-01"):
    idx = pd.bdate_range(start, periods=len(returns) + 1)
    close = 100 * np.cumprod(np.r_[1.0, 1 + np.asarray(returns)])
    return pd.DataFrame({"close": close}, index=idx)


@pytest.fixture
def random_walk():
    rng = np.random.default_rng(7)
    return make_prices(rng.normal(0.0004, 0.01, 2520))


# ---- metrics ----

def test_total_return_and_cagr():
    eq = pd.Series([100.0] + [None] * 251 + [121.0]).interpolate()
    assert metrics.total_return(eq) == pytest.approx(0.21)
    # 252 steps is exactly one year
    assert metrics.cagr(eq) == pytest.approx(0.21)


def test_max_drawdown_known_path():
    eq = pd.Series([100, 120, 90, 110, 60, 130])
    assert metrics.max_drawdown(eq) == pytest.approx(60 / 120 - 1)


def test_sharpe_zero_when_no_variance():
    assert metrics.sharpe_ratio(pd.Series([0.001] * 100)) == 0.0


def test_sharpe_sign_follows_mean():
    rng = np.random.default_rng(0)
    up = pd.Series(rng.normal(0.001, 0.01, 1000))
    assert metrics.sharpe_ratio(up) > 0
    assert metrics.sharpe_ratio(-up) < 0


# ---- engine ----

def test_buy_and_hold_matches_asset_without_costs(random_walk):
    res = run_backtest(random_walk, BuyAndHold(), BacktestConfig(10_000, cost_bps=0))
    # signal on day 0's close earns every return after it
    asset = random_walk["close"].iloc[-1] / random_walk["close"].iloc[0] - 1
    assert res.report.total_return == pytest.approx(asset, rel=1e-9)


def test_costs_reduce_return(random_walk):
    free = run_backtest(random_walk, SMACrossover(10, 50), BacktestConfig(cost_bps=0))
    paid = run_backtest(random_walk, SMACrossover(10, 50), BacktestConfig(cost_bps=20))
    assert paid.equity.iloc[-1] < free.equity.iloc[-1]


def test_no_lookahead():
    # prices zigzag up and down every day. a signal built from today's return
    # would look perfect if the engine let it trade today. it has to trade
    # tomorrow instead, so it should lose money.
    prices = make_prices([0.05, -0.05] * 50)

    class SameDay(BuyAndHold):
        name = "same day"

        def generate_positions(self, p):
            return (p["close"].pct_change() > 0).astype(float)

    res = run_backtest(prices, SameDay(), BacktestConfig(cost_bps=0))
    assert res.report.total_return < 0


def test_requires_close_column():
    with pytest.raises(ValueError):
        run_backtest(pd.DataFrame({"open": [1, 2]}), BuyAndHold())


def test_trade_log_round_trips():
    prices = make_prices([0.01] * 30 + [-0.01] * 30 + [0.01] * 30)
    res = run_backtest(prices, Momentum(lookback=5), BacktestConfig(cost_bps=0))
    assert not res.trades.empty
    assert set(res.trades.columns) >= {"entry", "exit", "return", "side"}


def test_compare_sorted_by_sharpe(random_walk):
    table, results = compare(random_walk, [BuyAndHold(), SMACrossover(20, 100), Momentum(60)])
    assert list(table["sharpe"]) == sorted(table["sharpe"], reverse=True)
    assert len(results) == 3


# ---- strategies ----

def test_sma_rejects_bad_windows():
    with pytest.raises(ValueError):
        SMACrossover(fast=100, slow=50)


def test_sma_flat_during_warmup(random_walk):
    pos = SMACrossover(10, 50).generate_positions(random_walk)
    assert (pos.iloc[:49] == 0).all()


def test_rsi_bounds(random_walk):
    values = rsi(random_walk["close"]).dropna()
    assert values.between(0, 100).all()


def test_rsi_all_gains_is_100():
    prices = make_prices([0.01] * 40)
    assert rsi(prices["close"]).iloc[-1] == pytest.approx(100.0)


def test_rsi_strategy_buys_after_selloff():
    prices = make_prices([0.002] * 30 + [-0.03] * 10 + [0.02] * 20)
    pos = RSIMeanReversion().generate_positions(prices)
    assert pos.iloc[35:45].max() == 1.0
