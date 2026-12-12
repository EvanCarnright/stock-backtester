"""Streamlit dashboard. Run with:  streamlit run app.py"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from backtester import (
    BacktestConfig,
    BollingerReversion,
    BuyAndHold,
    Momentum,
    RSIMeanReversion,
    SMACrossover,
    compare,
)
from backtester.data import load_csv, load_yahoo
from backtester.metrics import drawdown_series

st.set_page_config(page_title="Strategy Backtester", layout="wide")
st.title("Stock Strategy Backtester")
st.caption("Signals trade on the next bar. Prices are split and dividend adjusted.")

with st.sidebar:
    st.header("Data")
    source = st.radio("Source", ["Yahoo Finance", "Upload CSV"], horizontal=True)
    if source == "Yahoo Finance":
        ticker = st.text_input("Ticker", "SPY")
        start = st.date_input("Start", dt.date(2014, 1, 1))
        end = st.date_input("End", dt.date.today())
        upload = None
    else:
        ticker = "CSV"
        upload = st.file_uploader("CSV with Date and Close columns", type="csv")

    st.header("Settings")
    capital = st.number_input("Starting capital ($)", 1_000, 10_000_000, 10_000, step=1_000)
    cost_bps = st.slider("Trading cost (bps per trade)", 0.0, 50.0, 5.0, 0.5)
    rf = st.slider("Risk free rate (%/yr)", 0.0, 8.0, 0.0, 0.25) / 100

    st.header("Strategies")
    picked = []
    if st.checkbox("Buy & Hold", True):
        picked.append(BuyAndHold())
    if st.checkbox("SMA Crossover", True):
        fast = st.number_input("Fast SMA", 5, 150, 50)
        slow = st.number_input("Slow SMA", 20, 400, 200)
        if fast < slow:
            picked.append(SMACrossover(int(fast), int(slow)))
        else:
            st.warning("Fast SMA has to be shorter than slow SMA")
    if st.checkbox("Momentum", True):
        picked.append(Momentum(st.slider("Lookback (days)", 20, 252, 126)))
    if st.checkbox("RSI Mean Reversion", True):
        picked.append(RSIMeanReversion(entry=st.slider("RSI buy below", 10, 45, 30)))
    if st.checkbox("Bollinger Reversion", False):
        picked.append(BollingerReversion())


@st.cache_data(show_spinner="Downloading prices...")
def get_prices(t: str, s: dt.date, e: dt.date) -> pd.DataFrame:
    return load_yahoo(t, str(s), str(e))


try:
    if source == "Yahoo Finance":
        prices = get_prices(ticker, start, end)
    elif upload is not None:
        prices = load_csv(upload)
    else:
        st.info("Upload a CSV to get started.")
        st.stop()
except Exception as exc:  # show the error in the page instead of a stack trace
    st.error(f"Could not load data: {exc}")
    st.stop()

if not picked:
    st.warning("Pick at least one strategy.")
    st.stop()

table, results = compare(prices, picked, BacktestConfig(capital, cost_bps, rf))

best = table.index[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Best Sharpe", f"{table.loc[best, 'sharpe']:.2f}", best.split("(")[0])
c2.metric("Its total return", f"{table.loc[best, 'total_return']:.1%}")
c3.metric("Its max drawdown", f"{table.loc[best, 'max_drawdown']:.1%}")
c4.metric("Trading days", f"{len(prices):,}")

fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.04,
    subplot_titles=("Equity curve", "Drawdown"),
)
for name, r in results.items():
    label = name.split("(")[0]
    fig.add_trace(go.Scatter(x=r.equity.index, y=r.equity, name=label, mode="lines"), 1, 1)
    dd = drawdown_series(r.equity)
    fig.add_trace(
        go.Scatter(x=dd.index, y=dd, name=label, mode="lines", showlegend=False, fill="tozeroy"),
        2, 1,
    )
fig.update_yaxes(title_text="Portfolio value ($)", row=1, col=1)
fig.update_yaxes(tickformat=".0%", row=2, col=1)
fig.update_layout(height=650, hovermode="x unified", margin=dict(t=40, b=20))
st.plotly_chart(fig, width="stretch")

st.subheader("Metrics")
fmt = {c: "{:.1%}" for c in ["total_return", "cagr", "annual_volatility", "max_drawdown", "exposure"]}
fmt.update({c: "{:.2f}" for c in ["sharpe", "sortino", "calmar"]})
st.dataframe(table.style.format(fmt), width="stretch")

st.subheader("Trade log")
choice = st.selectbox("Strategy", list(results))
trades = results[choice].trades
if trades.empty:
    st.write("No completed trades.")
else:
    st.write(
        f"{len(trades)} trades, win rate {(trades['return'] > 0).mean():.0%}, "
        f"average trade {trades['return'].mean():.2%}"
    )
    st.dataframe(trades.style.format({"return": "{:.2%}", "entry_price": "{:.2f}", "exit_price": "{:.2f}"}))
