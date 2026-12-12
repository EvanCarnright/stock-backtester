"""Load daily price data from Yahoo Finance or from a CSV file.

Downloads are cached in ./data_cache so repeat runs don't hit the network.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

CACHE_DIR = Path("data_cache")


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    # yfinance can return a column MultiIndex like ("Close", "SPY")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=lambda c: str(c).strip().lower().replace(" ", "_"))
    if "adj_close" in df.columns:
        # use adjusted prices so splits and dividends don't show up as fake crashes
        df["close"] = df["adj_close"]
    if "close" not in df.columns:
        raise ValueError(f"no close column found, got {list(df.columns)}")
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    df = df[~df.index.duplicated()].sort_index()
    return df.dropna(subset=["close"])


def load_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    date_col = next((c for c in df.columns if c.lower() in ("date", "datetime", "timestamp")), None)
    if date_col is None:
        raise ValueError("CSV needs a Date column")
    df = df.set_index(date_col)
    return _normalize(df)


def load_yahoo(
    ticker: str, start: str = "2014-01-01", end: str | None = None, use_cache: bool = True
) -> pd.DataFrame:
    ticker = ticker.upper().strip()
    cache_file = CACHE_DIR / f"{ticker}_{start}_{end or 'latest'}.csv"
    if use_cache and cache_file.exists():
        return load_csv(cache_file)

    import yfinance as yf  # imported here so tests don't need it

    raw = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
    if raw is None or raw.empty:
        raise ValueError(f"no data returned for {ticker}")
    df = _normalize(raw)
    if use_cache:
        CACHE_DIR.mkdir(exist_ok=True)
        df.to_csv(cache_file)
    return df
