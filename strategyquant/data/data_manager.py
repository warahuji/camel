"""Data Manager - Download, load, and manage historical OHLCV data."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

DATA_DIR = Path(__file__).parent / "cache"


def ensure_data_dir() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR


def load_csv(filepath: str | Path, date_column: str = "Date",
             has_header: bool = True) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Load OHLCV data from a CSV file.

    Expected columns: Date/Datetime, Open, High, Low, Close, Volume

    Returns:
        Tuple of (data_dict, timestamps)
    """
    import pandas as pd

    df = pd.read_csv(filepath)
    col_map = {}
    for col in df.columns:
        cl = col.lower().strip()
        if cl in ("open", "o"):
            col_map["open"] = col
        elif cl in ("high", "h"):
            col_map["high"] = col
        elif cl in ("low", "l"):
            col_map["low"] = col
        elif cl in ("close", "c", "adj close"):
            col_map["close"] = col
        elif cl in ("volume", "vol", "v"):
            col_map["volume"] = col
        elif cl in ("date", "datetime", "time", "timestamp"):
            col_map["date"] = col

    data = {
        "open": df[col_map["open"]].to_numpy(dtype=float),
        "high": df[col_map["high"]].to_numpy(dtype=float),
        "low": df[col_map["low"]].to_numpy(dtype=float),
        "close": df[col_map["close"]].to_numpy(dtype=float),
        "volume": df[col_map.get("volume", col_map.get("close"))].to_numpy(dtype=float)
        if "volume" in col_map else np.zeros(len(df), dtype=float),
    }

    timestamps = np.array([])
    if "date" in col_map:
        timestamps = pd.to_datetime(df[col_map["date"]]).to_numpy()

    return data, timestamps


def download_yahoo(symbol: str, start: str = "2020-01-01",
                   end: str = "2025-01-01", interval: str = "1d") -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Download data from Yahoo Finance using yfinance.

    Args:
        symbol: Ticker symbol (e.g., 'EURUSD=X', 'AAPL', 'BTC-USD')
        start: Start date
        end: End date
        interval: Data interval ('1d', '1h', '5m', etc.)

    Returns:
        Tuple of (data_dict, timestamps)
    """
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("yfinance is required: pip install yfinance")

    cache_path = ensure_data_dir() / f"{symbol}_{start}_{end}_{interval}.csv"
    if cache_path.exists():
        return load_csv(cache_path)

    ticker = yf.Ticker(symbol)
    df = ticker.history(start=start, end=end, interval=interval)

    if df.empty:
        raise ValueError(f"No data returned for {symbol}")

    df.to_csv(cache_path)

    data = {
        "open": df["Open"].to_numpy(dtype=float),
        "high": df["High"].to_numpy(dtype=float),
        "low": df["Low"].to_numpy(dtype=float),
        "close": df["Close"].to_numpy(dtype=float),
        "volume": df["Volume"].to_numpy(dtype=float),
    }
    timestamps = df.index.to_numpy()

    return data, timestamps


def generate_synthetic_data(n_bars: int = 5000, volatility: float = 0.001,
                            start_price: float = 1.1000, seed: int | None = None) -> dict[str, np.ndarray]:
    """Generate synthetic OHLCV data for testing.

    Creates realistic-looking random walk price data.
    """
    if seed is not None:
        np.random.seed(seed)

    returns = np.random.normal(0, volatility, n_bars)
    close = np.zeros(n_bars)
    close[0] = start_price

    for i in range(1, n_bars):
        close[i] = close[i - 1] * (1 + returns[i])

    # Generate OHLC from close
    spread = volatility * start_price
    high = close + np.abs(np.random.normal(0, spread, n_bars))
    low = close - np.abs(np.random.normal(0, spread, n_bars))
    open_ = np.roll(close, 1)
    open_[0] = start_price
    volume = np.random.randint(1000, 100000, n_bars).astype(float)

    return {
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    }
