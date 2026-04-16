"""
Data fetcher — wraps yfinance with local caching.
"""

import hashlib
import os
import warnings

import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")
CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def _cache_path(ticker, start, end):
    key = f"{ticker}_{start}_{end}"
    h = hashlib.md5(key.encode()).hexdigest()[:8]
    return os.path.join(CACHE_DIR, f"{ticker}_{h}.parquet")


def fetch_ohlcv(ticker, start, end, use_cache=True):
    path = _cache_path(ticker, start, end)
    if use_cache and os.path.exists(path):
        return pd.read_parquet(path)
    obj = yf.Ticker(ticker)
    df = obj.history(start=start, end=end, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data for {ticker} between {start} and {end}.")
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[cols].copy()
    df.dropna(subset=["Close"], inplace=True)
    df.sort_index(inplace=True)
    if use_cache:
        df.to_parquet(path)
    return df


def fetch_macro(start, end, use_cache=True):
    frames = {}
    for sym, col in [("^VIX", "vix"), ("SPY", "spy_close")]:
        path = _cache_path(sym, start, end)
        if use_cache and os.path.exists(path):
            frames[col] = pd.read_parquet(path)["Close"]
            continue
        obj = yf.Ticker(sym)
        df = obj.history(start=start, end=end, auto_adjust=True)
        if df.empty:
            continue
        df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df.sort_index(inplace=True)
        if use_cache:
            df[["Close"]].to_parquet(path)
        frames[col] = df["Close"]
    if not frames:
        return pd.DataFrame()
    macro = pd.DataFrame(frames)
    if "spy_close" in macro.columns:
        macro["spy_return"] = macro["spy_close"].pct_change()
        macro.drop(columns=["spy_close"], inplace=True)
    return macro
