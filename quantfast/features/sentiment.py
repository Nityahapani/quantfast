"""
Sentiment & derived features: price-volume divergence, put/call proxy,
overnight gap patterns, momentum divergence.
"""

import numpy as np
import pandas as pd


def add_price_volume_divergence(df, period=14):
    """Divergence between price trend and volume trend — bearish/bullish signal."""
    price_chg = df["Close"].pct_change(period)
    vol_chg = df["Volume"].astype(float).pct_change(period)
    df["pv_divergence"] = price_chg - vol_chg
    return df


def add_overnight_gap_features(df, window=10):
    """
    Overnight gap = (Open_t - Close_{t-1}) / Close_{t-1}.
    Rolling stats capture gap-fill tendencies.
    """
    gap = (df["Open"] - df["Close"].shift(1)) / df["Close"].shift(1).replace(0, np.nan)
    df["overnight_gap"] = gap
    df["gap_rolling_mean"] = gap.rolling(window).mean()
    df["gap_rolling_std"] = gap.rolling(window).std()
    return df


def add_momentum_divergence(df, fast=5, slow=20):
    """
    Difference between fast and slow momentum — captures acceleration/deceleration.
    """
    fast_mom = df["Close"].pct_change(fast)
    slow_mom = df["Close"].pct_change(slow)
    df["momentum_divergence"] = fast_mom - slow_mom
    return df


def add_candle_patterns(df):
    """
    Simple candlestick pattern features.
    body_size: |Close - Open| / Open
    upper_wick: High - max(Open, Close) / Open
    lower_wick: min(Open, Close) - Low / Open
    """
    op = df["Open"].replace(0, np.nan)
    df["body_size"] = (df["Close"] - df["Open"]).abs() / op
    df["upper_wick"] = (df["High"] - df[["Open", "Close"]].max(axis=1)) / op
    df["lower_wick"] = (df[["Open", "Close"]].min(axis=1) - df["Low"]) / op
    df["is_bullish_candle"] = (df["Close"] > df["Open"]).astype(int)
    return df


def add_efficiency_ratio(df, period=10):
    """
    Kaufman Efficiency Ratio: directional movement / total path.
    Near 1 = strong trend, near 0 = choppy.
    """
    direction = (df["Close"] - df["Close"].shift(period)).abs()
    volatility = df["Close"].diff().abs().rolling(period).sum()
    df[f"efficiency_ratio_{period}"] = direction / volatility.replace(0, np.nan)
    return df
