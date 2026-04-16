"""
Market microstructure features: bid-ask spread proxies, Amihud illiquidity,
Roll spread, Kyle's lambda proxy.
"""

import numpy as np
import pandas as pd


def add_amihud_illiquidity(df, window=21):
    """
    Amihud (2002) illiquidity ratio: |return| / volume*price.
    Higher = more illiquid.
    """
    ret = df["Close"].pct_change().abs()
    dollar_vol = df["Volume"] * df["Close"]
    illiq = ret / dollar_vol.replace(0, np.nan)
    df[f"amihud_{window}"] = illiq.rolling(window).mean() * 1e6
    return df


def add_roll_spread(df, window=21):
    """
    Roll (1984) effective spread proxy: 2 * sqrt(-Cov(dP_t, dP_{t-1})).
    Uses Close prices as proxy.
    """
    dP = df["Close"].diff()
    cov = dP.rolling(window).cov(dP.shift(1))
    roll = 2 * np.sqrt((-cov).clip(lower=0))
    df[f"roll_spread_{window}"] = roll
    return df


def add_kyle_lambda(df, window=21):
    """
    Kyle's lambda proxy: regression of |return| on sqrt(volume).
    Higher = market more sensitive to order flow.
    """
    ret = df["Close"].pct_change().abs()
    sqrt_vol = np.sqrt(df["Volume"].astype(float))
    # Rolling correlation as proxy
    df[f"kyle_lambda_{window}"] = ret.rolling(window).corr(sqrt_vol)
    return df


def add_volume_clock(df, window=5):
    """
    Volume clock: ratio of today's volume to recent average.
    Captures unusual activity.
    """
    avg_vol = df["Volume"].astype(float).rolling(window).mean()
    df["volume_clock"] = df["Volume"].astype(float) / avg_vol.replace(0, np.nan)
    return df


def add_close_location_value(df):
    """
    CLV = (Close - Low - High + Close) / (High - Low).
    Range: [-1, 1]. +1 = close at high, -1 = close at low.
    """
    hl = (df["High"] - df["Low"]).replace(0, np.nan)
    df["clv"] = (2 * df["Close"] - df["Low"] - df["High"]) / hl
    return df
