import numpy as np
import pandas as pd


def add_bollinger(df, period=20, std_dev=2):
    sma = df["Close"].rolling(period).mean()
    std = df["Close"].rolling(period).std()
    upper = sma + std_dev * std
    lower = sma - std_dev * std
    df["bb_upper"] = upper
    df["bb_lower"] = lower
    df["bb_width"] = (upper - lower) / sma.replace(0, np.nan)
    df["bb_pct"] = (df["Close"] - lower) / (upper - lower).replace(0, np.nan)
    return df


def add_atr(df, period=14):
    high, low, close = df["High"], df["Low"], df["Close"]
    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1
    ).max(axis=1)
    df[f"atr_{period}"] = tr.ewm(span=period, adjust=False).mean()
    return df


def add_realized_vol(df, windows=(5, 10, 21)):
    log_ret = np.log(df["Close"] / df["Close"].shift(1))
    for w in windows:
        df[f"realized_vol_{w}"] = log_ret.rolling(w).std() * np.sqrt(252)
    return df


def add_parkinson_vol(df, period=21):
    log_hl = np.log(df["High"] / df["Low"])
    df[f"parkinson_vol_{period}"] = np.sqrt(
        (1 / (4 * np.log(2))) * (log_hl**2).rolling(period).mean() * 252
    )
    return df
