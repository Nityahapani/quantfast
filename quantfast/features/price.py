import numpy as np
import pandas as pd


def add_log_returns(df):
    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
    return df


def add_mean_reversion_zscore(df, period=20):
    sma = df["Close"].rolling(period).mean()
    std = df["Close"].rolling(period).std()
    df[f"zscore_{period}"] = (df["Close"] - sma) / std.replace(0, np.nan)
    return df


def add_hl_spread(df):
    df["hl_spread"] = (df["High"] - df["Low"]) / df["Close"].replace(0, np.nan)
    return df


def add_gap(df):
    df["gap"] = (df["Open"] - df["Close"].shift(1)) / df["Close"].shift(1).replace(0, np.nan)
    return df
