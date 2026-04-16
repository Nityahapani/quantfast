import numpy as np
import pandas as pd


def add_volume_zscore(df, period=20):
    vol = df["Volume"].astype(float)
    df["volume_zscore"] = (vol - vol.rolling(period).mean()) / vol.rolling(period).std().replace(
        0, np.nan
    )
    return df


def add_obv(df):
    direction = np.sign(df["Close"].diff()).fillna(0)
    df["obv"] = (direction * df["Volume"]).cumsum()
    return df


def add_vwap_deviation(df, period=20):
    typical = (df["High"] + df["Low"] + df["Close"]) / 3
    vwap = (typical * df["Volume"]).rolling(period).sum() / df["Volume"].rolling(
        period
    ).sum().replace(0, np.nan)
    df["vwap_dev"] = (df["Close"] - vwap) / vwap.replace(0, np.nan)
    return df


def add_volume_price_trend(df):
    pct_change = df["Close"].pct_change()
    df["vpt"] = (pct_change * df["Volume"]).cumsum()
    return df
