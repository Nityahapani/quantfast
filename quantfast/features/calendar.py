import numpy as np
import pandas as pd


def add_calendar_features(df):
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month
    df["quarter"] = df.index.quarter
    # Sine/cosine encoding for cyclical features
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 5)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 5)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df


def add_market_regime(df, period=200):
    sma = df["Close"].rolling(period).mean()
    df["regime"] = (df["Close"] > sma).astype(int)
    return df
