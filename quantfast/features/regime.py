"""
Regime detection features: Hidden Markov Model proxy, volatility regimes,
trend strength, drawdown state, rolling beta to market.
"""

import numpy as np
import pandas as pd


def add_volatility_regime(df, short=10, long=60):
    """
    Volatility regime: short-term vol vs long-term vol ratio.
    > 1 = elevated vol regime, < 1 = calm regime.
    """
    log_ret = np.log(df["Close"] / df["Close"].shift(1))
    vol_short = log_ret.rolling(short).std() * np.sqrt(252)
    vol_long = log_ret.rolling(long).std() * np.sqrt(252)
    df["vol_regime"] = vol_short / vol_long.replace(0, np.nan)
    df["high_vol_regime"] = (df["vol_regime"] > 1.0).astype(int)
    return df


def add_trend_strength(df, period=20):
    """
    R² of a linear fit to close prices over rolling window.
    Near 1 = strong trend, near 0 = choppy.
    """

    def r_squared(ts):
        if len(ts) < 3:
            return np.nan
        x = np.arange(len(ts), dtype=float)
        x -= x.mean()
        y = np.array(ts, dtype=float)
        y -= y.mean()
        denom = np.dot(x, x)
        if denom == 0:
            return np.nan
        beta = np.dot(x, y) / denom
        y_hat = beta * x
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum(y**2)
        return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    df[f"trend_strength_{period}"] = df["Close"].rolling(period).apply(r_squared, raw=True)
    return df


def add_drawdown_state(df, window=252):
    """
    Current drawdown from rolling peak.
    Also flags if in significant drawdown (> 10%).
    """
    roll_max = df["Close"].rolling(window, min_periods=1).max()
    dd = (df["Close"] - roll_max) / roll_max.replace(0, np.nan)
    df["current_drawdown"] = dd
    df["in_drawdown"] = (dd < -0.10).astype(int)
    return df


def add_rolling_beta(df, market_returns, window=60):
    """
    Rolling beta of stock to market (SPY proxy).
    """
    log_ret = np.log(df["Close"] / df["Close"].shift(1))
    mkt = market_returns.reindex(df.index).fillna(0)

    def beta(idx):
        i = idx
        r = log_ret.iloc[max(0, i - window) : i]
        m = mkt.iloc[max(0, i - window) : i]
        if len(r) < 10:
            return np.nan
        cov = np.cov(r, m)
        if cov[1, 1] == 0:
            return np.nan
        return cov[0, 1] / cov[1, 1]

    # Vectorised rolling cov/var approach
    cov_rm = log_ret.rolling(window).cov(mkt)
    var_m = mkt.rolling(window).var()
    df["rolling_beta"] = cov_rm / var_m.replace(0, np.nan)
    return df


def add_support_resistance(df, window=20):
    """
    Distance from rolling support (low) and resistance (high).
    Useful for breakout detection.
    """
    roll_high = df["High"].rolling(window).max()
    roll_low = df["Low"].rolling(window).min()
    mid = (roll_high + roll_low) / 2
    df["dist_from_resistance"] = (df["Close"] - roll_high) / roll_high.replace(0, np.nan)
    df["dist_from_support"] = (df["Close"] - roll_low) / roll_low.replace(0, np.nan)
    df["dist_from_midpoint"] = (df["Close"] - mid) / mid.replace(0, np.nan)
    return df
