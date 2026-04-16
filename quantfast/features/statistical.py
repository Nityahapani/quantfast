"""
Statistical / time-series features: autocorrelation, Hurst exponent,
fractal dimension, entropy, cointegration residuals, half-life.
"""

import numpy as np
import pandas as pd


def add_autocorrelation(df, lags=(1, 5, 10)):
    """Rolling autocorrelation of returns at specified lags."""
    log_ret = np.log(df["Close"] / df["Close"].shift(1))
    for lag in lags:
        df[f"autocorr_{lag}"] = log_ret.rolling(30).apply(
            lambda x: x.autocorr(lag=lag) if len(x) > lag else np.nan, raw=False
        )
    return df


def add_hurst_exponent(df, window=100, lags=None):
    """
    Hurst exponent via R/S analysis on rolling window.
    H > 0.5 = trending, H < 0.5 = mean-reverting, H = 0.5 = random walk.
    """
    if lags is None:
        lags = [2, 4, 8, 16, 32]

    def hurst(ts):
        if len(ts) < max(lags) + 1:
            return np.nan
        log_ret = np.diff(np.log(ts))
        rs_list = []
        for lag in lags:
            chunks = [log_ret[i : i + lag] for i in range(0, len(log_ret) - lag, lag)]
            if not chunks:
                continue
            rs_vals = []
            for chunk in chunks:
                if len(chunk) < 2:
                    continue
                mean_adj = chunk - chunk.mean()
                cum = np.cumsum(mean_adj)
                R = cum.max() - cum.min()
                S = chunk.std(ddof=1)
                if S > 0:
                    rs_vals.append(R / S)
            if rs_vals:
                rs_list.append((lag, np.mean(rs_vals)))
        if len(rs_list) < 2:
            return np.nan
        x = np.log([r[0] for r in rs_list])
        y = np.log([r[1] for r in rs_list])
        return float(np.polyfit(x, y, 1)[0])

    df[f"hurst_{window}"] = df["Close"].rolling(window).apply(hurst, raw=True)
    return df


def add_sample_entropy(df, window=50, m=2, r_factor=0.2):
    """
    Sample entropy — measures signal complexity/unpredictability.
    Higher = more random, lower = more regular/predictable.
    """

    def sampen(ts):
        ts = np.array(ts)
        N = len(ts)
        r = r_factor * ts.std()
        if r == 0:
            return np.nan

        def count_matches(m_val):
            count = 0
            for i in range(N - m_val):
                template = ts[i : i + m_val]
                for j in range(i + 1, N - m_val):
                    if np.max(np.abs(ts[j : j + m_val] - template)) < r:
                        count += 1
            return count

        A = count_matches(m + 1)
        B = count_matches(m)
        if B == 0:
            return np.nan
        return -np.log(A / B) if A > 0 else np.nan

    df[f"sample_entropy_{window}"] = df["Close"].rolling(window).apply(sampen, raw=True)
    return df


def add_half_life_mean_reversion(df, window=60):
    """
    Half-life of mean reversion via OLS on lagged spread.
    half_life = -log(2) / lambda_coeff
    Short half-life = fast mean reversion.
    """

    def half_life(ts):
        ts = np.array(ts)
        lag = ts[:-1]
        delta = ts[1:] - lag
        X = np.column_stack([np.ones(len(lag)), lag])
        try:
            beta = np.linalg.lstsq(X, delta, rcond=None)[0]
            lam = beta[1]
            if lam >= 0:
                return np.nan
            return -np.log(2) / lam
        except Exception:
            return np.nan

    df[f"half_life_{window}"] = df["Close"].rolling(window).apply(half_life, raw=True)
    return df


def add_zscore_of_zscore(df, short=5, long=20):
    """Double z-score: z-score of the rolling z-score — captures regime-relative extremes."""
    close = df["Close"]
    z_short = (close - close.rolling(short).mean()) / close.rolling(short).std().replace(0, np.nan)
    df["zscore_of_zscore"] = (z_short - z_short.rolling(long).mean()) / z_short.rolling(
        long
    ).std().replace(0, np.nan)
    return df
