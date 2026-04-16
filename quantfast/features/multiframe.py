"""
Multi-timeframe features — weekly and monthly resampled indicators.

Gives the model both short-term noise context (daily) and medium-term
trend context (weekly/monthly), preventing it from fighting clear
weekly trends with daily counter-signals.
"""

import numpy as np
import pandas as pd


def _resample_ohlcv(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Resample OHLCV to a lower frequency, forward-fill to daily index."""
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    resampled = df.resample(freq).agg({k: v for k, v in agg.items() if k in df.columns})
    # Forward-fill back to original daily index
    return resampled.reindex(df.index, method="ffill")


def add_weekly_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Weekly RSI resampled back to daily index."""
    weekly = _resample_ohlcv(df, "W")
    close = weekly["Close"]
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi_weekly"] = (100 - (100 / (1 + rs))).reindex(df.index, method="ffill")
    return df


def add_weekly_macd(
    df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    """Weekly MACD histogram resampled back to daily index."""
    weekly = _resample_ohlcv(df, "W")
    close = weekly["Close"]
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    sig = macd.ewm(span=signal, adjust=False).mean()
    hist = macd - sig
    df["macd_weekly"] = macd.reindex(df.index, method="ffill")
    df["macd_hist_weekly"] = hist.reindex(df.index, method="ffill")
    return df


def add_weekly_momentum(df: pd.DataFrame, period: int = 4) -> pd.DataFrame:
    """Weekly 4-bar (1-month) momentum."""
    weekly = _resample_ohlcv(df, "W")
    mom = weekly["Close"].pct_change(period)
    df["momentum_weekly"] = mom.reindex(df.index, method="ffill")
    return df


def add_monthly_momentum(df: pd.DataFrame, period: int = 3) -> pd.DataFrame:
    """Monthly 3-bar (1-quarter) momentum."""
    monthly = _resample_ohlcv(df, "ME")
    mom = monthly["Close"].pct_change(period)
    df["momentum_monthly"] = mom.reindex(df.index, method="ffill")
    return df


def add_weekly_volatility(df: pd.DataFrame, period: int = 10) -> pd.DataFrame:
    """Weekly realised volatility (annualised)."""
    weekly = _resample_ohlcv(df, "W")
    log_ret = np.log(weekly["Close"] / weekly["Close"].shift(1))
    df["realized_vol_weekly"] = (log_ret.rolling(period).std() * np.sqrt(52)).reindex(
        df.index, method="ffill"
    )
    return df


def add_timeframe_divergence(df: pd.DataFrame) -> pd.DataFrame:
    """
    Divergence between daily and weekly RSI.
    Positive = daily stronger than weekly (short-term overbought vs trend).
    Negative = daily weaker than weekly (short-term oversold in uptrend).
    """
    if "rsi_14" not in df.columns:
        from .momentum import add_rsi

        df = add_rsi(df)
    if "rsi_weekly" not in df.columns:
        df = add_weekly_rsi(df)
    df["rsi_timeframe_divergence"] = df["rsi_14"] - df["rsi_weekly"]
    return df
