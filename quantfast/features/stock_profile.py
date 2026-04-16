"""
Stock profile classifier — detects stock tier and adjusts feature strategy.

Tiers:
  mega_cap_stable   : AAPL, MSFT, GOOGL — macro/fundamental driven
  high_beta_momentum: TSLA, NVDA, AMD   — momentum/volatility driven
  mixed             : everything else
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MEGA_CAP_STABLE = {
    "AAPL",
    "MSFT",
    "GOOGL",
    "GOOG",
    "AMZN",
    "META",
    "BRK-B",
    "JNJ",
    "JPM",
    "V",
    "MA",
    "PG",
    "UNH",
}
HIGH_BETA_MOMENTUM = {
    "TSLA",
    "NVDA",
    "AMD",
    "COIN",
    "MSTR",
    "PLTR",
    "ARKK",
    "SPCE",
    "RIVN",
    "LCID",
    "GME",
    "AMC",
}


def classify_stock(ticker: str, close: pd.Series, market_close=None) -> dict:
    """Classify a stock into a tier and return recommended settings."""
    ticker_upper = ticker.upper()
    log_ret = np.log(close / close.shift(1)).dropna()
    daily_vol = float(log_ret.std() * np.sqrt(252))

    beta = 1.0
    if market_close is not None and len(market_close) > 60:
        mkt_ret = np.log(market_close / market_close.shift(1)).dropna()
        r, m = log_ret.align(mkt_ret, join="inner")
        if len(r) > 60 and m.var() > 0:
            beta = float(np.cov(r.values, m.values)[0, 1] / m.var())

    if ticker_upper in MEGA_CAP_STABLE or (daily_vol < 0.25 and beta < 1.3):
        tier = "mega_cap_stable"
        recommended_ic = 0.03
    elif ticker_upper in HIGH_BETA_MOMENTUM or (daily_vol > 0.40 or beta > 1.8):
        tier = "high_beta_momentum"
        recommended_ic = 0.02
    else:
        tier = "mixed"
        recommended_ic = 0.02

    return {
        "ticker": ticker_upper,
        "tier": tier,
        "beta": round(beta, 3),
        "daily_vol": round(daily_vol, 4),
        "recommended_ic": recommended_ic,
    }


def get_tier_feature_list(tier: str) -> list:
    """Return an ordered feature list tuned for the given stock tier."""
    if tier == "mega_cap_stable":
        return [
            "weekly_rsi",
            "weekly_macd",
            "monthly_momentum",
            "vol_regime",
            "trend_strength",
            "drawdown_state",
            "rsi",
            "macd",
            "bollinger",
            "atr",
            "realized_vol",
            "volume_zscore",
            "lagged_returns",
            "zscore",
            "overnight_gap",
            "pv_divergence",
            "hurst",
            "support_resistance",
            "timeframe_divergence",
        ]
    elif tier == "high_beta_momentum":
        return [
            "rsi",
            "macd",
            "roc",
            "stochastic",
            "lagged_returns",
            "momentum_divergence",
            "adx",
            "atr",
            "realized_vol",
            "bollinger",
            "vol_regime",
            "volume_zscore",
            "obv",
            "volume_clock",
            "weekly_rsi",
            "weekly_momentum",
            "zscore",
            "hurst",
            "efficiency_ratio",
        ]
    else:
        return [
            "rsi",
            "macd",
            "atr",
            "bollinger",
            "realized_vol",
            "volume_zscore",
            "lagged_returns",
            "zscore",
            "trend_strength",
            "vol_regime",
            "overnight_gap",
            "weekly_rsi",
            "weekly_macd",
            "hurst",
            "pv_divergence",
            "support_resistance",
        ]
