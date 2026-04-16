"""
Meta-labeling framework (Lopez de Prado, 2018).

Instead of training the model to predict price direction directly,
meta-labeling works in two steps:

1. PRIMARY SIGNAL: A simple rule-based signal defines when to potentially trade
   (e.g. momentum breakout, trend crossover, mean-reversion trigger).

2. META-LABEL: The ML model is trained ONLY on primary-signal instances to
   predict whether that instance is likely to be profitable (1) or not (0).

This transforms the model from a noisy directional forecaster into a
precision filter — dramatically reducing false positives and aligning
the ML objective with realistic trade selection.

Key benefits:
- Fixes class imbalance: labels only exist when the primary signal fires
- Reduces noise: model focuses only on trade-worthy events
- Improves hit rate: model learns quality, not direction
- More robust across regime changes
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ── Primary signals ───────────────────────────────────────────────────────────


def momentum_breakout_signal(
    close: pd.Series,
    lookback: int = 20,
    threshold: float = 0.0,
) -> pd.Series:
    """
    Primary signal: 1 when 20-day momentum > threshold, -1 when < -threshold.
    Returns 0 when flat (no signal — no trade).
    """
    mom = close.pct_change(lookback)
    signal = pd.Series(0, index=close.index, dtype=float)
    signal[mom > threshold] = 1.0
    signal[mom < -threshold] = -1.0
    return signal.shift(1)  # avoid lookahead


def trend_filter_signal(
    close: pd.Series,
    fast: int = 50,
    slow: int = 200,
) -> pd.Series:
    """
    Primary signal: 1 when price > slow MA and fast MA > slow MA (uptrend).
    -1 when price < slow MA and fast MA < slow MA (downtrend).
    0 when choppy (no signal).
    """
    fast_ma = close.rolling(fast, min_periods=fast // 2).mean()
    slow_ma = close.rolling(slow, min_periods=slow // 2).mean()
    signal = pd.Series(0, index=close.index, dtype=float)
    bull = (close > slow_ma) & (fast_ma > slow_ma)
    bear = (close < slow_ma) & (fast_ma < slow_ma)
    signal[bull] = 1.0
    signal[bear] = -1.0
    return signal.shift(1)


def mean_reversion_signal(
    close: pd.Series,
    window: int = 20,
    z_threshold: float = 1.5,
) -> pd.Series:
    """
    Primary signal: -1 when price > z_threshold std above mean (fade the move),
    +1 when price < -z_threshold std below mean (buy the dip).
    0 when within normal range.
    """
    sma = close.rolling(window).mean()
    std = close.rolling(window).std()
    z = (close - sma) / std.replace(0, np.nan)
    signal = pd.Series(0, index=close.index, dtype=float)
    signal[z < -z_threshold] = 1.0  # oversold: buy signal
    signal[z > z_threshold] = -1.0  # overbought: sell signal
    return signal.shift(1)


def volatility_breakout_signal(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    atr_period: int = 14,
    multiplier: float = 1.5,
) -> pd.Series:
    """
    Primary signal: fires when price breaks out beyond ATR bands.
    +1 for upside breakout, -1 for downside breakout.
    """
    # ATR
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(span=atr_period, adjust=False).mean()

    prev_close = close.shift(1)
    upper = prev_close + multiplier * atr
    lower = prev_close - multiplier * atr

    signal = pd.Series(0, index=close.index, dtype=float)
    signal[close > upper] = 1.0
    signal[close < lower] = -1.0
    return signal.shift(1)


# ── Meta-label construction ───────────────────────────────────────────────────


def build_meta_labels(
    close: pd.Series,
    primary_signal: pd.Series,
    holding_period: int = 5,
    cost_pct: float = 0.001,
) -> pd.DataFrame:
    """
    Build meta-labels: given a primary signal, label each instance as
    profitable (1) or not (0) based on actual forward return.

    Only rows where primary_signal != 0 are labeled — the rest are NaN
    and excluded from training. This is the key property of meta-labeling.

    Parameters
    ----------
    close          : Close price series
    primary_signal : +1 (long), -1 (short), 0 (no trade)
    holding_period : Forward bars to hold position
    cost_pct       : Round-trip transaction cost fraction

    Returns
    -------
    pd.DataFrame with columns:
        primary_signal : original signal direction
        forward_return : actual return over holding_period
        meta_label     : 1 if trade was profitable net of costs, 0 if not
        trade_size     : abs(primary_signal) — position size hint
    """
    fwd_ret = close.shift(-holding_period) / close - 1
    # Net return = signal direction × price return − costs
    net_ret = primary_signal * fwd_ret - cost_pct

    df = pd.DataFrame(
        {
            "primary_signal": primary_signal,
            "forward_return": fwd_ret,
            "meta_label": (net_ret > 0).astype(float),
            "trade_size": primary_signal.abs(),
        }
    )

    # Only keep rows where primary signal fires
    df.loc[primary_signal == 0, "meta_label"] = np.nan
    df.loc[primary_signal == 0, "forward_return"] = np.nan

    return df


def get_primary_signal(
    df: pd.DataFrame,
    method: str = "trend",
    **kwargs,
) -> pd.Series:
    """
    Convenience wrapper — returns a primary signal series.

    Parameters
    ----------
    method : "trend" | "momentum" | "mean_reversion" | "volatility_breakout"
    """
    close = df["Close"]
    if method == "trend":
        return trend_filter_signal(close, **kwargs)
    elif method == "momentum":
        return momentum_breakout_signal(close, **kwargs)
    elif method == "mean_reversion":
        return mean_reversion_signal(close, **kwargs)
    elif method == "volatility_breakout":
        return volatility_breakout_signal(close, df["High"], df["Low"], **kwargs)
    else:
        raise ValueError(
            f"Unknown method: {method}. "
            "Choose: trend, momentum, mean_reversion, volatility_breakout"
        )
