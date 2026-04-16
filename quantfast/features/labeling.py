"""
Advanced labeling methods for financial ML.

Triple-Barrier Method (Lopez de Prado, 2018):
  - Sets a profit-take barrier, stop-loss barrier, and maximum holding period
  - Only labels observations that definitively hit profit or stop (not sideways)
  - Removes label noise from weak/ambiguous price moves
"""

import numpy as np
import pandas as pd


def triple_barrier_labels(
    close: pd.Series,
    profit_target: float = 0.02,
    stop_target: float = 0.01,
    holding_period: int = 5,
) -> pd.Series:
    """
    Assign +1 (profit hit first), -1 (stop hit first), or 0 (holding expired)
    for each bar in the close price series.

    Parameters
    ----------
    close          : Close price series
    profit_target  : Fractional profit barrier (e.g. 0.02 = 2%)
    stop_target    : Fractional stop barrier   (e.g. 0.01 = 1%)
    holding_period : Max bars to hold position

    Returns
    -------
    pd.Series of {-1, 0, 1} labels, same index as close.
    NaN where look-ahead data is unavailable (last holding_period bars).
    """
    labels = pd.Series(np.nan, index=close.index)
    prices = close.values
    n = len(prices)

    for i in range(n - 1):
        entry = prices[i]
        if entry == 0:
            continue
        end = min(i + holding_period, n - 1)
        label = 0  # default: holding period expired without barrier hit

        for j in range(i + 1, end + 1):
            ret = (prices[j] - entry) / entry
            if ret >= profit_target:
                label = 1
                break
            elif ret <= -stop_target:
                label = -1
                break

        labels.iloc[i] = label

    # Convert -1/0/1 to binary for classification (1 = profit, 0 = stop/expire)
    # We map: 1 -> 1, 0 -> 0, -1 -> 0 (non-profitable outcomes)
    binary = labels.map({1: 1, 0: 0, -1: 0})
    return binary


def triple_barrier_labels_full(
    close: pd.Series,
    profit_target: float = 0.02,
    stop_target: float = 0.01,
    holding_period: int = 5,
) -> pd.Series:
    """
    Same as triple_barrier_labels but returns raw {-1, 0, 1} for
    strategies that want to short on -1 labels.
    """
    labels = pd.Series(np.nan, index=close.index)
    prices = close.values
    n = len(prices)

    for i in range(n - 1):
        entry = prices[i]
        if entry == 0:
            continue
        end = min(i + holding_period, n - 1)
        label = 0

        for j in range(i + 1, end + 1):
            ret = (prices[j] - entry) / entry
            if ret >= profit_target:
                label = 1
                break
            elif ret <= -stop_target:
                label = -1
                break

        labels.iloc[i] = label

    return labels


def fixed_horizon_labels(
    close: pd.Series,
    horizon: int = 5,
    threshold: float = 0.0,
) -> pd.Series:
    """
    Label = 1 if close[t+horizon] > close[t] * (1 + threshold), else 0.
    Cleaner than next-day labels because multi-day moves are less noisy.
    """
    future = close.shift(-horizon)
    ret = (future - close) / close.replace(0, np.nan)
    return (ret > threshold).astype(float)


def return_sign_labels(close: pd.Series, horizon: int = 1) -> pd.Series:
    """Simple sign of log return over horizon — baseline label."""
    log_ret = np.log(close.shift(-horizon) / close)
    return (log_ret > 0).astype(float)


def volatility_adjusted_labels(
    close: pd.Series,
    vol_window: int = 20,
    vol_multiplier: float = 0.75,
    holding_period: int = 5,
    min_vol_pct: float = 0.005,
) -> pd.Series:
    """
    Volatility-adjusted event-based labeling.

    Labels a sample 1 (bullish event) or 0 (bearish/flat event) only when
    the forward return exceeds a volatility-scaled threshold.

    Flat markets produce labels close to 50/50 noise — this removes them
    by requiring the move to be economically meaningful relative to
    current volatility. Only significant price events are labeled.

    Parameters
    ----------
    vol_window     : Rolling window for realised volatility estimate
    vol_multiplier : Label fires when |return| > multiplier × daily_vol × sqrt(horizon)
    holding_period : Forward bars to measure return over
    min_vol_pct    : Minimum threshold (avoids labeling tiny-vol environments)

    Returns
    -------
    pd.Series of {0.0, 1.0, NaN}:
        1.0 = significant up move (above vol threshold)
        0.0 = significant down move or flat (below negative threshold)
        NaN = move too small to classify (noise — excluded from training)
    """
    import numpy as np

    log_ret = np.log(close / close.shift(1))
    daily_vol = log_ret.rolling(vol_window).std()
    # Horizon-scaled threshold
    threshold = np.maximum(
        vol_multiplier * daily_vol * np.sqrt(holding_period),
        min_vol_pct,
    )

    fwd_log_ret = np.log(close.shift(-holding_period) / close)

    labels = pd.Series(np.nan, index=close.index)
    labels[fwd_log_ret > threshold] = 1.0
    labels[fwd_log_ret < -threshold] = 0.0
    # Rows where |fwd_ret| < threshold remain NaN — excluded from training

    return labels


def asymmetric_triple_barrier(
    close: pd.Series,
    vol_window: int = 20,
    profit_multiplier: float = 0.75,
    stop_multiplier: float = 0.75,
    holding_period: int = 10,
) -> pd.Series:
    """
    Asymmetric triple-barrier labels with volatility-scaled barriers.

    Profit target = profit_multiplier × vol × sqrt(horizon) — wide: let winners run
    Stop loss     = stop_multiplier × vol × sqrt(horizon)  — tight: cut losers fast
    Time limit    = holding_period bars

    Returns 1 (profit hit), 0 (stop hit or time expired).
    NaN in last holding_period bars (no forward data).

    The asymmetry (wider profit, tighter stop) encodes the "let winners run,
    cut losers fast" principle directly into the label, aligning the training
    objective with sound position management.
    """
    import numpy as np

    log_ret = np.log(close / close.shift(1))
    daily_vol = log_ret.rolling(vol_window).std()

    prices = close.values
    vols = daily_vol.values
    n = len(prices)
    labels = np.full(n, np.nan)

    for i in range(n - 1):
        if np.isnan(vols[i]) or vols[i] == 0:
            continue
        entry = prices[i]
        vol_i = vols[i]
        profit_barrier = entry * np.exp(profit_multiplier * vol_i * np.sqrt(holding_period))
        stop_barrier = entry * np.exp(-stop_multiplier * vol_i * np.sqrt(holding_period))

        end = min(i + holding_period, n - 1)
        label = 0  # time expiry = not profitable
        for j in range(i + 1, end + 1):
            p = prices[j]
            if p >= profit_barrier:
                label = 1
                break
            if p <= stop_barrier:
                label = 0
                break
        labels[i] = label

    return pd.Series(labels, index=close.index)
