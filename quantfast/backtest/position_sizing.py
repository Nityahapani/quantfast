"""
Position sizing methods beyond fixed and vol-scaled.
"""

import numpy as np
import pandas as pd


def kelly_fraction(returns: pd.Series, fraction: float = 0.25) -> pd.Series:
    """
    Kelly Criterion: f* = (p*b - q) / b
    where p = win rate, q = loss rate, b = win/loss ratio.
    Uses fractional Kelly for safety (default 25%).
    Applied as a rolling estimate.
    """
    window = 60
    win_mask = returns > 0
    p = win_mask.rolling(window).mean()
    avg_win = returns[returns > 0].rolling(window).mean().reindex(returns.index).fillna(0)
    avg_loss = returns[returns < 0].abs().rolling(window).mean().reindex(returns.index).fillna(1e-6)
    b = avg_win / avg_loss.replace(0, 1e-6)
    q = 1 - p
    kelly = (p * b - q) / b.replace(0, 1e-6)
    kelly = kelly.clip(-1, 1) * fraction
    return kelly.fillna(0)


def equal_risk_contribution(
    signal: pd.Series, volatility: pd.Series, target_vol: float = 0.15
) -> pd.Series:
    """
    Volatility-target position sizing: position = signal * (target_vol / rolling_vol).
    Clips to [-3, 3] for safety.
    """
    scalar = (target_vol / volatility.replace(0, np.nan)).clip(0.1, 3.0)
    return (signal * scalar).fillna(0)


def max_drawdown_sizing(
    signal: pd.Series, current_dd: pd.Series, dd_threshold: float = 0.10
) -> pd.Series:
    """
    Reduce position size when in drawdown beyond threshold.
    Scales linearly from full size at 0% DD to 0 at 2x threshold.
    """
    dd_scalar = (1 - current_dd.abs() / (2 * dd_threshold)).clip(0, 1)
    return signal * dd_scalar


def atr_position_sizing(
    signal: pd.Series, atr: pd.Series, risk_per_trade: float = 0.01, portfolio_value: float = 1.0
) -> pd.Series:
    """
    Size position so that 1 ATR move = risk_per_trade fraction of portfolio.
    position_size = (portfolio_value * risk_per_trade) / ATR
    """
    size = (portfolio_value * risk_per_trade) / atr.replace(0, np.nan)
    return (signal * size).clip(-3, 3).fillna(0)
