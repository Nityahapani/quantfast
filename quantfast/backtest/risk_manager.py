"""
Risk management overlays applied on top of position signals.
Stop-loss, take-profit, max drawdown circuit breaker, exposure limits.
"""

import numpy as np
import pandas as pd


def apply_stop_loss(positions: pd.Series, prices: pd.Series, stop_pct: float = 0.05) -> pd.Series:
    """
    Flatten position if price drops stop_pct from entry.
    Resets entry price on each new position.
    """
    pos = positions.copy()
    entry_price = np.nan
    active = 0.0

    new_pos = []
    for i, (date, signal) in enumerate(pos.items()):
        price = prices.loc[date] if date in prices.index else np.nan

        if signal != active:
            entry_price = price
            active = signal

        if active != 0 and not np.isnan(entry_price) and not np.isnan(price):
            loss = (price - entry_price) / entry_price * np.sign(active)
            if loss < -stop_pct:
                active = 0.0
                entry_price = np.nan

        new_pos.append(active)

    return pd.Series(new_pos, index=pos.index)


def apply_take_profit(positions: pd.Series, prices: pd.Series, tp_pct: float = 0.10) -> pd.Series:
    """Flatten position if price rises take_profit % from entry."""
    pos = positions.copy()
    entry_price = np.nan
    active = 0.0
    new_pos = []

    for date, signal in pos.items():
        price = prices.loc[date] if date in prices.index else np.nan
        if signal != active:
            entry_price = price
            active = signal
        if active != 0 and not np.isnan(entry_price) and not np.isnan(price):
            gain = (price - entry_price) / entry_price * np.sign(active)
            if gain > tp_pct:
                active = 0.0
                entry_price = np.nan
        new_pos.append(active)

    return pd.Series(new_pos, index=pos.index)


def apply_max_drawdown_circuit_breaker(
    positions: pd.Series, cumulative_returns: pd.Series, max_dd: float = 0.20
) -> pd.Series:
    """
    Stop trading entirely if portfolio drawdown exceeds max_dd.
    Resumes when drawdown recovers above max_dd / 2.
    """
    pos = positions.copy()
    halted = False
    peak = 1.0
    new_pos = []

    cum = cumulative_returns.reindex(pos.index).ffill().fillna(1.0)

    for date, signal in pos.items():
        val = cum.loc[date] if date in cum.index else 1.0
        peak = max(peak, val)
        dd = (val - peak) / peak

        if not halted and dd <= -max_dd:
            halted = True
        elif halted and dd >= -max_dd / 2:
            halted = False

        new_pos.append(0.0 if halted else signal)

    return pd.Series(new_pos, index=pos.index)


def apply_exposure_limit(positions: pd.Series, max_exposure: float = 1.0) -> pd.Series:
    """Clip absolute position size to max_exposure."""
    return positions.clip(-max_exposure, max_exposure)
