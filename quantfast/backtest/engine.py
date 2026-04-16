"""
Backtest engine — converts model signals to P&L.
Signal on day T → position held from open of day T+1.
Supports: stop-loss, take-profit, multiple position sizing methods.
"""

import numpy as np
import pandas as pd


def run_backtest(
    prices: pd.Series,
    signals: pd.Series,
    mode: str = "long_only",
    cost_per_trade: float = 0.001,
    slippage: float = 0.0005,
    position_sizing: str = "fixed",
    vol_window: int = 21,
    stop_loss: float = None,
    take_profit: float = None,
    max_drawdown_halt: float = None,
    target_vol: float = 0.15,
    kelly_fraction: float = 0.25,
) -> pd.DataFrame:
    """
    Parameters
    ----------
    prices              : Close prices aligned to signals index
    signals             : Raw model output (0/1 classification or float regression)
    mode                : "long_only" | "long_short" | "market_neutral"
    cost_per_trade      : fraction per one-way trade
    slippage            : fraction added to cost
    position_sizing     : "fixed" | "vol_scaled" | "kelly" | "atr_scaled"
    vol_window          : window for volatility calculation
    stop_loss           : fraction loss to trigger stop (e.g. 0.05 = 5%)
    take_profit         : fraction gain to trigger take-profit
    max_drawdown_halt   : halt trading if portfolio DD exceeds this
    target_vol          : annualised target vol for vol_scaled sizing
    kelly_fraction      : fraction of Kelly criterion to use

    Returns
    -------
    pd.DataFrame with position, daily_return, strategy_return, cumulative, bnh_cumulative
    """
    prices = prices.copy().sort_index()
    signals = signals.reindex(prices.index)

    # ── 1. Convert signals to raw positions ──────────────────────────────────
    if mode == "long_only":
        raw_pos = (signals > 0.5).astype(float)
    elif mode == "long_short":
        raw_pos = np.sign(signals - 0.5)
    elif mode == "market_neutral":
        raw_pos = np.sign(signals - signals.median())
    else:
        raise ValueError(f"Unknown mode: {mode}. Choose: long_only, long_short, market_neutral")

    raw_pos = pd.Series(raw_pos, index=prices.index)

    # ── 2. Position sizing ───────────────────────────────────────────────────
    log_ret = np.log(prices / prices.shift(1))

    if position_sizing == "vol_scaled":
        rolling_vol = log_ret.rolling(vol_window).std() * np.sqrt(252)
        vol_scalar = (target_vol / rolling_vol.replace(0, np.nan)).clip(0.1, 3.0)
        positions = raw_pos * vol_scalar.fillna(1.0)

    elif position_sizing == "kelly":
        from .position_sizing import kelly_fraction as kf

        k = kf(log_ret, fraction=kelly_fraction)
        positions = raw_pos * k.abs()  # direction from raw_pos, size from kelly

    elif position_sizing == "atr_scaled":
        from .position_sizing import atr_position_sizing

        high = prices * 1.01  # synthetic high/low if not available
        low = prices * 0.99
        tr = pd.concat(
            [high - low, (high - prices.shift(1)).abs(), (low - prices.shift(1)).abs()], axis=1
        ).max(axis=1)
        atr = tr.ewm(span=14, adjust=False).mean()
        positions = atr_position_sizing(raw_pos, atr)

    else:  # fixed
        positions = raw_pos

    # ── 3. No-lookahead: shift by 1 ─────────────────────────────────────────
    positions = positions.shift(1).fillna(0)

    # ── 4. Risk management overlays ─────────────────────────────────────────
    if stop_loss is not None:
        from .risk_manager import apply_stop_loss

        positions = apply_stop_loss(positions, prices, stop_pct=stop_loss)

    if take_profit is not None:
        from .risk_manager import apply_take_profit

        positions = apply_take_profit(positions, prices, tp_pct=take_profit)

    # ── 5. Costs ─────────────────────────────────────────────────────────────
    daily_ret = prices.pct_change()
    pos_change = positions.diff().abs().fillna(0)
    total_cost = pos_change * (cost_per_trade + slippage)

    # ── 6. Returns ───────────────────────────────────────────────────────────
    strategy_ret = positions * daily_ret - total_cost

    # Circuit breaker applied AFTER we know cumulative returns
    strat_filled = strategy_ret.fillna(0)
    cumulative = (1 + strat_filled).cumprod()

    if max_drawdown_halt is not None:
        from .risk_manager import apply_max_drawdown_circuit_breaker

        positions = apply_max_drawdown_circuit_breaker(
            positions, cumulative, max_dd=max_drawdown_halt
        )
        # Recalculate after halt
        pos_change = positions.diff().abs().fillna(0)
        total_cost = pos_change * (cost_per_trade + slippage)
        strategy_ret = positions * daily_ret - total_cost
        strat_filled = strategy_ret.fillna(0)
        cumulative = (1 + strat_filled).cumprod()

    bnh_filled = daily_ret.fillna(0)

    return pd.DataFrame(
        {
            "position": positions,
            "daily_return": daily_ret,
            "strategy_return": strategy_ret,
            "bnh_return": daily_ret,
            "cumulative": cumulative,
            "bnh_cumulative": (1 + bnh_filled).cumprod(),
        }
    )
