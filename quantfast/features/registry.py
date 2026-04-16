"""
Feature registry: maps string names to builder functions.
"""

from .calendar import add_calendar_features, add_market_regime
from .microstructure import (
    add_amihud_illiquidity,
    add_close_location_value,
    add_kyle_lambda,
    add_roll_spread,
    add_volume_clock,
)
from .momentum import add_adx, add_lagged_returns, add_macd, add_roc, add_rsi, add_stochastic
from .multiframe import (
    add_monthly_momentum,
    add_timeframe_divergence,
    add_weekly_macd,
    add_weekly_momentum,
    add_weekly_rsi,
    add_weekly_volatility,
)
from .price import add_gap, add_hl_spread, add_log_returns, add_mean_reversion_zscore
from .regime import (
    add_drawdown_state,
    add_support_resistance,
    add_trend_strength,
    add_volatility_regime,
)
from .sentiment import (
    add_candle_patterns,
    add_efficiency_ratio,
    add_momentum_divergence,
    add_overnight_gap_features,
    add_price_volume_divergence,
)
from .statistical import (
    add_autocorrelation,
    add_half_life_mean_reversion,
    add_hurst_exponent,
    add_zscore_of_zscore,
)
from .volatility import add_atr, add_bollinger, add_parkinson_vol, add_realized_vol
from .volume import add_obv, add_volume_price_trend, add_volume_zscore, add_vwap_deviation

REGISTRY = {
    # Momentum
    "rsi": add_rsi,
    "macd": add_macd,
    "roc": add_roc,
    "adx": add_adx,
    "stochastic": add_stochastic,
    "lagged_returns": add_lagged_returns,
    # Volatility
    "bollinger": add_bollinger,
    "atr": add_atr,
    "realized_vol": add_realized_vol,
    "parkinson_vol": add_parkinson_vol,
    # Volume
    "volume_zscore": add_volume_zscore,
    "obv": add_obv,
    "vwap_deviation": add_vwap_deviation,
    "vpt": add_volume_price_trend,
    # Price/Statistical
    "log_returns": add_log_returns,
    "zscore": add_mean_reversion_zscore,
    "hl_spread": add_hl_spread,
    "gap": add_gap,
    # Calendar/Regime
    "calendar": add_calendar_features,
    "regime": add_market_regime,
    # Sentiment
    "pv_divergence": add_price_volume_divergence,
    "overnight_gap": add_overnight_gap_features,
    "momentum_divergence": add_momentum_divergence,
    "candle_patterns": add_candle_patterns,
    "efficiency_ratio": add_efficiency_ratio,
    # Microstructure
    "amihud": add_amihud_illiquidity,
    "roll_spread": add_roll_spread,
    "kyle_lambda": add_kyle_lambda,
    "volume_clock": add_volume_clock,
    "clv": add_close_location_value,
    # Statistical
    "autocorrelation": add_autocorrelation,
    "hurst": add_hurst_exponent,
    "zscore_of_zscore": add_zscore_of_zscore,
    "half_life": add_half_life_mean_reversion,
    # Advanced Regime
    "vol_regime": add_volatility_regime,
    "trend_strength": add_trend_strength,
    "drawdown_state": add_drawdown_state,
    "support_resistance": add_support_resistance,
    # Multi-timeframe
    "weekly_rsi": add_weekly_rsi,
    "weekly_macd": add_weekly_macd,
    "weekly_momentum": add_weekly_momentum,
    "monthly_momentum": add_monthly_momentum,
    "weekly_volatility": add_weekly_volatility,
    "timeframe_divergence": add_timeframe_divergence,
}


def build_features(df, feature_list, macro_df=None):
    """
    Build features from a list of strings or callables.
    String names are looked up in REGISTRY.
    Callables receive df and must return df.
    """
    from .macro import add_macro_features

    df = df.copy()
    for feat in feature_list:
        if callable(feat):
            df = feat(df)
        elif isinstance(feat, str):
            if feat in ("vix", "spy_return", "macro"):
                if macro_df is not None:
                    df = add_macro_features(df, macro_df)
            elif feat in REGISTRY:
                df = REGISTRY[feat](df)
            else:
                raise ValueError(
                    f"Unknown feature: '{feat}'. " f"Available: {sorted(REGISTRY.keys())}"
                )
        else:
            raise TypeError(f"Feature must be str or callable, got {type(feat)}")
    return df
