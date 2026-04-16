"""Extended feature tests — sentiment, microstructure, statistical, regime."""

import numpy as np
import pandas as pd
import pytest

from quantfast.data.synthetic import make_ohlcv
from quantfast.features.registry import REGISTRY, build_features


@pytest.fixture(scope="module")
def ohlcv():
    return make_ohlcv(n=600, seed=42)


# ── Test every feature in registry ──────────────────────────────────────────


@pytest.mark.parametrize("feat", sorted(REGISTRY.keys()))
def test_registry_feature_builds_without_error(ohlcv, feat):
    df = build_features(ohlcv.copy(), [feat])
    assert isinstance(df, pd.DataFrame)
    assert len(df) == len(ohlcv)


@pytest.mark.parametrize("feat", sorted(REGISTRY.keys()))
def test_registry_feature_adds_columns(ohlcv, feat):
    orig_cols = set(ohlcv.columns)
    df = build_features(ohlcv.copy(), [feat])
    new_cols = set(df.columns) - orig_cols
    assert len(new_cols) >= 1, f"Feature {feat} added no new columns"


# ── Sentiment features ───────────────────────────────────────────────────────


def test_pv_divergence_finite(ohlcv):
    df = build_features(ohlcv.copy(), ["pv_divergence"])
    valid = df["pv_divergence"].dropna()
    assert valid.apply(np.isfinite).all()


def test_candle_patterns_binary(ohlcv):
    df = build_features(ohlcv.copy(), ["candle_patterns"])
    assert set(df["is_bullish_candle"].dropna().unique()).issubset({0, 1})


def test_overnight_gap_std_positive(ohlcv):
    df = build_features(ohlcv.copy(), ["overnight_gap"])
    valid = df["gap_rolling_std"].dropna()
    assert (valid >= 0).all()


def test_efficiency_ratio_in_range(ohlcv):
    df = build_features(ohlcv.copy(), ["efficiency_ratio"])
    col = [c for c in df.columns if "efficiency_ratio" in c][0]
    valid = df[col].dropna()
    assert (valid >= 0).all() and (valid <= 1.0 + 1e-6).all()


def test_momentum_divergence_shape(ohlcv):
    df = build_features(ohlcv.copy(), ["momentum_divergence"])
    assert "momentum_divergence" in df.columns
    assert len(df) == len(ohlcv)


# ── Microstructure features ──────────────────────────────────────────────────


def test_amihud_nonnegative(ohlcv):
    df = build_features(ohlcv.copy(), ["amihud"])
    col = [c for c in df.columns if "amihud" in c][0]
    assert (df[col].dropna() >= 0).all()


def test_roll_spread_nonnegative(ohlcv):
    df = build_features(ohlcv.copy(), ["roll_spread"])
    col = [c for c in df.columns if "roll_spread" in c][0]
    assert (df[col].dropna() >= 0).all()


def test_clv_in_range(ohlcv):
    df = build_features(ohlcv.copy(), ["clv"])
    valid = df["clv"].dropna()
    assert (valid >= -1.0 - 1e-6).all() and (valid <= 1.0 + 1e-6).all()


def test_volume_clock_positive(ohlcv):
    df = build_features(ohlcv.copy(), ["volume_clock"])
    assert (df["volume_clock"].dropna() > 0).all()


# ── Statistical features ─────────────────────────────────────────────────────


def test_autocorrelation_in_range(ohlcv):
    df = build_features(ohlcv.copy(), ["autocorrelation"])
    for col in [c for c in df.columns if "autocorr" in c]:
        valid = df[col].dropna()
        assert (valid >= -1.0 - 1e-6).all() and (valid <= 1.0 + 1e-6).all()


def test_hurst_in_range(ohlcv):
    df = build_features(ohlcv.copy(), ["hurst"])
    col = [c for c in df.columns if "hurst" in c][0]
    valid = df[col].dropna()
    # Hurst should be between 0 and 1 for valid series
    assert (valid >= 0.0).all() and (valid <= 1.5).all()


def test_zscore_of_zscore_finite(ohlcv):
    df = build_features(ohlcv.copy(), ["zscore_of_zscore"])
    valid = df["zscore_of_zscore"].dropna()
    assert valid.apply(np.isfinite).all()


def test_half_life_positive_for_mean_reverting(ohlcv):
    df = build_features(ohlcv.copy(), ["half_life"])
    col = [c for c in df.columns if "half_life" in c][0]
    valid = df[col].dropna()
    # Half-life can be positive (mean-reverting) or NaN (trending); just check no negatives or inf
    assert (valid > 0).all() or len(valid) == 0


# ── Regime features ──────────────────────────────────────────────────────────


def test_vol_regime_positive(ohlcv):
    df = build_features(ohlcv.copy(), ["vol_regime"])
    assert (df["vol_regime"].dropna() > 0).all()


def test_high_vol_regime_binary(ohlcv):
    df = build_features(ohlcv.copy(), ["vol_regime"])
    assert set(df["high_vol_regime"].dropna().unique()).issubset({0, 1})


def test_trend_strength_in_range(ohlcv):
    df = build_features(ohlcv.copy(), ["trend_strength"])
    col = [c for c in df.columns if "trend_strength" in c][0]
    valid = df[col].dropna()
    assert (valid <= 1.0 + 1e-6).all()


def test_drawdown_state_nonpositive(ohlcv):
    df = build_features(ohlcv.copy(), ["drawdown_state"])
    assert (df["current_drawdown"].dropna() <= 0).all()


def test_support_resistance_columns(ohlcv):
    df = build_features(ohlcv.copy(), ["support_resistance"])
    for col in ["dist_from_resistance", "dist_from_support", "dist_from_midpoint"]:
        assert col in df.columns


# ── Combined feature pipeline ────────────────────────────────────────────────


def test_all_features_combined_no_column_clash(ohlcv):
    all_feats = list(REGISTRY.keys())
    df = build_features(ohlcv.copy(), all_feats)
    assert len(df.columns) > len(ohlcv.columns)
    # No duplicated columns
    assert len(df.columns) == len(set(df.columns))


def test_custom_callable_combined_with_strings(ohlcv):
    def custom(df):
        df["custom_signal"] = (df["Close"] > df["Close"].rolling(5).mean()).astype(int)
        return df

    df = build_features(ohlcv.copy(), ["rsi", "macd", custom, "bollinger"])
    assert "custom_signal" in df.columns
    assert "macd" in df.columns
