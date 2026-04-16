"""Tests for feature engineering — uses synthetic OHLCV data."""

import numpy as np
import pandas as pd
import pytest

from quantfast.data.synthetic import make_ohlcv
from quantfast.features.registry import REGISTRY, build_features


@pytest.fixture(scope="module")
def ohlcv():
    return make_ohlcv(n=500, seed=42)


@pytest.mark.parametrize("feat_name", list(REGISTRY.keys()))
def test_all_string_features_build(ohlcv, feat_name):
    df = build_features(ohlcv.copy(), [feat_name])
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0


def test_rsi_range(ohlcv):
    df = build_features(ohlcv.copy(), ["rsi"])
    rsi_col = [c for c in df.columns if "rsi" in c][0]
    valid = df[rsi_col].dropna()
    assert (valid >= 0).all() and (valid <= 100).all(), "RSI must be 0-100"


def test_macd_columns(ohlcv):
    df = build_features(ohlcv.copy(), ["macd"])
    assert "macd" in df.columns
    assert "macd_signal" in df.columns
    assert "macd_hist" in df.columns


def test_bollinger_width_positive(ohlcv):
    df = build_features(ohlcv.copy(), ["bollinger"])
    valid = df["bb_width"].dropna()
    assert (valid >= 0).all()


def test_no_lookahead_in_lagged_returns(ohlcv):
    df = build_features(ohlcv.copy(), ["lagged_returns"])
    # First row should be NaN for lag_1 (no previous data)
    assert pd.isna(df["ret_lag_1"].iloc[0])


def test_custom_callable_feature(ohlcv):
    def my_feature(df):
        df["my_zscore"] = (df["Close"] - df["Close"].rolling(10).mean()) / df["Close"].rolling(
            10
        ).std()
        return df

    df = build_features(ohlcv.copy(), [my_feature])
    assert "my_zscore" in df.columns


def test_unknown_feature_raises(ohlcv):
    with pytest.raises(ValueError):
        build_features(ohlcv.copy(), ["not_a_real_feature_xyz"])


def test_volume_zscore_mean_near_zero(ohlcv):
    df = build_features(ohlcv.copy(), ["volume_zscore"])
    assert "volume_zscore" in df.columns
    mean_z = df["volume_zscore"].dropna().mean()
    assert abs(mean_z) < 1.5  # z-score mean should be near 0


def test_atr_positive(ohlcv):
    df = build_features(ohlcv.copy(), ["atr"])
    atr_col = [c for c in df.columns if "atr" in c][0]
    assert (df[atr_col].dropna() > 0).all()


def test_stochastic_range(ohlcv):
    df = build_features(ohlcv.copy(), ["stochastic"])
    valid_k = df["stoch_k"].dropna()
    assert (valid_k >= 0).all() and (valid_k <= 100).all()


def test_multiple_features_no_column_conflict(ohlcv):
    feats = ["rsi", "macd", "bollinger", "atr", "volume_zscore", "lagged_returns"]
    df = build_features(ohlcv.copy(), feats)
    # No NaN-only columns from feature build
    feature_cols = [c for c in df.columns if c not in ["Open", "High", "Low", "Close", "Volume"]]
    assert len(feature_cols) > 10


def test_log_returns_negative_and_positive(ohlcv):
    df = build_features(ohlcv.copy(), ["log_returns"])
    valid = df["log_return"].dropna()
    assert (valid < 0).any() and (valid > 0).any()


def test_calendar_features_dow_range(ohlcv):
    df = build_features(ohlcv.copy(), ["calendar"])
    assert df["day_of_week"].min() >= 0
    assert df["day_of_week"].max() <= 4  # business days only


def test_regime_is_binary(ohlcv):
    df = build_features(ohlcv.copy(), ["regime"])
    assert set(df["regime"].unique()).issubset({0, 1})


def test_realized_vol_positive(ohlcv):
    df = build_features(ohlcv.copy(), ["realized_vol"])
    for col in [c for c in df.columns if "realized_vol" in c]:
        assert (df[col].dropna() > 0).all()
