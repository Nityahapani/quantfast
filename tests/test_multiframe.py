"""Tests for multi-timeframe features."""

import numpy as np
import pandas as pd
import pytest

from quantfast.data.synthetic import make_ohlcv
from quantfast.features.multiframe import (
    add_monthly_momentum,
    add_timeframe_divergence,
    add_weekly_macd,
    add_weekly_momentum,
    add_weekly_rsi,
    add_weekly_volatility,
)


@pytest.fixture(scope="module")
def ohlcv():
    return make_ohlcv(n=600, seed=42)


def test_weekly_rsi_range(ohlcv):
    df = add_weekly_rsi(ohlcv.copy())
    assert "rsi_weekly" in df.columns
    valid = df["rsi_weekly"].dropna()
    assert (valid >= 0).all() and (valid <= 100).all()


def test_weekly_rsi_length(ohlcv):
    df = add_weekly_rsi(ohlcv.copy())
    assert len(df) == len(ohlcv)


def test_weekly_macd_columns(ohlcv):
    df = add_weekly_macd(ohlcv.copy())
    assert "macd_weekly" in df.columns
    assert "macd_hist_weekly" in df.columns


def test_weekly_momentum_finite(ohlcv):
    df = add_weekly_momentum(ohlcv.copy())
    assert "momentum_weekly" in df.columns
    valid = df["momentum_weekly"].dropna()
    assert valid.apply(np.isfinite).all()


def test_monthly_momentum_finite(ohlcv):
    df = add_monthly_momentum(ohlcv.copy())
    assert "momentum_monthly" in df.columns
    valid = df["momentum_monthly"].dropna()
    assert valid.apply(np.isfinite).all()


def test_weekly_volatility_positive(ohlcv):
    df = add_weekly_volatility(ohlcv.copy())
    assert "realized_vol_weekly" in df.columns
    valid = df["realized_vol_weekly"].dropna()
    assert (valid > 0).all()


def test_timeframe_divergence_finite(ohlcv):
    df = add_timeframe_divergence(ohlcv.copy())
    assert "rsi_timeframe_divergence" in df.columns
    valid = df["rsi_timeframe_divergence"].dropna()
    assert valid.apply(np.isfinite).all()


def test_weekly_rsi_different_from_daily(ohlcv):
    """Weekly RSI should differ from daily RSI (different timeframe)."""
    from quantfast.features.momentum import add_rsi

    df = add_rsi(ohlcv.copy())
    df = add_weekly_rsi(df)
    # Weekly and daily RSI should not be identical
    common = df[["rsi_14", "rsi_weekly"]].dropna()
    assert not common["rsi_14"].equals(common["rsi_weekly"])
    # Weekly RSI should have fewer unique values (less granular)
    assert common["rsi_weekly"].nunique() <= common["rsi_14"].nunique()


def test_registry_has_multiframe_features():
    from quantfast.features.registry import REGISTRY

    for feat in ["weekly_rsi", "weekly_macd", "weekly_momentum", "monthly_momentum"]:
        assert feat in REGISTRY, f"Missing {feat} in REGISTRY"
