"""Tests for accuracy utilities: IC, winsorisation, feature selection."""

import numpy as np
import pandas as pd
import pytest

from quantfast.data.synthetic import make_ohlcv
from quantfast.features.accuracy import (
    backtest_overfitting_probability,
    compute_information_coefficient,
    ic_decay,
    rolling_ic,
    select_features_by_ic,
    winsorise,
)
from quantfast.features.registry import build_features


@pytest.fixture(scope="module")
def feature_target():
    ohlcv = make_ohlcv(n=400, seed=42)
    df = build_features(ohlcv.copy(), ["rsi", "macd", "atr", "volume_zscore"])
    future_ret = (df["Close"].shift(-1) > df["Close"]).astype(float)
    fc = [c for c in df.columns if c not in ["Open", "High", "Low", "Close", "Volume"]]
    df.dropna(inplace=True)
    return df[fc], future_ret.reindex(df.index).dropna()


def test_ic_returns_series(feature_target):
    X, y = feature_target
    ic = compute_information_coefficient(X, y)
    assert isinstance(ic, pd.Series)
    assert len(ic) == len(X.columns)


def test_ic_values_in_range(feature_target):
    X, y = feature_target
    ic = compute_information_coefficient(X, y)
    assert (ic.abs() <= 1.0 + 1e-9).all()


def test_ic_finite(feature_target):
    X, y = feature_target
    ic = compute_information_coefficient(X, y)
    assert ic.apply(np.isfinite).all()


def test_ic_perfect_feature():
    """A feature perfectly correlated with target should have |IC| = 1."""
    np.random.seed(0)
    y = pd.Series(np.random.randn(200))
    X = pd.DataFrame({"perfect": y, "noise": np.random.randn(200)})
    ic = compute_information_coefficient(X, y, method="pearson")
    assert abs(ic["perfect"]) > 0.95


def test_ic_noise_feature_low():
    """A random feature should have |IC| close to 0."""
    np.random.seed(42)
    y = pd.Series(np.random.randn(500))
    X = pd.DataFrame({"noise": np.random.randn(500)})
    ic = compute_information_coefficient(X, y)
    assert abs(ic["noise"]) < 0.15


def test_select_features_by_ic_filters(feature_target):
    X, y = feature_target
    ic = compute_information_coefficient(X, y)
    selected = select_features_by_ic(ic, threshold=0.01)
    assert isinstance(selected, list)
    assert all(f in X.columns for f in selected)


def test_select_features_removes_low_ic(feature_target):
    X, y = feature_target
    ic = compute_information_coefficient(X, y)
    # Use very high threshold — should select fewer features
    selected_strict = select_features_by_ic(ic, threshold=0.5)
    selected_loose = select_features_by_ic(ic, threshold=0.0)
    assert len(selected_strict) <= len(selected_loose)


def test_winsorise_clips_extremes():
    np.random.seed(0)
    X = pd.DataFrame({"a": np.random.randn(1000)})
    X.loc[0, "a"] = 1000.0  # extreme outlier
    X.loc[1, "a"] = -1000.0
    X_w = winsorise(X)
    assert X_w["a"].max() < 10.0
    assert X_w["a"].min() > -10.0


def test_winsorise_preserves_shape(feature_target):
    X, _ = feature_target
    X_w = winsorise(X)
    assert X_w.shape == X.shape


def test_winsorise_no_nan_added(feature_target):
    X, _ = feature_target
    X_w = winsorise(X.fillna(0))
    assert X_w.isnull().sum().sum() == 0


def test_ic_decay_returns_dataframe(feature_target):
    X, y = feature_target
    decay = ic_decay(X, y, lags=(1, 5))
    assert isinstance(decay, pd.DataFrame)
    assert len(decay) == 2


def test_pbo_all_negative_is_one():
    pbo = backtest_overfitting_probability([-1.0, -0.5, -0.2])
    assert pbo == 1.0


def test_pbo_all_positive_is_zero():
    pbo = backtest_overfitting_probability([0.5, 1.0, 2.0])
    assert pbo == 0.0


def test_pbo_mixed():
    pbo = backtest_overfitting_probability([1.0, -0.5, 0.8, -0.3])
    assert 0.0 < pbo < 1.0
