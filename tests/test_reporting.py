"""Tests for reporting modules: metrics, plots, tearsheet, SHAP."""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from quantfast.backtest.engine import run_backtest
from quantfast.data.synthetic import make_ohlcv
from quantfast.reporting.metrics import compute_metrics
from quantfast.reporting.plots import plot_drawdown, plot_equity_curve, plot_feature_importance
from quantfast.reporting.tearsheet import generate_tearsheet


@pytest.fixture(scope="module")
def sample_result():
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=500, freq="B")
    prices = pd.Series(100 * (1 + np.random.randn(500) * 0.01).cumprod(), index=dates)
    signals = pd.Series(np.random.rand(500), index=dates)
    return run_backtest(prices, signals)


def test_plot_equity_curve_returns_fig(sample_result):
    import matplotlib.pyplot as plt

    fig = plot_equity_curve(sample_result)
    assert fig is not None
    plt.close("all")


def test_plot_drawdown_returns_fig(sample_result):
    import matplotlib.pyplot as plt

    fig = plot_drawdown(sample_result)
    assert fig is not None
    plt.close("all")


def test_plot_feature_importance_with_dict(sample_result):
    import matplotlib.pyplot as plt

    imp = {"rsi": 0.3, "macd": 0.25, "atr": 0.2, "volume": 0.15, "gap": 0.1}
    fig = plot_feature_importance(imp)
    assert fig is not None
    plt.close("all")


def test_plot_feature_importance_empty_dict(sample_result):
    result = plot_feature_importance({})
    assert result is None


def test_tearsheet_saves_file(sample_result):
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        path = f.name
    try:
        generate_tearsheet(sample_result, title="Test Tearsheet", save_path=path)
        assert os.path.exists(path)
        assert os.path.getsize(path) > 1000  # real PNG, not empty
    finally:
        os.unlink(path)


def test_metrics_sortino_finite(sample_result):
    m = compute_metrics(sample_result)
    assert np.isfinite(m["sortino"])


def test_metrics_omega_ratio_positive(sample_result):
    m = compute_metrics(sample_result)
    assert m["omega_ratio"] >= 0


def test_metrics_skewness_finite(sample_result):
    m = compute_metrics(sample_result)
    assert np.isfinite(m["skewness"])


def test_equity_curve_saved_to_file(sample_result):
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        path = f.name
    try:
        plot_equity_curve(sample_result, save_path=path)
        assert os.path.exists(path)
        assert os.path.getsize(path) > 100
    finally:
        os.unlink(path)
