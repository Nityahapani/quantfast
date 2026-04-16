"""Tests for the backtest engine."""

import numpy as np
import pandas as pd
import pytest

from quantfast.backtest.engine import run_backtest
from quantfast.reporting.metrics import compute_metrics


@pytest.fixture
def price_signal():
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=500, freq="B")
    prices = pd.Series(100 * (1 + np.random.randn(500) * 0.01).cumprod(), index=dates)
    signals = pd.Series(np.random.rand(500), index=dates)
    return prices, signals


def test_backtest_returns_dataframe(price_signal):
    prices, signals = price_signal
    result = run_backtest(prices, signals)
    assert isinstance(result, pd.DataFrame)
    required_cols = ["position", "strategy_return", "cumulative"]
    for col in required_cols:
        assert col in result.columns


def test_no_lookahead_bias(price_signal):
    """Signal on day T should only affect position on day T+1."""
    prices, signals = price_signal
    result = run_backtest(prices, signals)
    # position at t=0 should be 0 (shifted from NaN signal)
    assert result["position"].iloc[0] == 0.0


def test_long_only_positions_nonnegative(price_signal):
    prices, signals = price_signal
    result = run_backtest(prices, signals, mode="long_only")
    assert (result["position"] >= -1e-9).all()


def test_long_short_positions_range(price_signal):
    prices, signals = price_signal
    result = run_backtest(prices, signals, mode="long_short")
    assert result["position"].abs().max() <= 1.0 + 1e-6


def test_zero_cost_higher_return(price_signal):
    prices, signals = price_signal
    r_cost = run_backtest(prices, signals, cost_per_trade=0.01, slippage=0.005)
    r_free = run_backtest(prices, signals, cost_per_trade=0.0, slippage=0.0)
    # With higher costs, cumulative return should be lower or equal
    assert r_free["cumulative"].iloc[-1] >= r_cost["cumulative"].iloc[-1]


def test_metrics_sharpe_finite(price_signal):
    prices, signals = price_signal
    result = run_backtest(prices, signals)
    m = compute_metrics(result)
    assert np.isfinite(m["sharpe"])
    assert np.isfinite(m["max_drawdown"])
    assert 0.0 <= m["hit_rate"] <= 1.0


def test_perfect_signal():
    """Perfect signal should yield positive Sharpe."""
    dates = pd.date_range("2020-01-01", periods=252, freq="B")
    np.random.seed(0)
    returns = np.random.randn(252) * 0.01
    prices = pd.Series(100 * (1 + returns).cumprod(), index=dates)
    # Signal = 1 when tomorrow is up, 0 when down (perfect knowledge)
    future_ret = pd.Series(returns, index=dates).shift(-1).fillna(0)
    signals = (future_ret > 0).astype(float)
    # Note: signals shift by 1 inside run_backtest, so perfect signal shifts correctly
    result = run_backtest(prices, signals, cost_per_trade=0.0, slippage=0.0)
    m = compute_metrics(result)
    # Perfect signal (ignoring the shift) should have positive return
    assert m["total_return"] > 0
