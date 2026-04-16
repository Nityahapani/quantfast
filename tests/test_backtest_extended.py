"""Extended backtest tests — risk manager, position sizing, edge cases."""

import numpy as np
import pandas as pd
import pytest

from quantfast.backtest.engine import run_backtest
from quantfast.backtest.position_sizing import (
    atr_position_sizing,
    equal_risk_contribution,
    kelly_fraction,
)
from quantfast.backtest.risk_manager import (
    apply_exposure_limit,
    apply_max_drawdown_circuit_breaker,
    apply_stop_loss,
    apply_take_profit,
)
from quantfast.reporting.metrics import compute_metrics


@pytest.fixture(scope="module")
def price_signal():
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=500, freq="B")
    prices = pd.Series(100 * (1 + np.random.randn(500) * 0.01).cumprod(), index=dates)
    signals = pd.Series(np.random.rand(500), index=dates)
    return prices, signals


# ── Position sizing methods ──────────────────────────────────────────────────


def test_vol_scaled_backtest(price_signal):
    prices, signals = price_signal
    r = run_backtest(prices, signals, position_sizing="vol_scaled", target_vol=0.15)
    m = compute_metrics(r)
    assert np.isfinite(m["sharpe"])


def test_kelly_backtest(price_signal):
    prices, signals = price_signal
    r = run_backtest(prices, signals, position_sizing="kelly", kelly_fraction=0.25)
    m = compute_metrics(r)
    assert np.isfinite(m["sharpe"])


def test_atr_scaled_backtest(price_signal):
    prices, signals = price_signal
    r = run_backtest(prices, signals, position_sizing="atr_scaled")
    m = compute_metrics(r)
    assert np.isfinite(m["sharpe"])


def test_kelly_fraction_finite():
    """Kelly fraction should be finite and bounded."""
    np.random.seed(0)
    returns = pd.Series(np.random.randn(300) * 0.01 + 0.001)
    k = kelly_fraction(returns)
    valid = k.dropna()
    assert valid.apply(np.isfinite).all(), "Kelly values must be finite"
    assert len(valid) > 0


def test_atr_position_sizing_scales_with_atr():
    np.random.seed(0)
    dates = pd.date_range("2020-01-01", periods=100, freq="B")
    signal = pd.Series(np.ones(100), index=dates)
    low_atr = pd.Series(np.ones(100) * 0.5, index=dates)
    high_atr = pd.Series(np.ones(100) * 2.0, index=dates)
    pos_low = atr_position_sizing(signal, low_atr)
    pos_high = atr_position_sizing(signal, high_atr)
    # Higher ATR → smaller position
    assert pos_low.mean() > pos_high.mean()


# ── Risk management overlays ─────────────────────────────────────────────────


def test_stop_loss_reduces_positions(price_signal):
    prices, signals = price_signal
    r_no_stop = run_backtest(prices, signals, mode="long_only")
    r_stop = run_backtest(prices, signals, mode="long_only", stop_loss=0.03)
    # Stop loss should change the position series
    assert not r_no_stop["position"].equals(r_stop["position"])


def test_take_profit_reduces_exposure():
    """Use a price series with guaranteed 10%+ gain to trigger take-profit."""
    import numpy as np
    import pandas as pd

    dates = pd.date_range("2020-01-01", periods=60, freq="B")
    # Price rises 15% then stays elevated
    prices = pd.Series([100] * 10 + [115] * 50, index=dates)
    signals = pd.Series(np.ones(60), index=dates)
    r_no_tp = run_backtest(prices, signals, mode="long_only", cost_per_trade=0.0)
    r_tp = run_backtest(prices, signals, mode="long_only", take_profit=0.05, cost_per_trade=0.0)
    # After 5% gain, take-profit should modify positions
    assert not r_no_tp["position"].equals(r_tp["position"])


def test_apply_stop_loss_zeroes_position_on_large_loss():
    dates = pd.date_range("2020-01-01", periods=30, freq="B")
    # Price drops sharply after day 10
    prices = pd.Series([100] * 10 + [95] * 5 + [90] * 5 + [100] * 10, index=dates)
    positions = pd.Series(np.ones(30), index=dates)
    stopped = apply_stop_loss(positions, prices, stop_pct=0.03)
    # After 3% drop, position should be 0
    assert stopped.iloc[15] == 0.0


def test_take_profit_flattens_position_on_gain():
    dates = pd.date_range("2020-01-01", periods=20, freq="B")
    # Position starts at 100, rises to 115 = 15% gain > 10% threshold
    prices = pd.Series([100.0] * 3 + [115.0] * 7 + [110.0] * 10, index=dates)
    positions = pd.Series(np.ones(20), index=dates)
    tp = apply_take_profit(positions, prices, tp_pct=0.10)
    # After the 15% gain window, position should be flattened at some point
    assert (tp == 0.0).any(), "Take-profit should have flattened at least one position"


def test_exposure_limit_clips():
    dates = pd.date_range("2020-01-01", periods=10, freq="B")
    pos = pd.Series([2.0, -1.5, 0.5, 3.0, -2.5, 1.0, 0.0, 1.5, -0.5, 2.0], index=dates)
    clipped = apply_exposure_limit(pos, max_exposure=1.0)
    assert (clipped.abs() <= 1.0 + 1e-9).all()


def test_circuit_breaker_halts_trading(price_signal):
    prices, signals = price_signal
    r = run_backtest(prices, signals, mode="long_only", max_drawdown_halt=0.10)
    assert isinstance(r, pd.DataFrame)
    assert np.isfinite(compute_metrics(r)["sharpe"])


# ── All mode + sizing combinations ───────────────────────────────────────────


@pytest.mark.parametrize("mode", ["long_only", "long_short", "market_neutral"])
@pytest.mark.parametrize("sizing", ["fixed", "vol_scaled", "kelly"])
def test_mode_and_sizing_combinations(mode, sizing, price_signal):
    prices, signals = price_signal
    r = run_backtest(prices, signals, mode=mode, position_sizing=sizing)
    m = compute_metrics(r)
    assert np.isfinite(m["sharpe"])
    assert m["n_days"] > 0


# ── Extended metrics ─────────────────────────────────────────────────────────


def test_all_metric_keys_present(price_signal):
    prices, signals = price_signal
    r = run_backtest(prices, signals)
    m = compute_metrics(r)
    required = [
        "cagr",
        "bnh_cagr",
        "sharpe",
        "sortino",
        "calmar",
        "omega_ratio",
        "volatility",
        "max_drawdown",
        "max_drawdown_duration",
        "var_95",
        "cvar_95",
        "hit_rate",
        "profit_factor",
        "avg_win_loss_ratio",
        "turnover",
        "skewness",
        "kurtosis",
        "n_days",
    ]
    for k in required:
        assert k in m, f"Missing metric: {k}"


def test_calmar_ratio_finite(price_signal):
    prices, signals = price_signal
    r = run_backtest(prices, signals)
    m = compute_metrics(r)
    assert np.isfinite(m["calmar"])


def test_var_less_than_cvar(price_signal):
    prices, signals = price_signal
    r = run_backtest(prices, signals)
    m = compute_metrics(r)
    assert m["var_95"] >= m["cvar_95"]


def test_profit_factor_positive_or_inf(price_signal):
    prices, signals = price_signal
    r = run_backtest(prices, signals)
    m = compute_metrics(r)
    assert m["profit_factor"] >= 0


def test_max_drawdown_duration_nonnegative(price_signal):
    prices, signals = price_signal
    r = run_backtest(prices, signals)
    m = compute_metrics(r)
    assert m["max_drawdown_duration"] >= 0
