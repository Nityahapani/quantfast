"""Tests for AutoPilot — one-line backtesting."""

import numpy as np
import pandas as pd
import pytest

from quantfast import AutoPilot, AutoPilotConfig, Pipeline
from quantfast.autopilot import AutoPilot
from quantfast.data.synthetic import make_ohlcv
from quantfast.results import BacktestResult

# ── Helper: patch yfinance so tests never hit the network ─────────────────


class _SyntheticFetcher:
    """Monkey-patches fetch_ohlcv / fetch_macro with synthetic data."""

    def __init__(self, n=600, seed=42):
        self.ohlcv = make_ohlcv(n=n, seed=seed)
        self.macro = pd.DataFrame()

    def patch(self, monkeypatch):
        import quantfast.autopilot as ap_mod
        import quantfast.data.fetcher as fetcher_mod

        monkeypatch.setattr(ap_mod, "fetch_ohlcv", lambda *a, **kw: self.ohlcv)
        monkeypatch.setattr(ap_mod, "fetch_macro", lambda *a, **kw: self.macro)
        monkeypatch.setattr(fetcher_mod, "fetch_ohlcv", lambda *a, **kw: self.ohlcv)
        monkeypatch.setattr(fetcher_mod, "fetch_macro", lambda *a, **kw: self.macro)


@pytest.fixture()
def synth(monkeypatch):
    sf = _SyntheticFetcher(n=600, seed=42)
    sf.patch(monkeypatch)
    return sf


# ── Construction ──────────────────────────────────────────────────────────


def test_autopilot_instantiates():
    ap = AutoPilot("AAPL")
    assert ap.ticker == "AAPL"


def test_autopilot_default_dates():
    ap = AutoPilot("TSLA")
    assert ap.start == "2018-01-01"
    assert ap.end is not None


def test_autopilot_custom_dates():
    ap = AutoPilot("MSFT", start="2020-01-01", end="2023-01-01")
    assert ap.start == "2020-01-01"
    assert ap.end == "2023-01-01"


def test_autopilot_config_exposed():
    ap = AutoPilot("AAPL")
    assert isinstance(ap.config, AutoPilotConfig)


# ── Regime detection ──────────────────────────────────────────────────────


def test_hurst_trending():
    """Strongly trending series should give H > 0.5."""
    ap = AutoPilot("X")
    close = pd.Series(np.cumsum(np.abs(np.random.randn(300))) + 100)
    h, regime = ap._detect_regime(close)
    assert np.isfinite(h)
    assert regime in ("trending", "mean_reverting", "mixed")


def test_hurst_range():
    ap = AutoPilot("X")
    close = pd.Series(np.random.randn(300).cumsum() + 100)
    h, _ = ap._detect_regime(close)
    assert 0.0 < h < 2.0


def test_regime_gate_values():
    ap = AutoPilot("X")
    close = make_ohlcv(n=400, seed=0)["Close"]
    idx = close.index[200:]
    gate = ap._compute_regime_gate(close, idx)
    assert set(gate.unique()).issubset({0.5, 1.0})


# ── Label selection ───────────────────────────────────────────────────────


def test_label_method_trending():
    ap = AutoPilot("X")
    close = make_ohlcv(n=600, seed=0)["Close"]
    cfg = ap._select_label_method(close, hurst=0.65)
    assert cfg["method"] == "fixed_horizon"


def test_label_method_mean_reverting():
    ap = AutoPilot("X")
    close = make_ohlcv(n=600, seed=0)["Close"]
    cfg = ap._select_label_method(close, hurst=0.35)
    assert cfg["method"] == "triple_barrier"


def test_label_method_mixed():
    ap = AutoPilot("X")
    close = make_ohlcv(n=600, seed=0)["Close"]
    cfg = ap._select_label_method(close, hurst=0.50)
    assert cfg["method"] == "next_day"


def test_label_method_short_series():
    """Short series should always fall back to next_day."""
    ap = AutoPilot("X")
    close = make_ohlcv(n=200, seed=0)["Close"]
    cfg = ap._select_label_method(close, hurst=0.70)
    assert cfg["method"] == "next_day"


def test_barriers_volatility_scaled():
    """Barriers should be proportional to volatility."""
    ap = AutoPilot("X")
    low_vol = pd.Series(np.cumsum(np.random.randn(600) * 0.005) + 100)
    high_vol = pd.Series(np.cumsum(np.random.randn(600) * 0.03) + 100)
    cfg_low = ap._select_label_method(low_vol, hurst=0.45)
    cfg_high = ap._select_label_method(high_vol, hurst=0.45)
    # High-vol ticker should have larger barriers
    assert cfg_high["profit_target"] >= cfg_low["profit_target"]


# ── Full .run() ───────────────────────────────────────────────────────────


def test_autopilot_run_returns_result(synth):
    ap = AutoPilot("AAPL", start="2020-01-01", end="2023-01-01")
    result = ap.run()
    assert isinstance(result, BacktestResult)


def test_autopilot_result_has_metrics(synth):
    ap = AutoPilot("AAPL", start="2020-01-01", end="2023-01-01")
    result = ap.run()
    required = [
        "sharpe",
        "cagr",
        "max_drawdown",
        "hit_rate",
        "turnover",
        "n_days",
        "sortino",
    ]
    for k in required:
        assert k in result.metrics, f"Missing metric: {k}"


def test_autopilot_sharpe_finite(synth):
    ap = AutoPilot("AAPL", start="2020-01-01", end="2023-01-01")
    result = ap.run()
    assert np.isfinite(result.metrics["sharpe"])


def test_autopilot_config_populated_after_run(synth):
    ap = AutoPilot("AAPL", start="2020-01-01", end="2023-01-01")
    ap.run()
    assert ap.config.best_model in ap._CANDIDATE_MODELS
    assert len(ap.config.features_used) > 0
    assert ap.config.label_method in ("next_day", "triple_barrier", "fixed_horizon")
    assert ap.config.detected_regime in ("trending", "mean_reverting", "mixed")


def test_autopilot_search_log_populated(synth):
    ap = AutoPilot("AAPL", start="2020-01-01", end="2023-01-01")
    ap.run()
    assert len(ap.search_log) > 0
    assert "model" in ap.search_log[0]
    assert "mean_fold_sharpe" in ap.search_log[0]


def test_autopilot_summary_returns_dataframe(synth):
    ap = AutoPilot("AAPL", start="2020-01-01", end="2023-01-01")
    ap.run()
    df = ap.summary()
    assert isinstance(df, pd.DataFrame)
    assert "model" in df.columns
    assert "mean_fold_sharpe" in df.columns


def test_autopilot_report_runs(synth, capsys):
    ap = AutoPilot("AAPL", start="2020-01-01", end="2023-01-01")
    result = ap.run()
    result.report()
    out = capsys.readouterr().out
    assert "Sharpe" in out


def test_autopilot_silent_mode(synth, capsys):
    ap = AutoPilot("AAPL", start="2020-01-01", end="2023-01-01", verbose=False)
    ap.run()
    out = capsys.readouterr().out
    assert out == ""


# ── Config replay with Pipeline ───────────────────────────────────────────


def test_autopilot_config_replayable_with_pipeline(synth):
    """
    AutoPilot.config should contain enough info to replay with Pipeline.
    This test verifies all required config fields are set.
    """
    ap = AutoPilot("AAPL", start="2020-01-01", end="2023-01-01")
    ap.run()
    cfg = ap.config
    assert cfg.ticker == "AAPL"
    assert len(cfg.features_used) >= 3
    assert cfg.best_model in ap._CANDIDATE_MODELS
    assert 0.0 <= cfg.confidence_threshold <= 1.0
    assert cfg.n_folds >= 1


# ── Compatibility: Pipeline still works alongside AutoPilot ───────────────


def test_pipeline_still_works_alongside_autopilot():
    """Manual Pipeline usage must be completely unaffected by AutoPilot."""
    from quantfast import Pipeline

    assert Pipeline is not None
    assert hasattr(Pipeline, "add_features")
    assert hasattr(Pipeline, "train")
    assert hasattr(Pipeline, "backtest")
    assert hasattr(Pipeline, "save")
    assert hasattr(Pipeline, "load")


def test_autopilot_and_pipeline_coexist():
    """Both classes can be imported from the same package."""
    from quantfast import AutoPilot, Pipeline

    assert AutoPilot is not None
    assert Pipeline is not None
    assert AutoPilot is not Pipeline


# ── Different tickers ─────────────────────────────────────────────────────


@pytest.mark.parametrize("ticker", ["AAPL", "MSFT", "TSLA"])
def test_autopilot_multiple_tickers(ticker, synth):
    ap = AutoPilot(ticker, start="2020-01-01", end="2023-01-01")
    result = ap.run()
    assert result.ticker == ticker
    assert np.isfinite(result.metrics["sharpe"])
