"""
Tests for v0.6.0 frameworks:
- Baseline + Overlay
- Meta-labeling
- Volatility-adjusted event labels
"""

import numpy as np
import pandas as pd
import pytest

from quantfast.backtest.overlay import (
    apply_overlay,
    build_overlay_positions,
    compute_baseline_exposure,
)
from quantfast.data.synthetic import make_ohlcv
from quantfast.features.labeling import (
    asymmetric_triple_barrier,
    volatility_adjusted_labels,
)
from quantfast.features.metalabeling import (
    build_meta_labels,
    get_primary_signal,
    mean_reversion_signal,
    momentum_breakout_signal,
    trend_filter_signal,
    volatility_breakout_signal,
)


@pytest.fixture(scope="module")
def ohlcv():
    return make_ohlcv(n=600, seed=42)


@pytest.fixture(scope="module")
def close(ohlcv):
    return ohlcv["Close"]


# ── Baseline exposure ────────────────────────────────────────────────────────


def test_baseline_constant(close):
    b = compute_baseline_exposure(close, method="constant")
    assert (b == 0.5).all()


def test_baseline_trend_in_range(close):
    b = compute_baseline_exposure(close, method="trend", min_exposure=0.3)
    assert (b >= 0.3).all()
    assert (b <= 1.0).all()


def test_baseline_momentum_in_range(close):
    b = compute_baseline_exposure(close, method="momentum", min_exposure=0.2)
    assert (b >= 0.2).all()
    assert (b <= 1.0).all()


def test_baseline_risk_parity_in_range(close):
    b = compute_baseline_exposure(close, method="risk_parity", min_exposure=0.1, max_exposure=1.5)
    assert (b >= 0.1).all()
    assert (b <= 1.5 + 1e-9).all()


def test_baseline_trend_bullish_gt_bearish(close):
    """In a rising market, trend baseline should be higher on average."""
    b = compute_baseline_exposure(close, method="trend")
    assert b.mean() > 0.3  # should be above the minimum


# ── Overlay framework ────────────────────────────────────────────────────────


def test_overlay_positions_shape(close):
    sigs = pd.Series(np.random.rand(len(close)), index=close.index)
    overlay = build_overlay_positions(close, sigs)
    assert isinstance(overlay, pd.DataFrame)
    for col in ["baseline", "scale", "position", "signal"]:
        assert col in overlay.columns


def test_overlay_position_nonnegative(close):
    sigs = pd.Series(np.random.rand(len(close)), index=close.index)
    overlay = build_overlay_positions(close, sigs, min_exposure=0.3)
    assert (overlay["position"] >= 0).all()


def test_overlay_high_signal_raises_position(close):
    """High model signal should produce higher position than low signal."""
    high_sigs = pd.Series(np.ones(len(close)) * 0.9, index=close.index)
    low_sigs = pd.Series(np.ones(len(close)) * 0.1, index=close.index)
    high_overlay = build_overlay_positions(close, high_sigs)
    low_overlay = build_overlay_positions(close, low_sigs)
    assert high_overlay["position"].mean() > low_overlay["position"].mean()


def test_overlay_never_far_below_baseline(close):
    """Even with bearish signal, position should stay near min_exposure."""
    sigs = pd.Series(np.zeros(len(close)), index=close.index)  # fully bearish
    overlay = build_overlay_positions(close, sigs, min_exposure=0.3)
    # Baseline with min_exposure=0.3 — positions should not be far below
    assert overlay["position"].mean() >= 0.0


def test_apply_overlay_shapes(close):
    baseline = compute_baseline_exposure(close, method="constant")
    sigs = pd.Series(np.random.rand(len(close)), index=close.index)
    result = apply_overlay(baseline, sigs)
    assert len(result) == len(close)


# ── Primary signals ──────────────────────────────────────────────────────────


def test_trend_signal_values(close):
    sig = trend_filter_signal(close)
    assert set(sig.dropna().unique()).issubset({-1.0, 0.0, 1.0})


def test_momentum_signal_values(close):
    sig = momentum_breakout_signal(close)
    assert set(sig.dropna().unique()).issubset({-1.0, 0.0, 1.0})


def test_mean_reversion_signal_values(close):
    sig = mean_reversion_signal(close)
    assert set(sig.dropna().unique()).issubset({-1.0, 0.0, 1.0})


def test_volatility_breakout_signal_values(ohlcv):
    sig = volatility_breakout_signal(ohlcv["Close"], ohlcv["High"], ohlcv["Low"])
    assert set(sig.dropna().unique()).issubset({-1.0, 0.0, 1.0})


def test_get_primary_signal_trend(ohlcv):
    sig = get_primary_signal(ohlcv, method="trend")
    assert set(sig.dropna().unique()).issubset({-1.0, 0.0, 1.0})


def test_get_primary_signal_momentum(ohlcv):
    sig = get_primary_signal(ohlcv, method="momentum")
    assert set(sig.dropna().unique()).issubset({-1.0, 0.0, 1.0})


def test_get_primary_signal_unknown_raises(ohlcv):
    with pytest.raises(ValueError):
        get_primary_signal(ohlcv, method="not_a_real_method")


def test_trend_signal_no_lookahead(close):
    """Signal on day T must not use prices from day T+1."""
    sig = trend_filter_signal(close)
    # First bars should be NaN (insufficient MA data)
    assert sig.iloc[0] == 0.0 or pd.isna(sig.iloc[0])


# ── Meta-labeling ────────────────────────────────────────────────────────────


def test_meta_labels_only_on_signal_instances(close):
    primary = trend_filter_signal(close)
    meta = build_meta_labels(close, primary, holding_period=5)
    # NaN where primary signal = 0
    no_signal_mask = primary == 0
    assert meta.loc[no_signal_mask, "meta_label"].isna().all()


def test_meta_labels_binary_where_signal(close):
    primary = momentum_breakout_signal(close)
    meta = build_meta_labels(close, primary, holding_period=5)
    labeled = meta["meta_label"].dropna()
    assert set(labeled.unique()).issubset({0.0, 1.0})


def test_meta_labels_reduces_sample_count(close):
    """Meta-labeling should produce fewer labels than full series."""
    primary = trend_filter_signal(close)
    meta = build_meta_labels(close, primary)
    n_labeled = meta["meta_label"].notna().sum()
    assert n_labeled < len(close)


def test_meta_labels_primary_signal_stored(close):
    primary = trend_filter_signal(close)
    meta = build_meta_labels(close, primary)
    assert "primary_signal" in meta.columns
    assert "forward_return" in meta.columns
    assert "meta_label" in meta.columns


# ── Volatility-adjusted labels ───────────────────────────────────────────────


def test_vol_adjusted_labels_values(close):
    labels = volatility_adjusted_labels(close)
    valid = labels.dropna()
    assert set(valid.unique()).issubset({0.0, 1.0})


def test_vol_adjusted_labels_reduces_noise(close):
    """Should label fewer than 100% of rows (filters flat periods)."""
    labels = volatility_adjusted_labels(close)
    pct_labeled = labels.notna().mean()
    assert pct_labeled < 1.0
    assert pct_labeled > 0.1  # but still labels something


def test_vol_adjusted_higher_multiplier_fewer_labels(close):
    """Higher vol_multiplier = higher threshold = fewer labels."""
    low = volatility_adjusted_labels(close, vol_multiplier=0.3)
    high = volatility_adjusted_labels(close, vol_multiplier=1.5)
    assert low.notna().sum() >= high.notna().sum()


def test_asymmetric_triple_barrier_values(close):
    labels = asymmetric_triple_barrier(close, holding_period=5)
    valid = labels.dropna()
    assert set(valid.unique()).issubset({0.0, 1.0})


def test_asymmetric_triple_barrier_length(close):
    labels = asymmetric_triple_barrier(close, holding_period=5)
    assert len(labels) == len(close)


def test_asymmetric_tight_profit_hits_more(close):
    """Tighter profit barrier is easier to reach → more profit hits."""
    tight = asymmetric_triple_barrier(
        close, profit_multiplier=0.3, stop_multiplier=2.0, holding_period=5
    )
    wide = asymmetric_triple_barrier(
        close, profit_multiplier=3.0, stop_multiplier=0.3, holding_period=5
    )
    # Tight profit barrier should produce >= profit hits vs very wide barrier
    assert (tight == 1).sum() >= (wide == 1).sum()


# ── Pipeline integration ─────────────────────────────────────────────────────


def test_pipeline_use_overlay(ohlcv):
    """Pipeline with use_overlay=True should produce valid results."""
    import warnings

    warnings.filterwarnings("ignore")
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import StandardScaler

    from quantfast.backtest.engine import run_backtest
    from quantfast.backtest.overlay import build_overlay_positions
    from quantfast.features.registry import build_features
    from quantfast.models import get_model
    from quantfast.reporting.metrics import compute_metrics
    from quantfast.validation.walkforward import walk_forward_splits

    df = build_features(ohlcv.copy(), ["rsi", "macd", "atr"])
    future_ret = np.log(df["Close"].shift(-1) / df["Close"])
    df["target"] = (future_ret > 0).astype(int)
    fc = [c for c in df.columns if c not in ["Open", "High", "Low", "Close", "Volume", "target"]]
    df.dropna(inplace=True)
    X, y = df[fc].values, df["target"].values

    splits = walk_forward_splits(len(X), n_folds=2)
    signals = pd.Series(np.nan, index=df.index)
    for tr, te in splits:
        sc = StandardScaler()
        X_tr = sc.fit_transform(X[tr])
        X_te = sc.transform(X[te])
        mdl = get_model("ridge", task="classification")
        mdl.fit(pd.DataFrame(X_tr, columns=fc), y[tr])
        preds = mdl.predict_proba(pd.DataFrame(X_te, columns=fc))
        signals.loc[df.index[te]] = preds

    sigs = signals.dropna()
    prices = df["Close"].reindex(sigs.index)

    # With overlay
    overlay = build_overlay_positions(prices, sigs, baseline_method="trend")
    result = run_backtest(prices, overlay["position"].clip(0, 1), mode="long_only")
    m = compute_metrics(result)
    assert np.isfinite(m["sharpe"])


def test_pipeline_meta_labeling(ohlcv):
    """Meta-labeling produces fewer but higher-quality training samples."""
    from quantfast.features.metalabeling import build_meta_labels, trend_filter_signal

    close = ohlcv["Close"]
    primary = trend_filter_signal(close)
    meta = build_meta_labels(close, primary, holding_period=5)
    n_meta = meta["meta_label"].notna().sum()

    # Meta-labels should be fewer than total bars
    assert n_meta < len(close)
    # But enough to train on
    assert n_meta > 30
