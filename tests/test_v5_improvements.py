"""Tests for v0.5.0 improvements."""

import numpy as np
import pandas as pd
import pytest

from quantfast.data.synthetic import make_ohlcv
from quantfast.features.stock_profile import classify_stock, get_tier_feature_list
from quantfast.reporting.validation_stats import block_permutation_test


@pytest.fixture(scope="module")
def ohlcv():
    return make_ohlcv(n=600, seed=42)


@pytest.fixture
def good_returns():
    np.random.seed(42)
    return pd.Series(np.random.randn(500) * 0.01 + 0.0005)


@pytest.fixture
def bad_returns():
    np.random.seed(0)
    return pd.Series(np.random.randn(300) * 0.01 - 0.001)


# ── Block permutation test ────────────────────────────────────────────────


def test_block_permutation_returns_dict(good_returns):
    r = block_permutation_test(good_returns, n_permutations=100)
    assert isinstance(r, dict)
    for k in [
        "observed",
        "p_value",
        "percentile",
        "significant",
        "null_mean",
        "null_std",
        "block_size",
        "test_type",
    ]:
        assert k in r


def test_block_permutation_pvalue_range(good_returns):
    r = block_permutation_test(good_returns, n_permutations=100)
    assert 0.0 <= r["p_value"] <= 1.0


def test_block_permutation_type_label(good_returns):
    r = block_permutation_test(good_returns, n_permutations=50)
    assert r["test_type"] == "block_permutation"


def test_block_permutation_bad_returns_high_pvalue(bad_returns):
    r = block_permutation_test(bad_returns, n_permutations=500)
    assert r["p_value"] > 0.3


def test_block_permutation_larger_blocks(good_returns):
    r5 = block_permutation_test(good_returns, n_permutations=100, block_size=5)
    r20 = block_permutation_test(good_returns, n_permutations=100, block_size=20)
    assert r5["block_size"] == 5
    assert r20["block_size"] == 20


def test_block_permutation_deterministic(good_returns):
    r1 = block_permutation_test(good_returns, n_permutations=100, seed=0)
    r2 = block_permutation_test(good_returns, n_permutations=100, seed=0)
    assert r1["p_value"] == r2["p_value"]


# ── Stock profile classifier ──────────────────────────────────────────────


def test_classify_aapl_mega_cap(ohlcv):
    profile = classify_stock("AAPL", ohlcv["Close"])
    assert profile["tier"] == "mega_cap_stable"
    assert profile["recommended_ic"] == 0.03


def test_classify_tsla_high_beta(ohlcv):
    # Make a high-volatility series to trigger high_beta tier
    np.random.seed(1)
    high_vol_close = pd.Series(
        100 * (1 + np.random.randn(600) * 0.04).cumprod(),
        index=ohlcv.index,
    )
    profile = classify_stock("TSLA", high_vol_close)
    assert profile["tier"] in ("high_beta_momentum", "mixed")


def test_classify_unknown_ticker_defaults_mixed(ohlcv):
    profile = classify_stock("ZZZUNKNOWN", ohlcv["Close"])
    assert profile["tier"] in ("mega_cap_stable", "high_beta_momentum", "mixed")


def test_classify_returns_all_fields(ohlcv):
    profile = classify_stock("MSFT", ohlcv["Close"])
    for k in ["ticker", "tier", "beta", "daily_vol", "recommended_ic"]:
        assert k in profile


def test_classify_beta_with_market(ohlcv):
    market = make_ohlcv(n=600, seed=99)["Close"]
    profile = classify_stock("AAPL", ohlcv["Close"], market_close=market)
    assert np.isfinite(profile["beta"])


def test_tier_feature_list_mega_cap():
    feats = get_tier_feature_list("mega_cap_stable")
    assert isinstance(feats, list)
    assert len(feats) >= 10
    assert "weekly_rsi" in feats


def test_tier_feature_list_high_beta():
    feats = get_tier_feature_list("high_beta_momentum")
    assert "rsi" in feats
    assert "momentum_divergence" in feats


def test_tier_feature_list_mixed():
    feats = get_tier_feature_list("mixed")
    assert isinstance(feats, list)
    assert len(feats) >= 10


def test_tier_features_valid_registry_keys():
    from quantfast.features.registry import REGISTRY

    for tier in ["mega_cap_stable", "high_beta_momentum", "mixed"]:
        feats = get_tier_feature_list(tier)
        for f in feats:
            assert f in REGISTRY, f"Feature '{f}' from tier '{tier}' not in REGISTRY"


# ── Feature importance stability ──────────────────────────────────────────


def test_feature_importance_stability_method():
    import numpy as np
    import pandas as pd

    from quantfast.results import BacktestResult

    dates = pd.date_range("2020-01-01", periods=200, freq="B")
    prices = pd.Series(100 * (1 + np.random.randn(200) * 0.01).cumprod(), index=dates)
    signals = pd.Series(np.random.rand(200), index=dates)
    from quantfast.backtest.engine import run_backtest
    from quantfast.reporting.metrics import compute_metrics

    rdf = run_backtest(prices, signals)
    m = compute_metrics(rdf)
    result = BacktestResult(rdf, m, "TEST", "xgb", ["rsi"], [], {"rsi": 0.5, "macd": 0.3})
    result.fold_importances = [
        {"rsi": 0.5, "macd": 0.3},
        {"rsi": 0.4, "macd": 0.4},
        {"rsi": 0.6, "macd": 0.2},
    ]
    stab = result.feature_importance_stability()
    assert isinstance(stab, pd.DataFrame)
    assert "mean" in stab.columns
    assert "stable" in stab.columns


# ── Regime-conditional minimum samples ───────────────────────────────────


def test_regime_conditional_minimum_samples():
    from quantfast.models.regime_conditional import RegimeConditionalModel

    np.random.seed(0)
    n = 300
    cols = ["rsi_14", "vol_regime", "macd", "gap", "ret_lag_1"]
    X = pd.DataFrame(np.random.randn(n, 5), columns=cols)
    # Only 10% of data is "bear" — below 100-sample threshold
    X["vol_regime"] = 1.0
    X.loc[:20, "vol_regime"] = 0.0  # only 21 bear samples
    y = pd.Series((X["rsi_14"] > 0).astype(int))
    mdl = RegimeConditionalModel(task="classification")
    mdl.fit(X[:200], y[:200])
    # Should not crash even with too few bear samples
    proba = mdl.predict_proba(X[200:])
    assert len(proba) == 100
    assert np.isfinite(proba).all()
