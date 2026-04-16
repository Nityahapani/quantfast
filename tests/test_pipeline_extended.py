"""Extended pipeline integration tests."""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from quantfast.backtest.engine import run_backtest
from quantfast.data.synthetic import make_ohlcv
from quantfast.features.registry import build_features
from quantfast.models import get_model
from quantfast.models.ensemble import StackingEnsemble, VotingEnsemble
from quantfast.reporting.metrics import compute_metrics
from quantfast.results import BacktestResult
from quantfast.utils import drop_correlated_features
from quantfast.validation.purged_kfold import purged_kfold_splits
from quantfast.validation.walkforward import walk_forward_splits


def _run(
    ticker="SYNTH",
    n=600,
    feats=None,
    model_name="xgboost",
    n_folds=3,
    mode="long_only",
    signal_type="classification",
    seed=42,
    cv_method="walkforward",
    cost=0.001,
):
    if feats is None:
        feats = ["rsi", "macd", "atr", "volume_zscore", "lagged_returns", "bollinger"]
    ohlcv = make_ohlcv(n=n, seed=seed)
    df = build_features(ohlcv.copy(), feats)
    future_ret = np.log(df["Close"].shift(-1) / df["Close"])
    df["target"] = (future_ret > 0).astype(int) if signal_type == "classification" else future_ret
    fc = [c for c in df.columns if c not in ["Open", "High", "Low", "Close", "Volume", "target"]]
    df.dropna(inplace=True)
    X_full = drop_correlated_features(df[fc], threshold=0.97)
    fc = list(X_full.columns)
    X, y = X_full.values, df["target"].values
    idx = df.index

    if cv_method == "purged":
        splits = purged_kfold_splits(len(X), n_folds=n_folds)
    else:
        splits = walk_forward_splits(len(X), n_folds=n_folds)

    all_signals = pd.Series(np.nan, index=idx)
    fold_metrics = []
    for train_idx, test_idx in splits:
        sc = StandardScaler()
        X_tr = sc.fit_transform(X[train_idx])
        X_te = sc.transform(X[test_idx])
        test_dates = idx[test_idx]
        mdl = get_model(model_name, task=signal_type)
        mdl.fit(pd.DataFrame(X_tr, columns=fc), y[train_idx])
        preds = mdl.predict_proba(pd.DataFrame(X_te, columns=fc))
        all_signals.loc[test_dates] = preds
        fold_ret = run_backtest(
            df["Close"].loc[test_dates], pd.Series(preds, index=test_dates), mode=mode
        )
        fold_metrics.append(compute_metrics(fold_ret))

    signals = all_signals.dropna()
    prices = df["Close"].reindex(signals.index)
    result_df = run_backtest(prices, signals, mode=mode, cost_per_trade=cost)
    metrics = compute_metrics(result_df)
    sc_full = StandardScaler()
    X_s = sc_full.fit_transform(X)
    final_mdl = get_model(model_name, task=signal_type)
    final_mdl.fit(pd.DataFrame(X_s, columns=fc), y)
    return BacktestResult(
        result_df,
        metrics,
        ticker,
        model_name,
        feats,
        fold_metrics,
        final_mdl.get_feature_importance(),
    )


# ── All 9 models ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "model_name",
    [
        "xgboost",
        "lightgbm",
        "random_forest",
        "extra_trees",
        "gradient_boosting",
        "ridge",
        "lasso",
        "elasticnet",
        "logistic",
    ],
)
def test_all_models_full_pipeline(model_name):
    r = _run(model_name=model_name, n=400, n_folds=2)
    assert isinstance(r, BacktestResult)
    assert np.isfinite(r.metrics["sharpe"])


# ── Purged K-Fold integration ────────────────────────────────────────────────


def test_purged_kfold_pipeline():
    r = _run(cv_method="purged", n_folds=4)
    assert np.isfinite(r.metrics["sharpe"])
    assert r.metrics["n_days"] > 0


# ── Extended feature sets ─────────────────────────────────────────────────────


def test_microstructure_features_pipeline():
    feats = ["amihud", "roll_spread", "clv", "volume_clock", "kyle_lambda"]
    r = _run(feats=feats, n=500, n_folds=2)
    assert np.isfinite(r.metrics["sharpe"])


def test_regime_features_pipeline():
    feats = ["vol_regime", "trend_strength", "drawdown_state", "support_resistance"]
    r = _run(feats=feats, n=500, n_folds=2)
    assert np.isfinite(r.metrics["sharpe"])


def test_statistical_features_pipeline():
    feats = ["zscore_of_zscore", "autocorrelation", "hurst", "half_life"]
    r = _run(feats=feats, n=600, n_folds=2)
    assert np.isfinite(r.metrics["sharpe"])


def test_sentiment_features_pipeline():
    feats = [
        "pv_divergence",
        "overnight_gap",
        "momentum_divergence",
        "candle_patterns",
        "efficiency_ratio",
    ]
    r = _run(feats=feats, n=500, n_folds=2)
    assert np.isfinite(r.metrics["sharpe"])


# ── Ensemble pipeline ────────────────────────────────────────────────────────


def test_voting_ensemble_pipeline():
    ohlcv = make_ohlcv(n=500, seed=7)
    df = build_features(ohlcv.copy(), ["rsi", "macd", "atr", "volume_zscore"])
    future_ret = np.log(df["Close"].shift(-1) / df["Close"])
    df["target"] = (future_ret > 0).astype(int)
    fc = [c for c in df.columns if c not in ["Open", "High", "Low", "Close", "Volume", "target"]]
    df.dropna(inplace=True)
    X, y = df[fc].values, df["target"].values

    splits = walk_forward_splits(len(X), n_folds=2)
    all_signals = pd.Series(np.nan, index=df.index)

    for train_idx, test_idx in splits:
        sc = StandardScaler()
        X_tr = sc.fit_transform(X[train_idx])
        X_te = sc.transform(X[test_idx])
        test_dates = df.index[test_idx]
        base = [get_model("xgboost"), get_model("ridge"), get_model("random_forest")]
        ens = VotingEnsemble(base_models=base)
        ens.fit(pd.DataFrame(X_tr, columns=fc), y[train_idx])
        preds = ens.predict_proba(pd.DataFrame(X_te, columns=fc))
        all_signals.loc[test_dates] = preds

    signals = all_signals.dropna()
    prices = df["Close"].reindex(signals.index)
    result_df = run_backtest(prices, signals)
    m = compute_metrics(result_df)
    assert np.isfinite(m["sharpe"])


# ── Risk management in full pipeline ─────────────────────────────────────────


def test_stop_loss_in_pipeline():
    ohlcv = make_ohlcv(n=400, seed=3)
    df = build_features(ohlcv.copy(), ["rsi", "macd"])
    future_ret = np.log(df["Close"].shift(-1) / df["Close"])
    df["target"] = (future_ret > 0).astype(int)
    fc = [c for c in df.columns if c not in ["Open", "High", "Low", "Close", "Volume", "target"]]
    df.dropna(inplace=True)
    signals = pd.Series(np.random.rand(len(df)), index=df.index)
    prices = df["Close"]
    r = run_backtest(prices, signals, stop_loss=0.05, take_profit=0.10)
    m = compute_metrics(r)
    assert np.isfinite(m["sharpe"])


# ── Correlation reduction in pipeline ────────────────────────────────────────


def test_drop_correlated_before_training():
    ohlcv = make_ohlcv(n=500, seed=9)
    df = build_features(ohlcv.copy(), ["rsi", "macd", "bollinger", "atr", "volume_zscore"])
    fc = [c for c in df.columns if c not in ["Open", "High", "Low", "Close", "Volume"]]
    df.dropna(inplace=True)
    X = df[fc]
    X_reduced = drop_correlated_features(X, threshold=0.90)
    assert len(X_reduced.columns) <= len(X.columns)
    assert len(X_reduced.columns) >= 1


# ── Report and result methods ─────────────────────────────────────────────────


def test_result_report_contains_all_sections(capsys):
    r = _run(n_folds=3)
    r.report()
    out = capsys.readouterr().out
    for section in ["Sharpe", "Sortino", "Max Drawdown", "Hit Rate", "Turnover", "Walk-forward"]:
        assert section in out, f"Missing section: {section}"


def test_result_to_dict_returns_metrics():
    r = _run(n_folds=2)
    d = r.to_dict()
    assert isinstance(d, dict)
    assert "sharpe" in d


def test_result_plot_methods_return_figures():
    import matplotlib.pyplot as plt

    r = _run(n_folds=2)
    fig1 = r.plot_equity_curve()
    fig2 = r.plot_drawdown()
    assert fig1 is not None
    assert fig2 is not None
    plt.close("all")
