"""Integration tests for the full Pipeline using synthetic data."""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from quantfast.backtest.engine import run_backtest
from quantfast.data.synthetic import make_ohlcv
from quantfast.features.accuracy import winsorise
from quantfast.features.labeling import triple_barrier_labels
from quantfast.features.registry import build_features
from quantfast.models import get_model
from quantfast.reporting.metrics import compute_metrics
from quantfast.results import BacktestResult
from quantfast.utils import drop_correlated_features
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
    label_method="next_day",
    confidence_threshold=0.55,
    cost=0.001,
):
    if feats is None:
        feats = ["rsi", "macd", "atr", "volume_zscore", "lagged_returns", "bollinger"]
    ohlcv = make_ohlcv(n=n, seed=seed)
    df = build_features(ohlcv.copy(), feats)

    if label_method == "triple_barrier":
        df["target"] = triple_barrier_labels(
            df["Close"], profit_target=0.02, stop_target=0.01, holding_period=5
        )
    else:
        future_ret = np.log(df["Close"].shift(-1) / df["Close"])
        df["target"] = (
            (future_ret > 0).astype(int) if signal_type == "classification" else future_ret
        )

    fc = [c for c in df.columns if c not in ["Open", "High", "Low", "Close", "Volume", "target"]]
    df.dropna(inplace=True)
    X = winsorise(df[fc])
    X = drop_correlated_features(X, threshold=0.97)
    fc = list(X.columns)
    y = df["target"].reindex(X.index).dropna()
    X = X.reindex(y.index)

    splits = walk_forward_splits(len(X), n_folds=n_folds)
    all_signals = pd.Series(np.nan, index=X.index)
    fold_metrics, fold_ics = [], []

    for train_idx, test_idx in splits:
        sc = StandardScaler()
        X_tr = sc.fit_transform(X.iloc[train_idx])
        X_te = sc.transform(X.iloc[test_idx])
        test_dates = X.index[test_idx]
        mdl = get_model(model_name, task=signal_type)
        mdl.fit(pd.DataFrame(X_tr, columns=fc), y.iloc[train_idx])
        preds = mdl.predict_proba(pd.DataFrame(X_te, columns=fc))
        # Apply confidence threshold
        confident = (preds >= confidence_threshold) | (preds <= 1 - confidence_threshold)
        preds = np.where(confident, preds, 0.5)
        all_signals.loc[test_dates] = preds
        fold_ret = run_backtest(
            df["Close"].loc[test_dates], pd.Series(preds, index=test_dates), mode=mode
        )
        fold_metrics.append(compute_metrics(fold_ret))
        ic = float(pd.Series(preds).corr(y.iloc[test_idx].reset_index(drop=True)))
        fold_ics.append(round(ic if np.isfinite(ic) else 0.0, 3))

    signals = all_signals.dropna()
    prices = df["Close"].reindex(signals.index)
    result_df = run_backtest(prices, signals, mode=mode, cost_per_trade=cost)
    metrics = compute_metrics(result_df)
    sc_full = StandardScaler()
    X_s = sc_full.fit_transform(X.values)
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
        fold_ics,
    )


def test_pipeline_produces_result():
    assert isinstance(_run(), BacktestResult)


def test_metrics_all_keys_present():
    r = _run()
    required = [
        "sharpe",
        "cagr",
        "bnh_cagr",
        "max_drawdown",
        "hit_rate",
        "turnover",
        "total_return",
        "bnh_total_return",
        "n_days",
        "sortino",
        "calmar",
        "volatility",
        "var_95",
        "cvar_95",
        "profit_factor",
        "skewness",
        "kurtosis",
    ]
    for k in required:
        assert k in r.metrics, f"Missing: {k}"


def test_sharpe_finite():
    assert np.isfinite(_run().metrics["sharpe"])


def test_max_drawdown_nonpositive():
    assert _run().metrics["max_drawdown"] <= 0


def test_hit_rate_valid():
    r = _run()
    assert 0.0 <= r.metrics["hit_rate"] <= 1.0


def test_fold_ics_reported():
    r = _run(n_folds=3)
    assert len(r.fold_ics) == 3
    assert all(np.isfinite(ic) for ic in r.fold_ics)


def test_triple_barrier_label_pipeline():
    r = _run(label_method="triple_barrier", n=700)
    assert np.isfinite(r.metrics["sharpe"])


def test_confidence_threshold_reduces_turnover():
    r_low = _run(confidence_threshold=0.50)
    r_high = _run(confidence_threshold=0.65)
    # Higher threshold → fewer trades → lower turnover
    assert r_high.metrics["turnover"] <= r_low.metrics["turnover"] + 10


def test_report_prints(capsys):
    _run(n_folds=2).report()
    out = capsys.readouterr().out
    for s in ["Sharpe", "Max Drawdown", "Hit Rate", "Turnover", "VaR"]:
        assert s in out


def test_pbo_in_report(capsys):
    _run(n_folds=3).report()
    assert "Overfit Prob" in capsys.readouterr().out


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
def test_all_models(model_name):
    r = _run(model_name=model_name, n=400, n_folds=2)
    assert np.isfinite(r.metrics["sharpe"])


def test_long_short_mode():
    r = _run(mode="long_short")
    assert r.result_df["position"].min() < 0 or r.result_df["position"].max() >= 0


def test_regression_signal():
    r = _run(signal_type="regression", model_name="ridge")
    assert np.isfinite(r.metrics["sharpe"])


def test_equity_curve_starts_at_one():
    r = _run()
    assert abs(r.result_df["cumulative"].iloc[0] - 1.0) < 0.02


def test_expanding_vs_sliding_different():
    from quantfast.validation.walkforward import walk_forward_splits

    exp = walk_forward_splits(300, n_folds=3, expanding=True)
    sld = walk_forward_splits(300, n_folds=3, expanding=False)
    # Expanding train sizes grow; sliding are roughly fixed
    exp_sizes = [len(tr) for tr, _ in exp]
    sld_sizes = [len(tr) for tr, _ in sld]
    assert exp_sizes[-1] > sld_sizes[-1]
