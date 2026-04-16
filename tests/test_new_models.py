"""Tests for new models: CatBoost, DART, Constrained XGB, Regime-Conditional, Online."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from quantfast.models import MODEL_REGISTRY, get_model
from quantfast.models.catboost_model import CatBoostModel
from quantfast.models.constrained_xgb import (
    ConstrainedXGBoostModel,
    build_interaction_constraints,
    build_monotone_constraints,
)
from quantfast.models.dart_lgbm import DARTLightGBMModel
from quantfast.models.online_model import OnlineLearningModel
from quantfast.models.regime_conditional import RegimeConditionalModel


@pytest.fixture(scope="module")
def clf_data():
    np.random.seed(42)
    X, y = make_classification(n_samples=400, n_features=15, random_state=42)
    cols = [f"f{i}" for i in range(15)]
    X_df = pd.DataFrame(X, columns=cols)
    return X_df[:300], pd.Series(y[:300]), X_df[300:], pd.Series(y[300:])


# ── CatBoost ──────────────────────────────────────────────────────────────


def test_catboost_fit_predict(clf_data):
    X_tr, y_tr, X_te, _ = clf_data
    mdl = CatBoostModel(task="classification")
    mdl.fit(X_tr, y_tr)
    preds = mdl.predict(X_te)
    assert len(preds) == len(X_te)
    assert set(np.unique(preds)).issubset({0, 1})


def test_catboost_predict_proba_range(clf_data):
    X_tr, y_tr, X_te, _ = clf_data
    mdl = CatBoostModel(task="classification")
    mdl.fit(X_tr, y_tr)
    proba = mdl.predict_proba(X_te)
    assert (proba >= 0).all() and (proba <= 1).all()


def test_catboost_feature_importance(clf_data):
    X_tr, y_tr, _, _ = clf_data
    mdl = CatBoostModel(task="classification")
    mdl.fit(X_tr, y_tr)
    imp = mdl.get_feature_importance()
    assert isinstance(imp, dict)
    assert len(imp) > 0


def test_catboost_in_registry():
    assert "catboost" in MODEL_REGISTRY


# ── DART LightGBM ─────────────────────────────────────────────────────────


def test_dart_fit_predict(clf_data):
    X_tr, y_tr, X_te, _ = clf_data
    mdl = DARTLightGBMModel(task="classification")
    mdl.fit(X_tr, y_tr)
    proba = mdl.predict_proba(X_te)
    assert len(proba) == len(X_te)
    assert (proba >= 0).all() and (proba <= 1).all()


def test_dart_in_registry():
    assert "dart_lightgbm" in MODEL_REGISTRY


# ── Constrained XGBoost ───────────────────────────────────────────────────


def test_constrained_xgb_fit_predict(clf_data):
    X_tr, y_tr, X_te, _ = clf_data
    mdl = ConstrainedXGBoostModel(task="classification")
    mdl.fit(X_tr, y_tr)
    proba = mdl.predict_proba(X_te)
    assert len(proba) == len(X_te)


def test_monotone_constraints_built():
    features = ["rsi_14", "ret_lag_1", "realized_vol_21", "in_drawdown", "gap"]
    mc = build_monotone_constraints(features)
    assert mc["rsi_14"] == 1
    assert mc["ret_lag_1"] == 1
    assert mc["realized_vol_21"] == -1
    assert mc["in_drawdown"] == -1


def test_interaction_constraints_built():
    features = ["rsi_14", "macd", "realized_vol_5", "volume_zscore", "gap"]
    ic = build_interaction_constraints(features)
    assert isinstance(ic, list)


def test_constrained_xgb_in_registry():
    assert "constrained_xgboost" in MODEL_REGISTRY


# ── Online Learning ───────────────────────────────────────────────────────


def test_online_model_fit_predict(clf_data):
    X_tr, y_tr, X_te, _ = clf_data
    mdl = OnlineLearningModel(task="classification", base_model="adaptive_random_forest")
    mdl.fit(X_tr, y_tr)
    proba = mdl.predict_proba(X_te)
    assert len(proba) == len(X_te)
    assert np.isfinite(proba).all()


def test_online_model_hoeffding_tree(clf_data):
    X_tr, y_tr, X_te, _ = clf_data
    mdl = OnlineLearningModel(task="classification", base_model="hoeffding_tree")
    mdl.fit(X_tr, y_tr)
    proba = mdl.predict_proba(X_te)
    assert len(proba) == len(X_te)


def test_online_model_in_registry():
    assert "online_adaptive_rf" in MODEL_REGISTRY


# ── Regime-Conditional Model ──────────────────────────────────────────────


def test_regime_conditional_fit_predict():
    np.random.seed(0)
    n = 300
    cols = ["rsi_14", "vol_regime", "macd", "gap", "ret_lag_1"]
    X = pd.DataFrame(np.random.randn(n, 5), columns=cols)
    X["vol_regime"] = (np.random.rand(n) > 0.5).astype(float)
    y = pd.Series((X["rsi_14"] > 0).astype(int))

    mdl = RegimeConditionalModel(task="classification")
    mdl.fit(X[:200], y[:200])
    proba = mdl.predict_proba(X[200:])
    assert len(proba) == 100
    assert np.isfinite(proba).all()


def test_regime_conditional_feature_importance():
    np.random.seed(0)
    n = 200
    cols = ["rsi_14", "vol_regime", "macd", "gap", "ret_lag_1"]
    X = pd.DataFrame(np.random.randn(n, 5), columns=cols)
    X["vol_regime"] = (np.random.rand(n) > 0.5).astype(float)
    y = pd.Series((X["rsi_14"] > 0).astype(int))
    mdl = RegimeConditionalModel(task="classification")
    mdl.fit(X, y)
    imp = mdl.get_feature_importance()
    assert isinstance(imp, dict)


def test_regime_conditional_in_registry():
    assert "regime_conditional" in MODEL_REGISTRY


# ── All registry models quick smoke test ─────────────────────────────────


@pytest.mark.parametrize("name", list(MODEL_REGISTRY.keys()))
def test_all_models_fit_and_predict(name, clf_data):
    X_tr, y_tr, X_te, _ = clf_data
    mdl = get_model(name, task="classification")
    mdl.fit(X_tr, y_tr)
    proba = mdl.predict_proba(X_te)
    assert len(proba) == len(X_te)
    assert np.isfinite(proba).all()
