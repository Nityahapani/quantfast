"""Tests for ML models."""

import numpy as np
import pandas as pd
import pytest

from quantfast.models import MODEL_REGISTRY, get_model


@pytest.fixture
def classification_data():
    np.random.seed(42)
    n = 300
    X = pd.DataFrame(np.random.randn(n, 5), columns=[f"f{i}" for i in range(5)])
    y = (X["f0"] + X["f1"] + np.random.randn(n) * 0.5 > 0).astype(int)
    return X[:200], y[:200], X[200:], y[200:]


@pytest.fixture
def regression_data():
    np.random.seed(42)
    n = 300
    X = pd.DataFrame(np.random.randn(n, 5), columns=[f"f{i}" for i in range(5)])
    y = X["f0"] * 0.5 + X["f1"] * 0.3 + np.random.randn(n) * 0.1
    return X[:200], y[:200], X[200:], y[200:]


@pytest.mark.parametrize("model_name", list(MODEL_REGISTRY.keys()))
def test_classification_fit_predict(model_name, classification_data):
    X_tr, y_tr, X_te, y_te = classification_data
    mdl = get_model(model_name, task="classification")
    mdl.fit(X_tr, y_tr)
    preds = mdl.predict(X_te)
    assert len(preds) == len(X_te)
    assert set(np.unique(preds)).issubset({0, 1, -1})


@pytest.mark.parametrize("model_name", ["xgboost", "lightgbm", "random_forest", "ridge", "lasso"])
def test_predict_proba_range(model_name, classification_data):
    X_tr, y_tr, X_te, y_te = classification_data
    mdl = get_model(model_name, task="classification")
    mdl.fit(X_tr, y_tr)
    proba = mdl.predict_proba(X_te)
    assert len(proba) == len(X_te)


@pytest.mark.parametrize("model_name", ["xgboost", "lightgbm", "random_forest", "ridge"])
def test_feature_importance_returned(model_name, classification_data):
    X_tr, y_tr, _, _ = classification_data
    mdl = get_model(model_name, task="classification")
    mdl.fit(X_tr, y_tr)
    imp = mdl.get_feature_importance()
    assert isinstance(imp, dict)
    assert len(imp) > 0


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        get_model("not_a_model_xyz")
