"""Extended model tests — new models, ensembles, regression mode."""

import numpy as np
import pandas as pd
import pytest

from quantfast.models import MODEL_REGISTRY, get_model
from quantfast.models.ensemble import SharpeWeightedEnsemble, StackingEnsemble, VotingEnsemble


@pytest.fixture(scope="module")
def clf_data():
    np.random.seed(0)
    n = 400
    X = pd.DataFrame(np.random.randn(n, 10), columns=[f"f{i}" for i in range(10)])
    y = (X["f0"] + X["f1"] * 0.5 + np.random.randn(n) * 0.3 > 0).astype(int)
    return X[:300], y[:300], X[300:], y[300:]


@pytest.fixture(scope="module")
def reg_data():
    np.random.seed(1)
    n = 400
    X = pd.DataFrame(np.random.randn(n, 10), columns=[f"f{i}" for i in range(10)])
    y = X["f0"] * 0.5 + X["f1"] * 0.3 + np.random.randn(n) * 0.1
    return X[:300], y[:300], X[300:], y[300:]


# ── All registry models — classification ─────────────────────────────────────


@pytest.mark.parametrize("name", list(MODEL_REGISTRY.keys()))
def test_all_models_classification_fit_predict(name, clf_data):
    X_tr, y_tr, X_te, y_te = clf_data
    mdl = get_model(name, task="classification")
    mdl.fit(X_tr, y_tr)
    preds = mdl.predict(X_te)
    assert len(preds) == len(X_te)


@pytest.mark.parametrize("name", list(MODEL_REGISTRY.keys()))
def test_all_models_predict_proba_length(name, clf_data):
    X_tr, y_tr, X_te, _ = clf_data
    mdl = get_model(name, task="classification")
    mdl.fit(X_tr, y_tr)
    proba = mdl.predict_proba(X_te)
    assert len(proba) == len(X_te)


@pytest.mark.parametrize("name", list(MODEL_REGISTRY.keys()))
def test_all_models_feature_importance_dict(name, clf_data):
    X_tr, y_tr, _, _ = clf_data
    mdl = get_model(name, task="classification")
    mdl.fit(X_tr, y_tr)
    imp = mdl.get_feature_importance()
    assert isinstance(imp, dict)


# ── Regression mode ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "name",
    ["xgboost", "lightgbm", "random_forest", "extra_trees", "gradient_boosting", "ridge", "lasso"],
)
def test_regression_fit_predict(name, reg_data):
    X_tr, y_tr, X_te, _ = reg_data
    mdl = get_model(name, task="regression")
    mdl.fit(X_tr, y_tr)
    preds = mdl.predict(X_te)
    assert len(preds) == len(X_te)
    assert np.isfinite(preds).all()


# ── New models specific tests ─────────────────────────────────────────────────


def test_extra_trees_higher_variance_than_rf(clf_data):
    """ExtraTrees uses more randomness so different predictions from RF."""
    X_tr, y_tr, X_te, _ = clf_data
    rf = get_model("random_forest", task="classification")
    et = get_model("extra_trees", task="classification")
    rf.fit(X_tr, y_tr)
    et.fit(X_tr, y_tr)
    # They should produce different probability outputs
    rf_proba = rf.predict_proba(X_te)
    et_proba = et.predict_proba(X_te)
    assert not np.allclose(rf_proba, et_proba, atol=1e-3)


def test_gradient_boosting_predict_binary(clf_data):
    X_tr, y_tr, X_te, _ = clf_data
    mdl = get_model("gradient_boosting", task="classification")
    mdl.fit(X_tr, y_tr)
    preds = mdl.predict(X_te)
    assert set(np.unique(preds)).issubset({0, 1})


def test_elasticnet_regression(reg_data):
    X_tr, y_tr, X_te, _ = reg_data
    mdl = get_model("elasticnet", task="regression")
    mdl.fit(X_tr, y_tr)
    preds = mdl.predict(X_te)
    assert len(preds) == len(X_te)


def test_logistic_proba_0_to_1(clf_data):
    X_tr, y_tr, X_te, _ = clf_data
    mdl = get_model("logistic", task="classification")
    mdl.fit(X_tr, y_tr)
    proba = mdl.predict_proba(X_te)
    assert (proba >= 0).all() and (proba <= 1).all()


# ── Ensemble tests ───────────────────────────────────────────────────────────


def test_voting_ensemble_fit_predict(clf_data):
    X_tr, y_tr, X_te, _ = clf_data
    base = [get_model("xgboost"), get_model("ridge"), get_model("random_forest")]
    ens = VotingEnsemble(base_models=base)
    ens.fit(X_tr, y_tr)
    preds = ens.predict(X_te)
    assert len(preds) == len(X_te)


def test_voting_ensemble_weighted(clf_data):
    X_tr, y_tr, X_te, _ = clf_data
    base = [get_model("xgboost"), get_model("ridge")]
    ens = VotingEnsemble(base_models=base, weights=[0.7, 0.3])
    ens.fit(X_tr, y_tr)
    proba = ens.predict_proba(X_te)
    assert len(proba) == len(X_te)


def test_stacking_ensemble_fit_predict(clf_data):
    X_tr, y_tr, X_te, _ = clf_data
    base = [get_model("xgboost"), get_model("ridge")]
    ens = StackingEnsemble(base_models=base, cv_folds=2)
    ens.fit(X_tr, y_tr)
    preds = ens.predict(X_te)
    assert len(preds) == len(X_te)


def test_sharpe_weighted_ensemble(clf_data):
    X_tr, y_tr, X_te, _ = clf_data
    base = [get_model("xgboost"), get_model("lightgbm"), get_model("ridge")]
    ens = SharpeWeightedEnsemble(base_models=base, model_names=["xgb", "lgbm", "ridge"])
    ens.fit(X_tr, y_tr)
    ens.set_weights([1.2, 0.8, -0.2])  # negative sharpe → near-zero weight
    proba = ens.predict_proba(X_te)
    assert len(proba) == len(X_te)
    assert np.isfinite(proba).all()


def test_ensemble_feature_importance_returns_dict(clf_data):
    X_tr, y_tr, _, _ = clf_data
    base = [get_model("xgboost"), get_model("random_forest")]
    ens = VotingEnsemble(base_models=base)
    ens.fit(X_tr, y_tr)
    imp = ens.get_feature_importance()
    assert isinstance(imp, dict)
    assert len(imp) > 0


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        get_model("not_a_real_model_xyz")
