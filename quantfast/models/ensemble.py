"""
Ensemble models: Stacking, Voting, and dynamic weighting by fold Sharpe.
"""

import copy

import numpy as np
import pandas as pd

from .base import BaseModel


class VotingEnsemble(BaseModel):
    """
    Soft voting ensemble: averages predict_proba across multiple base models.
    """

    def __init__(self, base_models: list, task: str = "classification", weights=None):
        super().__init__(task)
        self.base_models = base_models
        self.weights = weights

    def fit(self, X, y):
        self.feature_names_ = list(X.columns) if hasattr(X, "columns") else None
        for mdl in self.base_models:
            mdl.fit(X, y)
        return self

    def predict(self, X):
        proba = self.predict_proba(X)
        if self.task == "classification":
            return (proba > 0.5).astype(int)
        return proba

    def predict_proba(self, X):
        probas = np.array([m.predict_proba(X) for m in self.base_models])
        if self.weights is not None:
            w = np.array(self.weights, dtype=float)
            w = w / w.sum()
            return np.average(probas, axis=0, weights=w)
        return probas.mean(axis=0)

    def get_feature_importance(self):
        all_imp = [
            m.get_feature_importance() for m in self.base_models if m.get_feature_importance()
        ]
        if not all_imp:
            return {}
        keys = set().union(*[d.keys() for d in all_imp])
        return {k: np.mean([d.get(k, 0) for d in all_imp]) for k in keys}


class StackingEnsemble(BaseModel):
    """
    Two-level stacking: base models feed into a meta learner.
    Uses out-of-fold predictions to prevent leakage.
    """

    def __init__(
        self,
        base_models: list,
        meta_model=None,
        task: str = "classification",
        cv_folds: int = 3,
    ):
        super().__init__(task)
        self.base_models = base_models
        self.cv_folds = cv_folds
        if meta_model is None:
            from .linear import RidgeModel

            self.meta_model = RidgeModel(task=task)
        else:
            self.meta_model = meta_model

    def fit(self, X, y):
        from ..validation.walkforward import walk_forward_splits

        self.feature_names_ = list(X.columns) if hasattr(X, "columns") else None
        X_arr = X.values if hasattr(X, "values") else np.array(X)
        y_arr = np.array(y)
        n = len(X_arr)

        oof = np.zeros((n, len(self.base_models)))
        splits = walk_forward_splits(n, n_folds=self.cv_folds, min_train_size=0.4)

        for fold_train, fold_test in splits:
            X_tr = pd.DataFrame(X_arr[fold_train], columns=self.feature_names_)
            X_te = pd.DataFrame(X_arr[fold_test], columns=self.feature_names_)
            for j, mdl in enumerate(self.base_models):
                mdl_copy = copy.deepcopy(mdl)
                mdl_copy.fit(X_tr, y_arr[fold_train])
                oof[fold_test, j] = mdl_copy.predict_proba(X_te)

        meta_X = pd.DataFrame(oof, columns=[f"base_{i}" for i in range(len(self.base_models))])
        self.meta_model.fit(meta_X, y_arr)

        X_full = pd.DataFrame(X_arr, columns=self.feature_names_)
        for mdl in self.base_models:
            mdl.fit(X_full, y_arr)

        return self

    def predict(self, X):
        proba = self.predict_proba(X)
        if self.task == "classification":
            return (proba > 0.5).astype(int)
        return proba

    def predict_proba(self, X):
        X_arr = X.values if hasattr(X, "values") else np.array(X)
        meta_X = pd.DataFrame(
            np.column_stack(
                [
                    m.predict_proba(pd.DataFrame(X_arr, columns=self.feature_names_))
                    for m in self.base_models
                ]
            ),
            columns=[f"base_{i}" for i in range(len(self.base_models))],
        )
        return self.meta_model.predict_proba(meta_X)

    def get_feature_importance(self):
        all_imp = [
            m.get_feature_importance() for m in self.base_models if m.get_feature_importance()
        ]
        if not all_imp:
            return {}
        keys = set().union(*[d.keys() for d in all_imp])
        return {k: np.mean([d.get(k, 0) for d in all_imp]) for k in keys}


class SharpeWeightedEnsemble(BaseModel):
    """
    Weights each base model by its rolling OOS Sharpe.
    High-performing models get more weight dynamically.
    """

    def __init__(
        self,
        base_models: list,
        model_names: list,
        task: str = "classification",
    ):
        super().__init__(task)
        self.base_models = base_models
        self.model_names = model_names
        self.weights_ = None

    def fit(self, X, y):
        self.feature_names_ = list(X.columns) if hasattr(X, "columns") else None
        for mdl in self.base_models:
            mdl.fit(X, y)
        self.weights_ = np.ones(len(self.base_models)) / len(self.base_models)
        return self

    def set_weights(self, sharpe_scores: list):
        """Set weights from fold Sharpe scores; negative → near-zero weight."""
        w = np.maximum(np.array(sharpe_scores, dtype=float), 0.01)
        self.weights_ = w / w.sum()

    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba > 0.5).astype(int) if self.task == "classification" else proba

    def predict_proba(self, X):
        probas = np.array([m.predict_proba(X) for m in self.base_models])
        return np.average(probas, axis=0, weights=self.weights_)

    def get_feature_importance(self):
        all_imp = [
            m.get_feature_importance() for m in self.base_models if m.get_feature_importance()
        ]
        if not all_imp:
            return {}
        keys = set().union(*[d.keys() for d in all_imp])
        return {
            k: float(np.average([d.get(k, 0) for d in all_imp], weights=self.weights_))
            for k in keys
        }
