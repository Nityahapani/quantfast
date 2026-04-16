"""
CatBoost model — ordered boosting designed for time-series data.
Prevents overfitting by training on permuted subsets, mimicking
walk-forward validation internally.
"""

import numpy as np

from .base import BaseModel


class CatBoostModel(BaseModel):
    """
    CatBoost with ordered boosting — specifically designed to prevent
    target leakage on time-ordered data. Handles NaN natively.
    """

    def __init__(self, task="classification", **kwargs):
        super().__init__(task)
        from catboost import CatBoostClassifier, CatBoostRegressor

        defaults = dict(
            iterations=300,
            depth=4,
            learning_rate=0.05,
            l2_leaf_reg=3.0,
            boosting_type="Ordered",  # key: prevents overfitting on time series
            eval_metric="Accuracy" if task == "classification" else "RMSE",
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
        )
        defaults.update(kwargs)

        if task == "classification":
            self._model = CatBoostClassifier(**defaults)
        else:
            self._model = CatBoostRegressor(**defaults)

    def fit(self, X, y):
        self.feature_names_ = list(X.columns) if hasattr(X, "columns") else None
        self._model.fit(X, y)
        return self

    def predict(self, X):
        return self._model.predict(X)

    def predict_proba(self, X):
        if self.task == "classification":
            return self._model.predict_proba(X)[:, 1]
        return self._model.predict(X)

    def get_feature_importance(self):
        try:
            imp = self._model.get_feature_importance()
            names = self.feature_names_ or [f"f{i}" for i in range(len(imp))]
            return dict(zip(names, imp / imp.sum()))
        except Exception:
            return {}
