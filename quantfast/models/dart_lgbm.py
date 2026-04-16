"""
LightGBM with DART booster — dropout regularisation for gradient boosting.
Drops trees during training (like neural net dropout), significantly reduces
overfitting on financial time series.
"""

import numpy as np

from .base import BaseModel


class DARTLightGBMModel(BaseModel):
    """LightGBM DART booster with drop regularisation."""

    def __init__(self, task="classification", drop_rate=0.1, **kwargs):
        super().__init__(task)
        import lightgbm as lgb

        defaults = dict(
            boosting_type="dart",
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            drop_rate=drop_rate,
            skip_drop=0.5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        defaults.update(kwargs)

        if task == "classification":
            self._model = lgb.LGBMClassifier(**defaults)
        else:
            self._model = lgb.LGBMRegressor(**defaults)

    def fit(self, X, y):
        self.feature_names_ = list(X.columns) if hasattr(X, "columns") else None
        # DART does not support early stopping — train for fixed iterations
        self._model.fit(X, y)
        return self

    def predict(self, X):
        return self._model.predict(X)

    def predict_proba(self, X):
        if self.task == "classification":
            return self._model.predict_proba(X)[:, 1]
        return self._model.predict(X)

    def get_feature_importance(self):
        if hasattr(self._model, "feature_importances_"):
            return dict(zip(self.feature_names_ or [], self._model.feature_importances_))
        return {}
