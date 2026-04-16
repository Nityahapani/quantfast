import numpy as np

from .base import BaseModel


class XGBoostModel(BaseModel):
    def __init__(self, task="classification", **kwargs):
        super().__init__(task)
        import xgboost as xgb

        defaults = dict(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        defaults.update(kwargs)
        if task == "classification":
            self._model = xgb.XGBClassifier(
                use_label_encoder=False, eval_metric="logloss", **defaults
            )
        else:
            self._model = xgb.XGBRegressor(**defaults)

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
        if hasattr(self._model, "feature_importances_"):
            return dict(zip(self.feature_names_ or [], self._model.feature_importances_))
        return {}


class LightGBMModel(BaseModel):
    def __init__(self, task="classification", **kwargs):
        super().__init__(task)
        import lightgbm as lgb

        defaults = dict(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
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


class RandomForestModel(BaseModel):
    def __init__(self, task="classification", **kwargs):
        super().__init__(task)
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        defaults = dict(n_estimators=200, max_depth=6, random_state=42, n_jobs=-1)
        defaults.update(kwargs)
        if task == "classification":
            self._model = RandomForestClassifier(**defaults)
        else:
            self._model = RandomForestRegressor(**defaults)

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
        if hasattr(self._model, "feature_importances_"):
            return dict(zip(self.feature_names_ or [], self._model.feature_importances_))
        return {}


class ExtraTreesModel(BaseModel):
    """Extremely Randomized Trees — faster than RF, often better on noisy data."""

    def __init__(self, task="classification", **kwargs):
        super().__init__(task)
        from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

        defaults = dict(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
        defaults.update(kwargs)
        if task == "classification":
            self._model = ExtraTreesClassifier(**defaults)
        else:
            self._model = ExtraTreesRegressor(**defaults)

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
        if hasattr(self._model, "feature_importances_"):
            return dict(zip(self.feature_names_ or [], self._model.feature_importances_))
        return {}


class GradientBoostingModel(BaseModel):
    """Sklearn GradientBoosting — slower but sometimes more stable than XGB/LGBM."""

    def __init__(self, task="classification", **kwargs):
        super().__init__(task)
        from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

        defaults = dict(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
        defaults.update(kwargs)
        if task == "classification":
            self._model = GradientBoostingClassifier(**defaults)
        else:
            self._model = GradientBoostingRegressor(**defaults)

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
        if hasattr(self._model, "feature_importances_"):
            return dict(zip(self.feature_names_ or [], self._model.feature_importances_))
        return {}
