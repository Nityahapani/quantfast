import numpy as np

from .base import BaseModel


class RidgeModel(BaseModel):
    def __init__(self, task="regression", alpha=1.0, **kwargs):
        super().__init__(task)
        from sklearn.linear_model import Ridge, RidgeClassifier

        if task == "regression":
            self._model = Ridge(alpha=alpha, **kwargs)
        else:
            self._model = RidgeClassifier(alpha=alpha, **kwargs)

    def fit(self, X, y):
        self.feature_names_ = list(X.columns) if hasattr(X, "columns") else None
        self._model.fit(X, y)
        return self

    def predict(self, X):
        return self._model.predict(X)

    def predict_proba(self, X):
        pred = self._model.predict(X)
        if self.task == "classification":
            return (pred > 0).astype(float)
        return pred

    def get_feature_importance(self):
        if hasattr(self._model, "coef_"):
            coef = self._model.coef_
            if coef.ndim > 1:
                coef = coef[0]
            return dict(zip(self.feature_names_ or [], abs(coef)))
        return {}


class LassoModel(BaseModel):
    def __init__(self, task="regression", alpha=0.01, **kwargs):
        super().__init__(task)
        from sklearn.linear_model import Lasso, LogisticRegression

        if task == "regression":
            self._model = Lasso(alpha=alpha, max_iter=5000, **kwargs)
        else:
            self._model = LogisticRegression(C=1 / max(alpha, 1e-6), max_iter=1000, **kwargs)

    def fit(self, X, y):
        self.feature_names_ = list(X.columns) if hasattr(X, "columns") else None
        self._model.fit(X, y)
        return self

    def predict(self, X):
        return self._model.predict(X)

    def predict_proba(self, X):
        if hasattr(self._model, "predict_proba"):
            return self._model.predict_proba(X)[:, 1]
        return self._model.predict(X)

    def get_feature_importance(self):
        if hasattr(self._model, "coef_"):
            coef = self._model.coef_
            if coef.ndim > 1:
                coef = coef[0]
            return dict(zip(self.feature_names_ or [], abs(coef)))
        return {}


class ElasticNetModel(BaseModel):
    """ElasticNet — L1+L2 hybrid, good for feature selection with correlated features."""

    def __init__(self, task="regression", alpha=0.01, l1_ratio=0.5, **kwargs):
        super().__init__(task)
        from sklearn.linear_model import ElasticNet, SGDClassifier

        if task == "regression":
            self._model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=5000, **kwargs)
        else:
            self._model = SGDClassifier(
                loss="log_loss",
                penalty="elasticnet",
                l1_ratio=l1_ratio,
                alpha=alpha,
                max_iter=1000,
                random_state=42,
                **kwargs,
            )

    def fit(self, X, y):
        self.feature_names_ = list(X.columns) if hasattr(X, "columns") else None
        self._model.fit(X, y)
        return self

    def predict(self, X):
        return self._model.predict(X)

    def predict_proba(self, X):
        if hasattr(self._model, "predict_proba"):
            return self._model.predict_proba(X)[:, 1]
        elif hasattr(self._model, "decision_function"):
            df = self._model.decision_function(X)
            return 1 / (1 + np.exp(-df))
        return self._model.predict(X).astype(float)

    def get_feature_importance(self):
        if hasattr(self._model, "coef_"):
            coef = self._model.coef_
            if coef.ndim > 1:
                coef = coef[0]
            return dict(zip(self.feature_names_ or [], abs(coef)))
        return {}


class LogisticModel(BaseModel):
    """Logistic Regression with L2 penalty — solid classification baseline."""

    def __init__(self, task="classification", C=1.0, **kwargs):
        super().__init__(task)
        from sklearn.linear_model import LogisticRegression, Ridge

        if task == "classification":
            self._model = LogisticRegression(C=C, max_iter=1000, solver="lbfgs", **kwargs)
        else:
            self._model = Ridge(alpha=1 / C, **kwargs)

    def fit(self, X, y):
        self.feature_names_ = list(X.columns) if hasattr(X, "columns") else None
        self._model.fit(X, y)
        return self

    def predict(self, X):
        return self._model.predict(X)

    def predict_proba(self, X):
        if hasattr(self._model, "predict_proba"):
            return self._model.predict_proba(X)[:, 1]
        return self._model.predict(X).astype(float)

    def get_feature_importance(self):
        if hasattr(self._model, "coef_"):
            coef = self._model.coef_
            if coef.ndim > 1:
                coef = coef[0]
            return dict(zip(self.feature_names_ or [], abs(coef)))
        return {}
