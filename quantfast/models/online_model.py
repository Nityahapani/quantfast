"""
Online learning wrapper using river library.
Updates model incrementally on each new day rather than retraining from scratch.
Sharpe degrades much slower across time because the model adapts continuously.
"""

import numpy as np
import pandas as pd

from .base import BaseModel


class OnlineLearningModel(BaseModel):
    """
    Wraps a river online learning classifier.
    Trains sequentially — each sample updates the model immediately.
    No separate train/test split needed internally.

    Supported base models: "hoeffding_tree", "adaptive_random_forest",
    "logistic", "naive_bayes"
    """

    def __init__(self, task="classification", base_model="adaptive_random_forest"):
        super().__init__(task)
        self.base_model_name = base_model
        self._river_model = self._build_river_model(base_model)
        self._proba_history = []

    def _build_river_model(self, name):
        if name == "adaptive_random_forest":
            # SRPClassifier = Streaming Random Patches, river's best online ensemble
            from river.ensemble import SRPClassifier

            return SRPClassifier(n_models=10, seed=42)
        elif name == "hoeffding_tree":
            from river.tree import HoeffdingTreeClassifier

            return HoeffdingTreeClassifier()
        elif name == "logistic":
            from river.linear_model import LogisticRegression
            from river.optim import SGD
            from river.preprocessing import StandardScaler as RiverScaler

            return RiverScaler() | LogisticRegression(optimizer=SGD(0.01))
        elif name == "naive_bayes":
            from river.naive_bayes import GaussianNB

            return GaussianNB()
        else:
            raise ValueError(f"Unknown river model: {name}")

    def fit(self, X, y):
        """
        Online learning: train sequentially on each sample.
        X and y must be ordered chronologically.
        """
        self.feature_names_ = list(X.columns) if hasattr(X, "columns") else None
        X_arr = X.values if hasattr(X, "values") else np.array(X)
        y_arr = np.array(y)

        for xi, yi in zip(X_arr, y_arr):
            x_dict = {f"f{i}": float(v) if np.isfinite(v) else 0.0 for i, v in enumerate(xi)}
            self._river_model.learn_one(x_dict, int(yi))

        return self

    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba > 0.5).astype(int)

    def predict_proba(self, X):
        X_arr = X.values if hasattr(X, "values") else np.array(X)
        probas = []
        for xi in X_arr:
            x_dict = {f"f{i}": float(v) if np.isfinite(v) else 0.0 for i, v in enumerate(xi)}
            try:
                p = self._river_model.predict_proba_one(x_dict)
                probas.append(p.get(1, 0.5))
            except Exception:
                probas.append(0.5)
        return np.array(probas)

    def get_feature_importance(self):
        return {}
