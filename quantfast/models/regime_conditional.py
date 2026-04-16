"""
Regime-Conditional Model — trains separate models for bull and bear regimes,
blends signals by current regime probability.

This directly fixes the fold-decay problem: the model trained on 2019-2021
bull market stops working in 2022 bear market because it was one unified model.
With regime conditioning, the bear-market model learns separately and takes
over when regime switches.
"""

import numpy as np
import pandas as pd

from .base import BaseModel


class RegimeConditionalModel(BaseModel):
    """
    Trains a bull-regime model and a bear-regime model separately.
    At prediction time, blends their signals by current regime probability.

    Regime is determined by the 200-day MA: price > MA200 = bull, else bear.
    """

    def __init__(
        self,
        task="classification",
        bull_model="xgboost",
        bear_model="ridge",
        blend_mode="soft",  # "soft" = weighted blend, "hard" = winner takes all
    ):
        super().__init__(task)
        self.bull_model_name = bull_model
        self.bear_model_name = bear_model
        self.blend_mode = blend_mode
        self._bull_model = None
        self._bear_model = None
        self._regime_col = None

    def fit(self, X, y):
        from .linear import RidgeModel
        from .tree import LightGBMModel, RandomForestModel, XGBoostModel

        model_map = {
            "xgboost": XGBoostModel,
            "lightgbm": LightGBMModel,
            "random_forest": RandomForestModel,
            "ridge": RidgeModel,
        }

        self.feature_names_ = list(X.columns) if hasattr(X, "columns") else None

        # Detect regime column
        regime_cols = [
            c
            for c in (self.feature_names_ or [])
            if "regime" in c.lower() or "high_vol" in c.lower()
        ]
        self._regime_col = regime_cols[0] if regime_cols else None

        X_arr = X.values if hasattr(X, "values") else np.array(X)
        y_arr = np.array(y)

        # Split by regime
        if self._regime_col and self.feature_names_:
            regime_idx = self.feature_names_.index(self._regime_col)
            bull_mask = X_arr[:, regime_idx] >= 0.5
        else:
            # Fallback: use first half as bull, second half as bear
            bull_mask = np.zeros(len(X_arr), dtype=bool)
            bull_mask[: len(X_arr) // 2] = True

        bull_idx = np.where(bull_mask)[0]
        bear_idx = np.where(~bull_mask)[0]

        MIN_REGIME_SAMPLES = 100
        bull_cls = model_map.get(self.bull_model_name, XGBoostModel)
        bear_cls = model_map.get(self.bear_model_name, RidgeModel)

        X_df = pd.DataFrame(X_arr, columns=self.feature_names_)

        if len(bull_idx) >= MIN_REGIME_SAMPLES:
            self._bull_model = bull_cls(task=self.task)
            self._bull_model.fit(X_df.iloc[bull_idx], y_arr[bull_idx])

        if len(bear_idx) >= MIN_REGIME_SAMPLES:
            self._bear_model = bear_cls(task=self.task)
            self._bear_model.fit(X_df.iloc[bear_idx], y_arr[bear_idx])

        # If one regime has too few samples, train on all data
        if self._bull_model is None:
            self._bull_model = bull_cls(task=self.task)
            self._bull_model.fit(X_df, y_arr)

        if self._bear_model is None:
            self._bear_model = bear_cls(task=self.task)
            self._bear_model.fit(X_df, y_arr)

        return self

    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba > 0.5).astype(int)

    def predict_proba(self, X):
        X_arr = X.values if hasattr(X, "values") else np.array(X)
        X_df = pd.DataFrame(X_arr, columns=self.feature_names_)

        bull_proba = self._bull_model.predict_proba(X_df)
        bear_proba = self._bear_model.predict_proba(X_df)

        # Compute regime weight from regime column
        if self._regime_col and self._regime_col in X_df.columns:
            regime_prob = X_df[self._regime_col].values.clip(0, 1)
        else:
            regime_prob = np.full(len(X_df), 0.5)

        if self.blend_mode == "hard":
            # Hard switch: use bull model when regime > 0.5, else bear
            return np.where(regime_prob >= 0.5, bull_proba, bear_proba)
        else:
            # Soft blend: weighted average by regime probability
            return regime_prob * bull_proba + (1 - regime_prob) * bear_proba

    def get_feature_importance(self):
        bull_imp = self._bull_model.get_feature_importance() if self._bull_model else {}
        bear_imp = self._bear_model.get_feature_importance() if self._bear_model else {}
        all_keys = set(bull_imp) | set(bear_imp)
        return {k: (bull_imp.get(k, 0) + bear_imp.get(k, 0)) / 2 for k in all_keys}
