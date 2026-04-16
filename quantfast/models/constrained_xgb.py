"""
XGBoost with monotone constraints and interaction constraints.

Monotone constraints enforce domain knowledge:
- RSI: higher RSI = more bullish (positive constraint)
- Realized vol: higher vol = more bearish (negative constraint)
- Lagged returns: positive 1-day lag = positive signal

Interaction constraints prevent nonsensical cross-group splits:
- Momentum features only interact with momentum features
- Volatility features only interact with volatility features
"""

import numpy as np

from .base import BaseModel

# Feature groups for interaction constraints
MOMENTUM_FEATURES = {
    "rsi_14",
    "macd",
    "macd_hist",
    "macd_signal",
    "roc_10",
    "adx",
    "stoch_k",
    "stoch_d",
    "ret_lag_1",
    "ret_lag_2",
    "ret_lag_3",
    "ret_lag_5",
    "ret_lag_10",
    "ret_lag_21",
    "momentum_divergence",
}
VOLATILITY_FEATURES = {
    "atr_14",
    "bb_width",
    "bb_pct",
    "realized_vol_5",
    "realized_vol_10",
    "realized_vol_21",
    "parkinson_vol_21",
    "vol_regime",
    "high_vol_regime",
}
VOLUME_FEATURES = {
    "volume_zscore",
    "obv",
    "vwap_dev",
    "vpt",
    "amihud_21",
    "volume_clock",
    "kyle_lambda_21",
}


def build_monotone_constraints(feature_names):
    """
    Return a dict of {feature_name: constraint} where:
     1 = monotone increasing (higher value = more bullish)
    -1 = monotone decreasing (higher value = more bearish)
     0 = no constraint
    """
    constraints = {}
    for f in feature_names:
        if "rsi" in f:
            constraints[f] = 1  # higher RSI = more bullish
        elif "ret_lag" in f:
            constraints[f] = 1  # positive recent returns = continue up
        elif "realized_vol" in f or "atr" in f:
            constraints[f] = -1  # high vol = bearish
        elif "in_drawdown" in f:
            constraints[f] = -1  # in drawdown = bearish
        elif "zscore" in f or "zscore_20" in f:
            constraints[f] = 0  # mean reversion — no clear direction
        else:
            constraints[f] = 0
    return constraints


def build_interaction_constraints(feature_names):
    """
    Group features so only features in the same group can interact.
    Returns list of lists (XGBoost interaction_constraints format).
    """
    momentum_idx = []
    volatility_idx = []
    volume_idx = []
    other_idx = []

    for i, f in enumerate(feature_names):
        if any(mf in f for mf in MOMENTUM_FEATURES):
            momentum_idx.append(i)
        elif any(vf in f for vf in VOLATILITY_FEATURES):
            volatility_idx.append(i)
        elif any(volf in f for volf in VOLUME_FEATURES):
            volume_idx.append(i)
        else:
            other_idx.append(i)

    groups = []
    for grp in [momentum_idx, volatility_idx, volume_idx, other_idx]:
        if len(grp) > 1:
            groups.append(grp)
        elif grp:
            other_idx.extend(grp)

    # Merge small groups into other
    if other_idx:
        # Remove duplicates from merges
        other_idx = list(set(other_idx))
        groups_final = [g for g in groups if g != other_idx]
        if other_idx:
            groups_final.append(other_idx)
        return groups_final

    return [g for g in groups if g]


class ConstrainedXGBoostModel(BaseModel):
    """XGBoost with monotone and interaction constraints."""

    def __init__(
        self,
        task="classification",
        use_monotone=True,
        use_interaction=True,
        **kwargs,
    ):
        super().__init__(task)
        self.use_monotone = use_monotone
        self.use_interaction = use_interaction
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
        self._base_params = defaults
        self._task = task

    def fit(self, X, y):
        import xgboost as xgb

        self.feature_names_ = list(X.columns) if hasattr(X, "columns") else None
        params = dict(self._base_params)

        if self.use_monotone and self.feature_names_:
            mc = build_monotone_constraints(self.feature_names_)
            params["monotone_constraints"] = tuple(mc.get(f, 0) for f in self.feature_names_)

        if self.use_interaction and self.feature_names_:
            ic = build_interaction_constraints(self.feature_names_)
            if ic:
                # XGBoost expects list of lists of feature *names* (not indices)
                # for the newer API; use names directly
                name_groups = [[self.feature_names_[i] for i in grp] for grp in ic if grp]
                if name_groups:
                    params["interaction_constraints"] = name_groups

        if self._task == "classification":
            self._model = xgb.XGBClassifier(
                use_label_encoder=False, eval_metric="logloss", **params
            )
        else:
            self._model = xgb.XGBRegressor(**params)

        self._model.fit(X, y)
        return self

    def predict(self, X):
        return self._model.predict(X)

    def predict_proba(self, X):
        if self._task == "classification":
            return self._model.predict_proba(X)[:, 1]
        return self._model.predict(X)

    def get_feature_importance(self):
        if hasattr(self._model, "feature_importances_"):
            return dict(zip(self.feature_names_ or [], self._model.feature_importances_))
        return {}
