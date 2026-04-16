"""Model registry — all available models."""

from .catboost_model import CatBoostModel
from .constrained_xgb import ConstrainedXGBoostModel
from .dart_lgbm import DARTLightGBMModel
from .ensemble import SharpeWeightedEnsemble, StackingEnsemble, VotingEnsemble
from .linear import ElasticNetModel, LassoModel, LogisticModel, RidgeModel
from .online_model import OnlineLearningModel
from .regime_conditional import RegimeConditionalModel
from .tree import (
    ExtraTreesModel,
    GradientBoostingModel,
    LightGBMModel,
    RandomForestModel,
    XGBoostModel,
)

MODEL_REGISTRY = {
    "xgboost": XGBoostModel,
    "lightgbm": LightGBMModel,
    "random_forest": RandomForestModel,
    "extra_trees": ExtraTreesModel,
    "gradient_boosting": GradientBoostingModel,
    "catboost": CatBoostModel,
    "dart_lightgbm": DARTLightGBMModel,
    "constrained_xgboost": ConstrainedXGBoostModel,
    "ridge": RidgeModel,
    "lasso": LassoModel,
    "elasticnet": ElasticNetModel,
    "logistic": LogisticModel,
    "regime_conditional": RegimeConditionalModel,
    "online_adaptive_rf": lambda task="classification", **kw: OnlineLearningModel(
        task=task, base_model="adaptive_random_forest"
    ),
}


def get_model(name, task="classification", **kwargs):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from: {list(MODEL_REGISTRY.keys())}")
    entry = MODEL_REGISTRY[name]
    if callable(entry) and not isinstance(entry, type):
        return entry(task=task, **kwargs)
    return entry(task=task, **kwargs)
