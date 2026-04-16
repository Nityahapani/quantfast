from abc import ABC, abstractmethod

import numpy as np


class BaseModel(ABC):
    def __init__(self, task="classification"):
        self.task = task  # "classification" or "regression"
        self._model = None
        self.feature_names_ = None

    @abstractmethod
    def fit(self, X, y):
        pass

    @abstractmethod
    def predict(self, X):
        pass

    def predict_proba(self, X):
        raise NotImplementedError

    def get_feature_importance(self):
        return None
