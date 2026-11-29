"""
Model Registry and Factory.
Instantiates registered models from ModelConfig.
"""

from typing import Any, Dict, Type
from core.config import ModelConfig
from core.models.base import BaseModel
from core.models.baseline import RandomForestModel, LogisticRegressionModel, RidgeRegressionModel
from core.models.indicator_predictor import IndicatorPredictor


class ModelRegistry:
    """Factory and registry for models."""

    def __init__(self):
        self._registry: Dict[str, Type[BaseModel]] = {
            "random_forest": RandomForestModel,
            "logistic_regression": LogisticRegressionModel,
            "ridge": RidgeRegressionModel,
            "indicator_rule": IndicatorPredictor,
        }

    def register(self, model_type: str, model_cls: Type[BaseModel]) -> None:
        self._registry[model_type.lower()] = model_cls

    def create(self, config: ModelConfig) -> BaseModel:
        t = config.model_type.lower()
        if t not in self._registry:
            raise ValueError(f"Unknown model type '{t}'. Available: {list(self._registry.keys())}")
        cls = self._registry[t]
        return cls(**config.params)


model_registry = ModelRegistry()
