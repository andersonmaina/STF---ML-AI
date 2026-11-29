"""
Model Registry and Factory.
Instantiates registered models from ModelConfig.
"""

from typing import Any, Dict, Type
from core.config import ModelConfig
from core.models.base import BaseModel
from core.models.baseline import RandomForestModel, LogisticRegressionModel, RidgeRegressionModel
from core.models.indicator_predictor import IndicatorPredictor
from core.models.advanced import XGBoostModel, LightGBMModel, MLPModel, PluginModelLoader


class ModelRegistry:
    """Factory and registry for models."""

    def __init__(self, plugins_dir: str = "plugins/models"):
        self.plugin_loader = PluginModelLoader(plugins_dir)
        self._registry: Dict[str, Type[BaseModel]] = {
            "random_forest": RandomForestModel,
            "logistic_regression": LogisticRegressionModel,
            "ridge": RidgeRegressionModel,
            "xgboost": XGBoostModel,
            "lightgbm": LightGBMModel,
            "mlp": MLPModel,
            "indicator_rule": IndicatorPredictor,
        }
        self.reload_plugins()

    def register(self, model_type: str, model_cls: Type[BaseModel]) -> None:
        self._registry[model_type.lower()] = model_cls

    def reload_plugins(self) -> None:
        custom_models = self.plugin_loader.discover_and_load()
        for name, cls in custom_models.items():
            self._registry[name.lower()] = cls

    def create(self, config: ModelConfig) -> BaseModel:
        t = config.model_type.lower()
        if t not in self._registry:
            self.reload_plugins()
        if t not in self._registry:
            raise ValueError(f"Unknown model type '{t}'. Available: {list(self._registry.keys())}")
        cls = self._registry[t]
        return cls(**config.params)


model_registry = ModelRegistry()
