"""
Advanced Model Architectures and Plugin Model Loader.
Supports:
- XGBoostModel (Gradient Boosted Decision Trees)
- LightGBMModel (Fast LightGBM Classifier)
- MLPModel (Multi-Layer Perceptron Neural Network)
- PluginModelLoader (hot-reloads user models from plugins/models/)
"""

import importlib.util
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Type
import numpy as np
import pandas as pd

from core.logging import log_bus, LogLevel
from core.models.base import BaseModel, ModelMetrics

# Optional imports with clean fallbacks
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False

try:
    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    SKLEARN_NN_AVAILABLE = True
except ImportError:
    SKLEARN_NN_AVAILABLE = False


class XGBoostModel(BaseModel):
    """XGBoost Gradient Boosting Classifier."""

    def __init__(self, n_estimators: int = 100, max_depth: int = 4, learning_rate: float = 0.05, random_state: int = 42, **kwargs):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.kwargs = kwargs
        self.feature_names: List[str] = []
        self._model = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "XGBoostModel":
        self.feature_names = list(X_train.columns)
        # Shift targets from [-1, 0, 1] to [0, 1, 2] for standard multiclass or binary
        y_raw = y_train.values
        unique_labels = np.unique(y_raw)
        self._label_map = {orig: i for i, orig in enumerate(unique_labels)}
        self._inv_label_map = {i: orig for orig, i in self._label_map.items()}
        y_mapped = np.array([self._label_map[y] for y in y_raw])

        if XGB_AVAILABLE:
            self._model = xgb.XGBClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                random_state=self.random_state,
                eval_metric="mlogloss" if len(unique_labels) > 2 else "logloss",
                **self.kwargs,
            )
            self._model.fit(X_train.values, y_mapped)
        else:
            # Fallback to Random Forest or heuristic if xgboost not installed
            from core.models.baseline import RandomForestModel
            self._fallback = RandomForestModel(n_estimators=self.n_estimators, max_depth=self.max_depth)
            self._fallback.fit(X_train, y_train)

        log_bus.log("model", f"XGBoost fitted on {len(X_train)} samples with {len(self.feature_names)} features")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0, dtype=int)
        if XGB_AVAILABLE and self._model is not None:
            preds_mapped = self._model.predict(X.values)
            return np.array([self._inv_label_map.get(p, p) for p in preds_mapped])
        elif hasattr(self, "_fallback"):
            return self._fallback.predict(X)
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if len(X) == 0:
            return np.zeros((0, 2), dtype=float)
        if XGB_AVAILABLE and self._model is not None:
            return self._model.predict_proba(X.values)
        elif hasattr(self, "_fallback"):
            return self._fallback.predict_proba(X)
        return np.full((len(X), 2), 0.5)

    def get_feature_importance(self) -> Dict[str, float]:
        if XGB_AVAILABLE and self._model is not None:
            imp = self._model.feature_importances_
            total = np.sum(imp) or 1.0
            return {name: float(val / total) for name, val in zip(self.feature_names, imp)}
        elif hasattr(self, "_fallback"):
            return self._fallback.get_feature_importance()
        return {name: 1.0 / len(self.feature_names) for name in self.feature_names}

    def save(self, file_path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump(self, f)

    def load(self, file_path: str) -> "XGBoostModel":
        with open(file_path, "rb") as f:
            loaded = pickle.load(f)
        self.__dict__.update(loaded.__dict__)
        return self


class LightGBMModel(BaseModel):
    """LightGBM Classifier."""

    def __init__(self, n_estimators: int = 100, max_depth: int = 4, learning_rate: float = 0.05, random_state: int = 42, **kwargs):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.kwargs = kwargs
        self.feature_names: List[str] = []
        self._model = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "LightGBMModel":
        self.feature_names = list(X_train.columns)
        y_raw = y_train.values

        if LGB_AVAILABLE:
            self._model = lgb.LGBMClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                random_state=self.random_state,
                verbose=-1,
                **self.kwargs,
            )
            self._model.fit(X_train.values, y_raw)
        else:
            from core.models.baseline import RandomForestModel
            self._fallback = RandomForestModel(n_estimators=self.n_estimators, max_depth=self.max_depth)
            self._fallback.fit(X_train, y_train)

        log_bus.log("model", f"LightGBM fitted on {len(X_train)} samples")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0, dtype=int)
        if LGB_AVAILABLE and self._model is not None:
            return self._model.predict(X.values)
        elif hasattr(self, "_fallback"):
            return self._fallback.predict(X)
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if len(X) == 0:
            return np.zeros((0, 2), dtype=float)
        if LGB_AVAILABLE and self._model is not None:
            return self._model.predict_proba(X.values)
        elif hasattr(self, "_fallback"):
            return self._fallback.predict_proba(X)
        return np.full((len(X), 2), 0.5)

    def get_feature_importance(self) -> Dict[str, float]:
        if LGB_AVAILABLE and self._model is not None:
            imp = self._model.feature_importances_
            total = np.sum(imp) or 1.0
            return {name: float(val / total) for name, val in zip(self.feature_names, imp)}
        elif hasattr(self, "_fallback"):
            return self._fallback.get_feature_importance()
        return {name: 1.0 / len(self.feature_names) for name in self.feature_names}

    def save(self, file_path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump(self, f)

    def load(self, file_path: str) -> "LightGBMModel":
        with open(file_path, "rb") as f:
            loaded = pickle.load(f)
        self.__dict__.update(loaded.__dict__)
        return self


class MLPModel(BaseModel):
    """Multi-Layer Perceptron (Neural Network) Classifier."""

    def __init__(self, hidden_layer_sizes: tuple = (64, 32), max_iter: int = 200, alpha: float = 0.001, random_state: int = 42, **kwargs):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.max_iter = max_iter
        self.alpha = alpha
        self.random_state = random_state
        self.kwargs = kwargs
        self.feature_names: List[str] = []
        self._model = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "MLPModel":
        self.feature_names = list(X_train.columns)
        if SKLEARN_NN_AVAILABLE:
            self._model = MLPClassifier(
                hidden_layer_sizes=self.hidden_layer_sizes,
                max_iter=self.max_iter,
                alpha=self.alpha,
                random_state=self.random_state,
                early_stopping=True,
                **self.kwargs,
            )
            self._model.fit(X_train.values, y_train.values)
        else:
            from core.models.baseline import LogisticRegressionModel
            self._fallback = LogisticRegressionModel()
            self._fallback.fit(X_train, y_train)

        log_bus.log("model", f"MLP Neural Net fitted with layers {self.hidden_layer_sizes}")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0, dtype=int)
        if SKLEARN_NN_AVAILABLE and self._model is not None:
            return self._model.predict(X.values)
        elif hasattr(self, "_fallback"):
            return self._fallback.predict(X)
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if len(X) == 0:
            return np.zeros((0, 2), dtype=float)
        if SKLEARN_NN_AVAILABLE and self._model is not None:
            return self._model.predict_proba(X.values)
        elif hasattr(self, "_fallback"):
            return self._fallback.predict_proba(X)
        return np.full((len(X), 2), 0.5)

    def get_feature_importance(self) -> Dict[str, float]:
        if SKLEARN_NN_AVAILABLE and self._model is not None and hasattr(self._model, "coefs_"):
            # Estimate importance via sum of absolute input weights
            input_weights = np.sum(np.abs(self._model.coefs_[0]), axis=1)
            total = np.sum(input_weights) or 1.0
            return {name: float(val / total) for name, val in zip(self.feature_names, input_weights)}
        return {name: 1.0 / len(self.feature_names) for name in self.feature_names}

    def save(self, file_path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump(self, f)

    def load(self, file_path: str) -> "MLPModel":
        with open(file_path, "rb") as f:
            loaded = pickle.load(f)
        self.__dict__.update(loaded.__dict__)
        return self


class PluginModelLoader:
    """Hot-reloads custom models from plugins/models/."""

    def __init__(self, plugins_dir: str = "plugins/models"):
        self.plugins_dir = Path(plugins_dir)
        self.plugins_dir.mkdir(parents=True, exist_ok=True)

    def discover_and_load(self) -> Dict[str, Type[BaseModel]]:
        loaded = {}
        for py_file in self.plugins_dir.glob("*.py"):
            if py_file.name.startswith("__"):
                continue
            try:
                spec = importlib.util.spec_from_file_location(py_file.stem, str(py_file))
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    # Search for subclass of BaseModel
                    for attr in dir(mod):
                        cls = getattr(mod, attr)
                        if isinstance(cls, type) and issubclass(cls, BaseModel) and cls is not BaseModel:
                            loaded[py_file.stem] = cls
                            log_bus.log("plugin_models", f"Loaded custom model plugin: {cls.__name__} from {py_file.name}")
            except Exception as e:
                log_bus.log("plugin_models", f"Failed loading model plugin {py_file.name}: {e}", LogLevel.ERROR)

        return loaded
