"""
Baseline Models:
- RandomForestModel (using sklearn or lightweight tree ensemble)
- LogisticRegressionModel
- RidgeRegressionModel
"""

import os
import pickle
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from core.models.base import BaseModel, ModelMetrics
from core.logging import log_bus, LogLevel

# Try scikit-learn import
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class RandomForestModel(BaseModel):
    """Random Forest Classifier with feature importances."""

    def __init__(self, n_estimators: int = 100, max_depth: int = 5, random_state: int = 42, **kwargs):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.kwargs = kwargs
        self.feature_names: List[str] = []
        self._model = None
        self._classes = np.array([-1, 0, 1])

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "RandomForestModel":
        self.feature_names = list(X_train.columns)
        y_vals = y_train.values

        if SKLEARN_AVAILABLE:
            self._model = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=self.random_state,
                **self.kwargs,
            )
            self._model.fit(X_train.values, y_vals)
            self._classes = self._model.classes_
        else:
            # Simple fallback weights if sklearn not installed
            log_bus.log("model", "sklearn not found, using heuristic weights fallback", LogLevel.WARNING)
            self._weights = np.ones(len(self.feature_names)) / len(self.feature_names)

        log_bus.log("model", f"Random Forest fitted on {len(X_train)} samples with {len(self.feature_names)} features")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0, dtype=int)
        if SKLEARN_AVAILABLE and self._model is not None:
            return self._model.predict(X.values)
        # Fallback simple threshold
        raw = np.dot(X.values, self._weights)
        return np.where(raw > 0, 1, -1)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if len(X) == 0:
            return np.zeros((0, 2), dtype=float)
        if SKLEARN_AVAILABLE and self._model is not None:
            return self._model.predict_proba(X.values)
        p = 1 / (1 + np.exp(-np.dot(X.values, self._weights)))
        return np.column_stack([1 - p, p])

    def get_feature_importance(self) -> Dict[str, float]:
        if SKLEARN_AVAILABLE and self._model is not None:
            importances = self._model.feature_importances_
            return {name: float(imp) for name, imp in zip(self.feature_names, importances)}
        return {name: 1.0 / len(self.feature_names) for name in self.feature_names}

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> ModelMetrics:
        preds = self.predict(X_test)
        y_true = y_test.values

        acc = float(np.mean(preds == y_true))
        cm = []
        if SKLEARN_AVAILABLE:
            try:
                cm = confusion_matrix(y_true, preds).tolist()
                prec = float(precision_score(y_true, preds, average="weighted", zero_division=0))
                rec = float(recall_score(y_true, preds, average="weighted", zero_division=0))
                f1 = float(f1_score(y_true, preds, average="weighted", zero_division=0))
            except Exception:
                prec, rec, f1 = acc, acc, acc
        else:
            prec, rec, f1 = acc, acc, acc

        return ModelMetrics(
            accuracy=round(acc, 4),
            precision=round(prec, 4),
            recall=round(rec, 4),
            f1_score=round(f1, 4),
            confusion_matrix=cm,
            feature_importance=self.get_feature_importance(),
        )

    def save(self, file_path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump(self, f)

    def load(self, file_path: str) -> "RandomForestModel":
        with open(file_path, "rb") as f:
            loaded = pickle.load(f)
        self.__dict__.update(loaded.__dict__)
        return self


class LogisticRegressionModel(BaseModel):
    """Logistic Regression Baseline."""

    def __init__(self, C: float = 1.0, random_state: int = 42, **kwargs):
        self.C = C
        self.random_state = random_state
        self.kwargs = kwargs
        self.feature_names: List[str] = []
        self._model = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "LogisticRegressionModel":
        self.feature_names = list(X_train.columns)
        if SKLEARN_AVAILABLE:
            self._model = LogisticRegression(C=self.C, random_state=self.random_state, max_iter=1000, **self.kwargs)
            self._model.fit(X_train.values, y_train.values)
        log_bus.log("model", f"Logistic Regression fitted on {len(X_train)} samples")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0, dtype=int)
        if SKLEARN_AVAILABLE and self._model is not None:
            return self._model.predict(X.values)
        return np.ones(len(X), dtype=int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if len(X) == 0:
            return np.zeros((0, 2), dtype=float)
        if SKLEARN_AVAILABLE and self._model is not None:
            return self._model.predict_proba(X.values)
        return np.full((len(X), 2), 0.5)

    def get_feature_importance(self) -> Dict[str, float]:
        if SKLEARN_AVAILABLE and self._model is not None:
            coefs = np.abs(self._model.coef_[0])
            total = np.sum(coefs) or 1.0
            return {name: float(c / total) for name, c in zip(self.feature_names, coefs)}
        return {name: 0.0 for name in self.feature_names}

    def save(self, file_path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump(self, f)

    def load(self, file_path: str) -> "LogisticRegressionModel":
        with open(file_path, "rb") as f:
            loaded = pickle.load(f)
        self.__dict__.update(loaded.__dict__)
        return self


class RidgeRegressionModel(BaseModel):
    """Ridge Regression for continuous targets."""

    def __init__(self, alpha: float = 1.0, random_state: Optional[int] = None, **kwargs):
        self.alpha = alpha
        self.random_state = random_state
        self.kwargs = kwargs
        self.feature_names: List[str] = []
        self._model = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "RidgeRegressionModel":
        self.feature_names = list(X_train.columns)
        if SKLEARN_AVAILABLE:
            self._model = Ridge(alpha=self.alpha)
            self._model.fit(X_train.values, y_train.values)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0, dtype=float)
        if SKLEARN_AVAILABLE and self._model is not None:
            return self._model.predict(X.values)
        return np.zeros(len(X))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if len(X) == 0:
            return np.zeros((0, 1), dtype=float)
        return np.zeros((len(X), 1))

    def get_feature_importance(self) -> Dict[str, float]:
        if SKLEARN_AVAILABLE and self._model is not None:
            coefs = np.abs(self._model.coef_)
            total = np.sum(coefs) or 1.0
            return {name: float(c / total) for name, c in zip(self.feature_names, coefs)}
        return {name: 0.0 for name in self.feature_names}

    def save(self, file_path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump(self, f)

    def load(self, file_path: str) -> "RidgeRegressionModel":
        with open(file_path, "rb") as f:
            loaded = pickle.load(f)
        self.__dict__.update(loaded.__dict__)
        return self
