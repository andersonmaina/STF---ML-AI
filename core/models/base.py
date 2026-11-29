"""
Abstract Base Model and Model Evaluation Metrics.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd


@dataclass
class ModelMetrics:
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    roc_auc: Optional[float] = None
    confusion_matrix: List[List[int]] = field(default_factory=list)
    feature_importance: Dict[str, float] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)


class BaseModel(ABC):
    """Abstract interface for all Strategy Finder ML and statistical models."""

    @abstractmethod
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "BaseModel":
        """Fit model weights on training data."""
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Generate class predictions (-1, 0, 1 or regression value)."""
        pass

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Generate class probabilities (n_samples, n_classes)."""
        pass

    @abstractmethod
    def get_feature_importance(self) -> Dict[str, float]:
        """Return dict of {feature_name: importance_score}."""
        pass

    @abstractmethod
    def save(self, file_path: str) -> None:
        """Serialize model to file."""
        pass

    @abstractmethod
    def load(self, file_path: str) -> "BaseModel":
        """Deserialize model from file."""
        pass
