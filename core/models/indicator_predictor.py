"""
"Indicator as Predictor" Evaluation Mode.
Directly evaluates an indicator signal or rule (e.g., RSI < 30 -> Long) against
actual forward outcomes, completely bypassing machine learning model training.
"""

from typing import Any, Callable, Dict, Optional
import numpy as np
import pandas as pd

from core.models.base import BaseModel, ModelMetrics
from core.logging import log_bus


class IndicatorPredictor(BaseModel):
    """
    Evaluates rule conditions as direct trading signals without ML training.
    Example rules:
      - feature_name: "rsi_14", op: "<", threshold: 30.0 -> Signal = 1 (Long)
      - feature_name: "rsi_14", op: ">", threshold: 70.0 -> Signal = -1 (Short)
    """

    def __init__(
        self,
        feature_name: str,
        operator_str: str = "<",
        threshold: float = 30.0,
        signal_direction: int = 1,
    ):
        self.feature_name = feature_name
        self.operator_str = operator_str
        self.threshold = threshold
        self.signal_direction = signal_direction

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "IndicatorPredictor":
        # No fitting required for indicator predictor
        log_bus.log(
            "indicator_predictor",
            f"Configured direct indicator rule: {self.feature_name} {self.operator_str} {self.threshold} => Signal {self.signal_direction}",
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0, dtype=int)
        if self.feature_name not in X.columns:
            # If feature column is not in X, try case-insensitive or partial match
            match = [c for c in X.columns if self.feature_name.lower() in c.lower()]
            if match:
                col = match[0]
            else:
                raise ValueError(f"Feature '{self.feature_name}' not found in DataFrame columns: {list(X.columns)}")
        else:
            col = self.feature_name

        values = X[col].values
        if self.operator_str == "<":
            condition = values < self.threshold
        elif self.operator_str == "<=":
            condition = values <= self.threshold
        elif self.operator_str == ">":
            condition = values > self.threshold
        elif self.operator_str == ">=":
            condition = values >= self.threshold
        elif self.operator_str == "==":
            condition = values == self.threshold
        else:
            raise ValueError(f"Unsupported operator: {self.operator_str}")

        return np.where(condition, self.signal_direction, 0)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        preds = self.predict(X)
        probs = np.where(preds == self.signal_direction, 1.0, 0.0)
        return np.column_stack([1.0 - probs, probs])

    def get_feature_importance(self) -> Dict[str, float]:
        return {self.feature_name: 1.0}

    def save(self, file_path: str) -> None:
        pass

    def load(self, file_path: str) -> "IndicatorPredictor":
        return self
