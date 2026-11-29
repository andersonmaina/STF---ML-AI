"""
Train-only Feature Scalers.
Fits scalers ONLY on training data to prevent lookahead data leakage into validation or test sets.
Supports:
- RobustScaler (median & IQR)
- StandardScaler (mean & std)
- MinMaxScaler (min & max)
"""

from abc import ABC, abstractmethod
from typing import Dict, Optional
import numpy as np
import pandas as pd


class FeatureScaler(ABC):
    """Abstract base scaler fit strictly on training set."""

    @abstractmethod
    def fit(self, X_train: pd.DataFrame) -> "FeatureScaler": ...

    @abstractmethod
    def transform(self, X: pd.DataFrame) -> pd.DataFrame: ...

    def fit_transform(self, X_train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X_train).transform(X_train)


class RobustScalerWrapper(FeatureScaler):
    """Robust scaling using median and Interquartile Range (IQR = Q75 - Q25)."""

    def __init__(self):
        self.medians: Dict[str, float] = {}
        self.iqrs: Dict[str, float] = {}

    def fit(self, X_train: pd.DataFrame) -> "RobustScalerWrapper":
        self.medians = {}
        self.iqrs = {}
        for col in X_train.columns:
            series = X_train[col].dropna()
            if len(series) == 0:
                continue
            med = float(series.median())
            q25 = float(series.quantile(0.25))
            q75 = float(series.quantile(0.75))
            iqr = q75 - q25
            if iqr <= 1e-8:
                iqr = 1.0  # Avoid zero division
            self.medians[col] = med
            self.iqrs[col] = iqr
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col in X.columns:
            if col in self.medians and col in self.iqrs:
                out[col] = (out[col] - self.medians[col]) / self.iqrs[col]
        return out


class StandardScalerWrapper(FeatureScaler):
    """Standard scaling using mean and sample standard deviation."""

    def __init__(self):
        self.means: Dict[str, float] = {}
        self.stds: Dict[str, float] = {}

    def fit(self, X_train: pd.DataFrame) -> "StandardScalerWrapper":
        self.means = {}
        self.stds = {}
        for col in X_train.columns:
            series = X_train[col].dropna()
            if len(series) == 0:
                continue
            mean = float(series.mean())
            std = float(series.std(ddof=1))
            if std <= 1e-8 or np.isnan(std):
                std = 1.0
            self.means[col] = mean
            self.stds[col] = std
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col in X.columns:
            if col in self.means and col in self.stds:
                out[col] = (out[col] - self.means[col]) / self.stds[col]
        return out


class MinMaxScalerWrapper(FeatureScaler):
    """Min-Max scaling to range [0, 1]."""

    def __init__(self):
        self.mins: Dict[str, float] = {}
        self.maxs: Dict[str, float] = {}

    def fit(self, X_train: pd.DataFrame) -> "MinMaxScalerWrapper":
        self.mins = {}
        self.maxs = {}
        for col in X_train.columns:
            series = X_train[col].dropna()
            if len(series) == 0:
                continue
            min_v = float(series.min())
            max_v = float(series.max())
            denom = max_v - min_v
            if denom <= 1e-8:
                denom = 1.0
            self.mins[col] = min_v
            self.maxs[col] = max_v
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col in X.columns:
            if col in self.mins and col in self.maxs:
                denom = self.maxs[col] - self.mins[col]
                if denom <= 1e-8:
                    denom = 1.0
                out[col] = (out[col] - self.mins[col]) / denom
        return out


def get_scaler(scaler_type: str) -> FeatureScaler:
    t = scaler_type.lower()
    if t == "standard":
        return StandardScalerWrapper()
    elif t == "minmax":
        return MinMaxScalerWrapper()
    else:
        return RobustScalerWrapper()
