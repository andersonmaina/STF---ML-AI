"""
Unit tests for Dataset Builder: Time Splits, Embargo Gaps, Scalers, and Label-Feature Isolation.
"""

import pandas as pd
import pytest

from core.config import DatasetConfig, FeatureConfig, LabelConfig
from core.data.generator import SyntheticGoldGenerator
from core.datasets.builder import DatasetBuilder
from core.datasets.scalers import RobustScalerWrapper, StandardScalerWrapper
from core.datasets.splitters import TimeSplitter
from core.labels.guard import LabelLeakageGuard, LabelContaminationError


@pytest.fixture
def sample_bars():
    return SyntheticGoldGenerator(seed=101).fetch_bars(symbol="XAUUSD", timeframe="M15")


def test_time_splitter_embargo_gap(sample_bars):
    n = 1000
    df = sample_bars.iloc[:n]
    X = df[["open", "high", "low", "volume"]]
    y = pd.Series([1] * n, index=df.index, name="label")

    embargo = 50
    splits = TimeSplitter.split(
        X, y,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        embargo_bars=embargo,
    )

    # Train end index
    train_end = splits.train_indices[1]
    # Val start index
    val_start = splits.val_indices[0]
    # Gap between Train and Val must equal embargo_bars
    assert val_start - train_end == embargo

    # Val end index to Test start index must equal embargo_bars
    val_end = splits.val_indices[1]
    test_start = splits.test_indices[0]
    assert test_start - val_end == embargo


def test_label_feature_isolation_guard():
    # If a reserved label name appears in features, guard must raise
    dirty_features = ["rsi_14", "label", "ema_50"]
    with pytest.raises(LabelContaminationError):
        LabelLeakageGuard.audit_feature_columns(dirty_features)

    dirty_future = ["rsi_14", "future_return_5"]
    with pytest.raises(LabelContaminationError):
        LabelLeakageGuard.audit_feature_columns(dirty_future)


def test_train_only_scaling(sample_bars):
    X = sample_bars[["open", "close"]]
    scaler = RobustScalerWrapper()

    # Fit on first 200 bars only
    X_train = X.iloc[:200]
    X_test = X.iloc[200:400]

    scaler.fit(X_train)
    scaled_train = scaler.transform(X_train)
    scaled_test = scaler.transform(X_test)

    assert scaled_train.shape == X_train.shape
    assert scaled_test.shape == X_test.shape
    # Median of scaled train should be near 0
    assert abs(scaled_train["close"].median()) < 1e-6


def test_dataset_builder_pipeline(sample_bars):
    cfg = DatasetConfig(
        features=[
            FeatureConfig(name="rsi", params={"period": 14}),
            FeatureConfig(name="atr", params={"period": 14}),
        ],
        label=LabelConfig(),
        embargo_bars=30,
        scale_features=True,
    )
    builder = DatasetBuilder(cfg)
    prepared = builder.build(sample_bars)

    assert prepared.splits.X_train is not None
    assert prepared.splits.X_test is not None
    assert len(prepared.feature_names) >= 2
    assert prepared.config_hash != ""
    assert "rsi_14" in prepared.feature_names or any("rsi" in f for f in prepared.feature_names)
