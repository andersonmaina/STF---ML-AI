"""
Unit tests for Model Training and Backtest Engine.
"""

import numpy as np
import pandas as pd
import pytest

from core.backtest.engine import BacktestEngine
from core.config import BacktestConfig, DatasetConfig, FeatureConfig, LabelConfig
from core.data.generator import SyntheticGoldGenerator
from core.datasets.builder import DatasetBuilder
from core.models.baseline import RandomForestModel, LogisticRegressionModel
from core.models.indicator_predictor import IndicatorPredictor


@pytest.fixture
def prepared_dataset():
    df_bars = SyntheticGoldGenerator(seed=42).fetch_bars(symbol="XAUUSD", timeframe="M15")
    cfg = DatasetConfig(
        features=[
            FeatureConfig(name="rsi", params={"period": 14}),
            FeatureConfig(name="atr", params={"period": 14}),
        ],
        label=LabelConfig(),
        embargo_bars=20,
    )
    builder = DatasetBuilder(cfg)
    return builder.build(df_bars), df_bars


def test_model_training_and_metrics(prepared_dataset):
    dataset, df_bars = prepared_dataset
    model = RandomForestModel(n_estimators=30, max_depth=3, random_state=42)
    model.fit(dataset.splits.X_train, dataset.splits.y_train)

    preds = model.predict(dataset.splits.X_test)
    assert len(preds) == len(dataset.splits.X_test)
    assert set(np.unique(preds)).issubset({-1, 0, 1})

    importance = model.get_feature_importance()
    assert len(importance) > 0


def test_indicator_predictor_direct_rule(prepared_dataset):
    dataset, df_bars = prepared_dataset
    # Direct rule: RSI < 35 -> Buy
    rsi_col = [c for c in dataset.splits.X_train.columns if "rsi" in c][0]
    predictor = IndicatorPredictor(feature_name=rsi_col, operator_str="<", threshold=0.0)
    predictor.fit(dataset.splits.X_train, dataset.splits.y_train)

    signals = predictor.predict(dataset.splits.X_test)
    assert len(signals) == len(dataset.splits.X_test)
    assert set(np.unique(signals)).issubset({0, 1})


def test_backtest_engine_execution(prepared_dataset):
    dataset, df_bars = prepared_dataset
    test_bars = df_bars.loc[dataset.splits.X_test.index]
    test_outcomes = dataset.full_labeled_df.loc[dataset.splits.X_test.index]

    # Generate test signals
    model = RandomForestModel(n_estimators=20, max_depth=3, random_state=42)
    model.fit(dataset.splits.X_train, dataset.splits.y_train)
    signals = model.predict(dataset.splits.X_test)

    bt_cfg = BacktestConfig(
        initial_capital=10_000.0,
        risk_per_trade_pct=1.0,
        spread_pips=2.0,
        slippage_pips=0.5,
        commission_per_lot=7.0,
    )
    bt = BacktestEngine(bt_cfg).run_backtest(
        df_bars=test_bars,
        signals=signals,
        labeled_outcomes=test_outcomes,
    )

    m = bt.metrics
    assert m.total_trades >= 0
    assert len(bt.equity_curve) >= 1
    assert bt.equity_curve[0] == 10_000.0
    if m.total_trades > 0:
        assert m.win_rate >= 0.0 and m.win_rate <= 1.0
        assert m.max_drawdown_pct >= 0.0
