"""
End-to-End Strategy Pipeline Runner.
Coordinates:
1. Data loading/generation & caching
2. Data validation
3. Feature engineering & formula evaluation
4. Labeling (Fixed horizon or Triple Barrier)
5. Dataset building & Time-ordered splitting
6. Train-only scaling
7. Model fitting
8. Out-of-sample backtesting
9. Metrics & transparency event reporting
"""

from dataclasses import dataclass
import time
from typing import Any, Dict, Optional
import pandas as pd

from core.backtest.engine import BacktestEngine, BacktestResult
from core.config import InstrumentPreset, ProjectConfig
from core.data.generator import SyntheticGoldGenerator
from core.data.storage import DataStorage
from core.data.validator import DataValidator
from core.datasets.builder import DatasetBuilder, PreparedDataset
from core.logging import log_bus, LogLevel
from core.models.baseline import RandomForestModel
from core.models.registry import model_registry


@dataclass
class PipelineRunResult:
    dataset: PreparedDataset
    model: Any
    backtest: BacktestResult
    duration_sec: float
    summary: str


class PipelineRunner:
    """Executes the complete Strategy Finder discovery workflow."""

    def __init__(self, data_storage: Optional[DataStorage] = None):
        self.storage = data_storage or DataStorage()

    def run_from_preset(
        self,
        preset: InstrumentPreset,
        df_bars: Optional[pd.DataFrame] = None,
        experiment_number: int = 1,
    ) -> PipelineRunResult:
        start_time = time.time()
        log_bus.log("pipeline", f"=== Starting Pipeline Run: {preset.symbol} ({preset.default_timeframe}) ===")

        # 1. Obtain bar data
        if df_bars is None:
            # Check if saved dataset exists in storage
            df_bars = self.storage.load_dataset(preset.symbol, preset.default_timeframe)
            if df_bars is None:
                # Generate realistic synthetic data for immediate out-of-the-box run
                gen = SyntheticGoldGenerator(seed=42)
                df_bars = gen.fetch_bars(symbol=preset.symbol, timeframe=preset.default_timeframe)
                self.storage.save_dataset(df_bars, preset.symbol, preset.default_timeframe)

        # 2. Validate data
        val_res = DataValidator.validate(df_bars, timeframe=preset.default_timeframe)
        if not val_res.is_valid:
            log_bus.log("pipeline", f"Data validation issues encountered: {val_res.summary}", LogLevel.WARNING)

        # 3. Assemble DatasetConfig from preset defaults
        ds_config = preset.default_dataset
        ds_config.features = preset.default_features
        ds_config.label = preset.default_label

        # 4. Build Dataset
        builder = DatasetBuilder(ds_config)
        prepared = builder.build(df_bars)

        # 5. Fit Model
        model_cfg = preset.default_model
        model = model_registry.create(model_cfg)
        model.fit(prepared.splits.X_train, prepared.splits.y_train)

        # 6. Generate Out-of-Sample Predictions
        test_preds = model.predict(prepared.splits.X_test)

        # Extract matching test bar slice from raw OHLC data
        test_start_idx, test_end_idx = prepared.splits.test_indices
        test_bars = df_bars.loc[prepared.splits.X_test.index]

        # Extract corresponding labeled test outcomes if available
        test_outcomes = None
        if hasattr(prepared, "full_labeled_df"):
            test_outcomes = prepared.full_labeled_df.loc[prepared.splits.X_test.index]

        # 7. Execute Out-of-Sample Backtest
        backtest_cfg = preset.default_backtest
        bt_engine = BacktestEngine(backtest_cfg)
        bt_result = bt_engine.run_backtest(
            df_bars=test_bars,
            signals=test_preds,
            labeled_outcomes=test_outcomes,
            experiment_number=experiment_number,
        )

        elapsed = round(time.time() - start_time, 3)
        summary = (
            f"Pipeline finished in {elapsed}s: "
            f"{bt_result.metrics.total_trades} OOS trades, "
            f"Win Rate: {bt_result.metrics.win_rate*100:.1f}%, "
            f"Profit Factor: {bt_result.metrics.profit_factor}, "
            f"Sharpe: {bt_result.metrics.sharpe_ratio}, "
            f"Net PnL: ${bt_result.metrics.total_net_pnl}"
        )
        log_bus.log("pipeline", f"=== {summary} ===", elapsed_sec=elapsed)

        return PipelineRunResult(
            dataset=prepared,
            model=model,
            backtest=bt_result,
            duration_sec=elapsed,
            summary=summary,
        )
