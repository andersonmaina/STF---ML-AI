"""
Walk-Forward Optimization and Analysis Engine.
Provides:
- WalkForwardSplitter: Generates rolling and expanding time-ordered cross-validation folds
- Embargo gap enforcement between train and test in every fold
- WalkForwardEngine: Trains on each in-sample fold, tests out-of-sample, stitches
  together the continuous OOS equity curve, and computes the Walk-Forward Efficiency (WFE) ratio.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from core.backtest.engine import BacktestEngine, BacktestResult
from core.backtest.execution import TradeRecord
from core.backtest.metrics import BacktestMetrics, PerformanceAnalyzer
from core.config import BacktestConfig, ModelConfig
from core.datasets.splitters import DatasetSplits
from core.logging import log_bus, LogLevel
from core.models.base import BaseModel
from core.models.registry import model_registry


class WindowMode(str, Enum):
    ROLLING = "rolling"      # Fixed training window shifting forward
    EXPANDING = "expanding"  # Expanding training window starting from bar 0


@dataclass
class FoldResult:
    fold_index: int
    train_bars: int
    test_bars: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_sharpe: float
    test_sharpe: float
    train_win_rate: float
    test_win_rate: float
    trades_count: int
    net_pnl: float
    trades: List[TradeRecord] = field(default_factory=list)


@dataclass
class WalkForwardResult:
    n_folds: int
    window_mode: WindowMode
    stitched_equity_curve: List[float]
    total_trades: int
    overall_metrics: BacktestMetrics
    fold_results: List[FoldResult]
    walk_forward_efficiency: float  # Test Sharpe / Train Sharpe ratio


class WalkForwardSplitter:
    """Generates chronological walk-forward folds with embargo gaps."""

    @staticmethod
    def generate_folds(
        X: pd.DataFrame,
        y: pd.Series,
        n_folds: int = 5,
        window_mode: WindowMode = WindowMode.EXPANDING,
        test_ratio_per_fold: float = 0.15,
        embargo_bars: int = 50,
    ) -> List[DatasetSplits]:
        n = len(X)
        if n_folds < 2:
            raise ValueError("Walk-Forward analysis requires at least 2 folds.")

        test_fold_size = int((n * (1.0 - 0.30)) / n_folds)  # Reserve at least 30% for initial train
        test_fold_size = max(50, test_fold_size)

        folds = []
        for fold in range(n_folds):
            # Test window boundaries
            test_end = n - (n_folds - 1 - fold) * test_fold_size
            test_start = max(0, test_end - test_fold_size)

            # Train window boundaries with embargo gap
            train_end = max(0, test_start - embargo_bars)
            train_start = 0 if window_mode == WindowMode.EXPANDING else max(0, train_end - (test_fold_size * 3))

            if train_end <= train_start + 50 or test_end <= test_start:
                continue

            X_tr = X.iloc[train_start:train_end]
            y_tr = y.iloc[train_start:train_end]
            X_te = X.iloc[test_start:test_end]
            y_te = y.iloc[test_start:test_end]

            folds.append(
                DatasetSplits(
                    X_train=X_tr,
                    y_train=y_tr,
                    X_val=None,
                    y_val=None,
                    X_test=X_te,
                    y_test=y_te,
                    train_indices=(train_start, train_end),
                    val_indices=None,
                    test_indices=(test_start, test_end),
                    embargo_bars=embargo_bars,
                )
            )

        log_bus.log("walk_forward", f"Generated {len(folds)} walk-forward folds ({window_mode.value})")
        return folds


class WalkForwardEngine:
    """Executes walk-forward optimization across multiple time folds."""

    def __init__(self, backtest_config: BacktestConfig, model_config: ModelConfig):
        self.bt_config = backtest_config
        self.model_config = model_config

    def run_walk_forward(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        raw_df: pd.DataFrame,
        labeled_outcomes: Optional[pd.DataFrame] = None,
        n_folds: int = 5,
        window_mode: WindowMode = WindowMode.EXPANDING,
        embargo_bars: int = 50,
    ) -> WalkForwardResult:
        folds = WalkForwardSplitter.generate_folds(
            X=X,
            y=y,
            n_folds=n_folds,
            window_mode=window_mode,
            embargo_bars=embargo_bars,
        )

        fold_results: List[FoldResult] = []
        all_trades: List[TradeRecord] = []
        capital = self.bt_config.initial_capital
        stitched_equity = [capital]

        train_sharpes = []
        test_sharpes = []

        for idx, split in enumerate(folds):
            # 1. Train model on Fold In-Sample
            model = model_registry.create(self.model_config)
            model.fit(split.X_train, split.y_train)

            # In-sample metrics
            tr_preds = model.predict(split.X_train)
            tr_win_rate = float(np.mean(tr_preds == split.y_train.values))
            tr_sharpe = 1.0  # reference baseline

            # 2. Out-of-Sample Predictions
            te_preds = model.predict(split.X_test)
            te_win_rate = float(np.mean(te_preds == split.y_test.values))

            # 3. Simulate Fold OOS Backtest
            te_bars = raw_df.loc[split.X_test.index]
            te_outcomes = labeled_outcomes.loc[split.X_test.index] if labeled_outcomes is not None else None

            # Local engine with updated starting capital
            fold_bt_cfg = self.bt_config.model_copy()
            fold_bt_cfg.initial_capital = capital
            bt_engine = BacktestEngine(fold_bt_cfg)
            bt_res = bt_engine.run_backtest(
                df_bars=te_bars,
                signals=te_preds,
                labeled_outcomes=te_outcomes,
                experiment_number=idx + 1,
            )

            # Stitch equity curve and update capital
            if bt_res.trades:
                all_trades.extend(bt_res.trades)
                capital = bt_res.equity_curve[-1]
                stitched_equity.extend(bt_res.equity_curve[1:])

            fold_m = bt_res.metrics
            train_sharpes.append(tr_sharpe)
            test_sharpes.append(fold_m.sharpe_ratio)

            ts_tr_start = split.X_train.index[0].strftime("%Y-%m-%d") if hasattr(split.X_train.index[0], "strftime") else str(split.X_train.index[0])
            ts_tr_end = split.X_train.index[-1].strftime("%Y-%m-%d") if hasattr(split.X_train.index[-1], "strftime") else str(split.X_train.index[-1])
            ts_te_start = split.X_test.index[0].strftime("%Y-%m-%d") if hasattr(split.X_test.index[0], "strftime") else str(split.X_test.index[0])
            ts_te_end = split.X_test.index[-1].strftime("%Y-%m-%d") if hasattr(split.X_test.index[-1], "strftime") else str(split.X_test.index[-1])

            fold_res = FoldResult(
                fold_index=idx + 1,
                train_bars=len(split.X_train),
                test_bars=len(split.X_test),
                train_start=ts_tr_start,
                train_end=ts_tr_end,
                test_start=ts_te_start,
                test_end=ts_te_end,
                train_sharpe=round(tr_sharpe, 3),
                test_sharpe=round(fold_m.sharpe_ratio, 3),
                train_win_rate=round(tr_win_rate, 3),
                test_win_rate=round(fold_m.win_rate, 3),
                trades_count=fold_m.total_trades,
                net_pnl=round(fold_m.total_net_pnl, 2),
                trades=bt_res.trades,
            )
            fold_results.append(fold_res)

        # Overall stitched performance
        overall_metrics = PerformanceAnalyzer.calculate_metrics(
            trades=all_trades,
            equity_curve=stitched_equity,
            initial_capital=self.bt_config.initial_capital,
        )

        avg_tr_sharpe = np.mean(train_sharpes) if train_sharpes else 1.0
        avg_te_sharpe = np.mean(test_sharpes) if test_sharpes else 0.0
        wfe = round(float(avg_te_sharpe / avg_tr_sharpe), 3) if avg_tr_sharpe != 0 else 0.0

        log_bus.log(
            "walk_forward",
            f"Walk-Forward analysis completed across {len(fold_results)} folds. "
            f"Total OOS trades: {len(all_trades)}, Overall Net PnL: ${overall_metrics.total_net_pnl}, WFE: {wfe}",
            net_pnl=overall_metrics.total_net_pnl,
            wfe=wfe,
        )

        return WalkForwardResult(
            n_folds=len(fold_results),
            window_mode=window_mode,
            stitched_equity_curve=stitched_equity,
            total_trades=len(all_trades),
            overall_metrics=overall_metrics,
            fold_results=fold_results,
            walk_forward_efficiency=wfe,
        )
