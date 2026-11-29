"""
Application State Manager.
Maintains in-memory references to:
- Loaded preset (InstrumentPreset)
- Raw OHLC DataFrame
- PreparedDataset and splits
- Trained Model
- Backtest Results & Trade Records
- Experiment history
Thread-safe with notification callbacks when state changes.
"""

from dataclasses import dataclass, field
import threading
from typing import Any, Callable, Dict, List, Optional
import pandas as pd

from core.backtest.engine import BacktestResult
from core.config import InstrumentPreset, ProjectConfig
from core.data.storage import DataStorage
from core.datasets.builder import PreparedDataset
from core.logging import log_bus, LogLevel
from core.models.base import BaseModel
from core.project.preset import preset_manager


class AppState:
    """Central state container for the GUI."""

    def __init__(self):
        self._lock = threading.RLock()
        self.storage = DataStorage()
        self.preset: InstrumentPreset = preset_manager.load_preset("XAUUSD")
        self.raw_df: Optional[pd.DataFrame] = None
        self.labeled_outcomes: Optional[pd.DataFrame] = None
        self.prepared_dataset: Optional[PreparedDataset] = None
        self.trained_model: Optional[BaseModel] = None
        self.backtest_result: Optional[BacktestResult] = None
        self.experiments: List[Dict[str, Any]] = []
        self._listeners: List[Callable[[str, Any], None]] = []

    def add_listener(self, callback: Callable[[str, Any], None]) -> None:
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def notify(self, event_type: str, data: Any = None) -> None:
        with self._lock:
            for cb in list(self._listeners):
                try:
                    cb(event_type, data)
                except Exception as e:
                    log_bus.log("state", f"Listener error on '{event_type}': {e}", LogLevel.ERROR)

    def set_preset(self, preset: InstrumentPreset) -> None:
        with self._lock:
            self.preset = preset
        self.notify("preset_changed", preset)

    def set_raw_df(self, df: pd.DataFrame) -> None:
        with self._lock:
            self.raw_df = df
        self.notify("data_changed", df)

    def set_labeled_outcomes(self, df: pd.DataFrame) -> None:
        with self._lock:
            self.labeled_outcomes = df
        self.notify("labels_computed", df)

    def set_prepared_dataset(self, dataset: PreparedDataset) -> None:
        with self._lock:
            self.prepared_dataset = dataset
        self.notify("dataset_built", dataset)

    def set_trained_model(self, model: BaseModel) -> None:
        with self._lock:
            self.trained_model = model
        self.notify("model_trained", model)

    def set_backtest_result(self, result: BacktestResult) -> None:
        with self._lock:
            self.backtest_result = result
            # Register in experiment history
            exp_id = len(self.experiments) + 1
            m = result.metrics
            self.experiments.append({
                "id": exp_id,
                "symbol": self.preset.symbol,
                "timeframe": self.preset.default_timeframe,
                "trades": m.total_trades,
                "win_rate": f"{m.win_rate*100:.1f}%",
                "profit_factor": m.profit_factor,
                "expectancy_r": f"{m.expectancy_r} R",
                "sharpe": m.sharpe_ratio,
                "max_dd": f"{m.max_drawdown_pct}%",
                "net_pnl": f"${m.total_net_pnl}",
            })
        self.notify("backtest_completed", result)


# Global singleton app state
app_state = AppState()
