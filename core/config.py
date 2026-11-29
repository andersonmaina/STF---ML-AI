"""
Configuration schemas for Strategy Finder using Pydantic.
Ensures every configuration is strictly typed, validated, and JSON serializable.
"""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_validator


class Timeframe(str, Enum):
    M1 = "M1"
    M5 = "M5"
    M15 = "M15"
    M30 = "M30"
    H1 = "H1"
    H4 = "H4"
    D1 = "D1"


class BarrierType(str, Enum):
    ATR_MULTIPLE = "atr_multiple"
    FIXED_POINTS = "fixed_points"
    PERCENTAGE = "percentage"


class SameBarConflictRule(str, Enum):
    CONSERVATIVE_SL = "conservative_sl"
    OPTIMISTIC_TP = "optimistic_tp"


class LabelType(str, Enum):
    FIXED_HORIZON = "fixed_horizon"
    TRIPLE_BARRIER = "triple_barrier"
    CUSTOM = "custom"


class SplitType(str, Enum):
    RATIO = "ratio"
    DATE_RANGE = "date_range"
    WALK_FORWARD = "walk_forward"


class InstrumentCosts(BaseModel):
    spread_pips: float = 2.0
    slippage_pips: float = 0.5
    commission_per_lot: float = 7.0


class SessionSpec(BaseModel):
    start_utc: str = "00:00"  # "HH:MM"
    end_utc: str = "23:59"


class FeatureConfig(BaseModel):
    name: str
    params: Dict[str, Any] = Field(default_factory=dict)
    formula: Optional[str] = None
    code_snippet: Optional[str] = None
    enabled: bool = True


class FixedHorizonConfig(BaseModel):
    horizon_bars: int = 5
    task: str = "classification"  # "classification", "regression", "multiclass"
    threshold_pct: float = 0.001  # For multiclass dead zone (0.1%)
    target_column: str = "close"

    @model_validator(mode="before")
    @classmethod
    def _remap_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "task_type" in data and "task" not in data:
                data["task"] = data.pop("task_type")
            if "dead_zone_threshold" in data and "threshold_pct" not in data:
                data["threshold_pct"] = data.pop("dead_zone_threshold")
        return data


class TripleBarrierConfig(BaseModel):
    barrier_type: BarrierType = BarrierType.ATR_MULTIPLE
    sl_atr_mult: float = 1.0
    tp_atr_mult: float = 2.0
    sl_points: float = 200.0
    tp_points: float = 400.0
    sl_pct: float = 0.005
    tp_pct: float = 0.010
    timeout_bars: int = 50
    atr_period: int = 14
    direction: str = "both"  # "long", "short", "both"
    same_bar_rule: SameBarConflictRule = SameBarConflictRule.CONSERVATIVE_SL
    include_costs: bool = True
    spread_pips: float = 2.0
    slippage_pips: float = 0.5

    @model_validator(mode="before")
    @classmethod
    def _remap_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "sl_multiplier" in data and "sl_atr_mult" not in data:
                data["sl_atr_mult"] = data.pop("sl_multiplier")
            if "tp_multiplier" in data and "tp_atr_mult" not in data:
                data["tp_atr_mult"] = data.pop("tp_multiplier")
        return data


class LabelConfig(BaseModel):
    label_type: LabelType = LabelType.TRIPLE_BARRIER
    fixed_horizon: FixedHorizonConfig = Field(default_factory=FixedHorizonConfig)
    triple_barrier: TripleBarrierConfig = Field(default_factory=TripleBarrierConfig)
    custom_name: Optional[str] = None
    custom_params: Dict[str, Any] = Field(default_factory=dict)


class DatasetConfig(BaseModel):
    features: List[FeatureConfig] = Field(default_factory=list)
    label: LabelConfig = Field(default_factory=LabelConfig)
    split_type: SplitType = SplitType.RATIO
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    embargo_bars: int = 50
    drop_na: bool = True
    scale_features: bool = True
    scaler_type: str = "robust"  # "standard", "robust", "minmax"
    correlation_threshold: Optional[float] = 0.95
    sampling_rule: Optional[str] = None  # None = every bar


class ModelConfig(BaseModel):
    model_type: str = "random_forest"  # "logistic_regression", "random_forest", "indicator_rule"
    params: Dict[str, Any] = Field(default_factory=dict)
    random_state: int = 42


class BacktestConfig(BaseModel):
    initial_capital: float = 10_000.0
    risk_per_trade_pct: float = 1.0
    fixed_lot_size: Optional[float] = None
    contract_size: float = 100.0
    point_size: float = 0.01
    pip_value: float = 0.1
    spread_pips: float = 2.0
    slippage_pips: float = 0.5
    commission_per_lot: float = 7.0


class InstrumentPreset(BaseModel):
    symbol: str = "XAUUSD"
    name: str = "Gold / US Dollar"
    contract_size: float = 100.0
    point_size: float = 0.01
    pip_value: float = 0.1
    min_lot: float = 0.01
    max_lot: float = 100.0
    lot_step: float = 0.01
    default_timeframe: str = "M15"
    costs: InstrumentCosts = Field(default_factory=InstrumentCosts)
    sessions: Dict[str, SessionSpec] = Field(
        default_factory=lambda: {
            "Asian": SessionSpec(start_utc="00:00", end_utc="09:00"),
            "London": SessionSpec(start_utc="08:00", end_utc="16:30"),
            "NewYork": SessionSpec(start_utc="13:00", end_utc="21:30"),
        }
    )
    default_label: LabelConfig = Field(default_factory=LabelConfig)
    default_features: List[FeatureConfig] = Field(default_factory=list)
    default_dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    default_model: ModelConfig = Field(default_factory=ModelConfig)
    default_backtest: BacktestConfig = Field(default_factory=BacktestConfig)


class ProjectConfig(BaseModel):
    project_name: str = "New_Strategy_Project"
    preset_name: str = "XAUUSD"
    symbol: str = "XAUUSD"
    timeframe: str = "M15"
    data_path: Optional[str] = None
    dataset_config: DatasetConfig = Field(default_factory=DatasetConfig)
    model_cfg: ModelConfig = Field(default_factory=ModelConfig)
    backtest_config: BacktestConfig = Field(default_factory=BacktestConfig)
    random_seed: int = 42
