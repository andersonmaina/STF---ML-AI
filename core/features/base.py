"""
Base specifications and protocol for Features.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol
import pandas as pd


@dataclass
class FeatureParam:
    name: str
    param_type: str  # "int", "float", "str", "bool"
    default: Any
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    description: str = ""


@dataclass
class FeatureSpec:
    name: str
    category: str  # "trend", "momentum", "volatility", "candle", "time", "custom", "formula"
    description: str
    params: List[FeatureParam] = field(default_factory=list)
    output_columns: List[str] = field(default_factory=list)
    func: Optional[Callable[..., pd.DataFrame]] = None


class FeatureProtocol(Protocol):
    def compute(self, df: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        """Compute feature columns and return a DataFrame with matching index."""
        ...
