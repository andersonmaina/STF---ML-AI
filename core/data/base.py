"""
Base data models and abstract interfaces for Data Sources.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, List, Optional
import pandas as pd


@dataclass
class DataRange:
    start: Optional[datetime] = None
    end: Optional[datetime] = None
    last_n_bars: Optional[int] = None


@dataclass
class ValidationIssue:
    issue_type: str  # "gap", "duplicate", "bad_bar", "negative_price", "nan_price"
    message: str
    count: int = 1
    indices: List[Any] = field(default_factory=list)


@dataclass
class ValidationResult:
    is_valid: bool
    total_bars: int
    issues: List[ValidationIssue] = field(default_factory=list)
    summary: str = "Validation passed"


class DataSource(ABC):
    """Abstract interface for all historical and live data sources."""

    @abstractmethod
    def fetch_bars(
        self,
        symbol: str,
        timeframe: str,
        data_range: Optional[DataRange] = None,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV bar data.
        Returns a DataFrame with a DatetimeIndex (in UTC) and the standard columns:
        ['open', 'high', 'low', 'close', 'volume', 'spread']
        """
        pass
