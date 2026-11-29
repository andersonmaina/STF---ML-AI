"""
Data management module for Strategy Finder.
"""

from core.data.base import DataSource, DataRange, ValidationResult
from core.data.cache import DataFrameCache
from core.data.storage import DataStorage, CatalogEntry
from core.data.validator import DataValidator
from core.data.csv_source import CSVDataSource
from core.data.generator import SyntheticGoldGenerator
from core.data.mt5_source import MT5DataSource

__all__ = [
    "DataSource",
    "DataRange",
    "ValidationResult",
    "DataFrameCache",
    "DataStorage",
    "CatalogEntry",
    "DataValidator",
    "CSVDataSource",
    "SyntheticGoldGenerator",
    "MT5DataSource",
]
