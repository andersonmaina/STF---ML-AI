"""
CSV and Parquet DataSource implementation.
Parses CSV/Parquet files with standard or custom column mappings and broker timezone offsets.
"""

from datetime import datetime
from pathlib import Path
from typing import Dict, Optional
import pandas as pd
import pytz

from core.data.base import DataSource, DataRange
from core.logging import log_bus, LogLevel


class CSVDataSource(DataSource):
    """Loads historical bar data from CSV or Parquet files."""

    def __init__(
        self,
        file_path: str,
        column_mapping: Optional[Dict[str, str]] = None,
        date_column: str = "time",
        date_format: Optional[str] = None,
        broker_utc_offset_hours: float = 0.0,
    ):
        self.file_path = Path(file_path)
        self.column_mapping = column_mapping or {}
        self.date_column = date_column
        self.date_format = date_format
        self.broker_utc_offset_hours = broker_utc_offset_hours

    def fetch_bars(
        self,
        symbol: str,
        timeframe: str,
        data_range: Optional[DataRange] = None,
    ) -> pd.DataFrame:
        if not self.file_path.exists():
            raise FileNotFoundError(f"File not found: {self.file_path}")

        log_bus.log("csv_source", f"Reading bars from {self.file_path} for {symbol} {timeframe}")

        # Load file
        suffix = self.file_path.suffix.lower()
        if suffix in (".parquet", ".pq"):
            df = pd.read_parquet(self.file_path)
        else:
            df = pd.read_csv(self.file_path)

        # Apply column mapping (case-insensitive rename)
        rename_dict = {}
        for col in df.columns:
            lower_col = col.lower().strip()
            if col in self.column_mapping:
                rename_dict[col] = self.column_mapping[col].lower()
            elif lower_col in ["datetime", "date", "timestamp", "time"]:
                rename_dict[col] = "time"
            elif lower_col in ["open", "high", "low", "close", "volume", "spread", "vol", "tick_volume"]:
                target = "volume" if "vol" in lower_col else lower_col
                rename_dict[col] = target

        df = df.rename(columns=rename_dict)

        # Parse date column
        target_date_col = "time" if "time" in df.columns else self.date_column
        if target_date_col in df.columns:
            if self.date_format:
                df["time"] = pd.to_datetime(df[target_date_col], format=self.date_format)
            else:
                df["time"] = pd.to_datetime(df[target_date_col])
            df = df.set_index("time")
        elif not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError(f"Could not find DatetimeIndex or date column '{self.date_column}' in {self.file_path}")

        # Adjust broker timezone offset to UTC
        if self.broker_utc_offset_hours != 0:
            df.index = df.index - pd.Timedelta(hours=self.broker_utc_offset_hours)

        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        else:
            df.index = df.index.tz_convert("UTC")

        # Standardize columns
        for req in ["open", "high", "low", "close"]:
            if req not in df.columns:
                raise ValueError(f"Required OHLC column '{req}' missing from {self.file_path}")

        if "volume" not in df.columns:
            df["volume"] = 1.0
        if "spread" not in df.columns:
            df["spread"] = 2.0  # default 2 pips

        df = df[["open", "high", "low", "close", "volume", "spread"]].astype(float)
        df = df.sort_index()
        df = df[~df.index.duplicated(keep="first")]

        # Filter by data_range if provided
        if data_range:
            if data_range.start:
                start_dt = pd.to_datetime(data_range.start)
                if start_dt.tz is None:
                    start_dt = start_dt.tz_localize("UTC")
                df = df[df.index >= start_dt]
            if data_range.end:
                end_dt = pd.to_datetime(data_range.end)
                if end_dt.tz is None:
                    end_dt = end_dt.tz_localize("UTC")
                df = df[df.index <= end_dt]
            if data_range.last_n_bars and data_range.last_n_bars > 0:
                df = df.iloc[-data_range.last_n_bars:]

        log_bus.log("csv_source", f"Loaded {len(df)} bars from {self.file_path}", row_count=len(df))
        return df
