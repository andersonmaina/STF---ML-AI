"""
Data Storage and Catalog management.
Saves datasets as Parquet named symbol_timeframe_start_end with metadata index in JSON.
Includes merge/extend ranges, delete, preview, and LRU cache integration.
"""

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional
import pandas as pd

from core.data.cache import DataFrameCache
from core.data.validator import DataValidator
from core.logging import log_bus, LogLevel


@dataclass
class CatalogEntry:
    dataset_id: str
    symbol: str
    timeframe: str
    start: str
    end: str
    rows: int
    file_path: str
    created_at: str
    checksum: str

    def to_dict(self) -> dict:
        return asdict(self)


class DataStorage:
    """Manages Parquet files and metadata index."""

    def __init__(self, base_dir: str = "cache/data", index_path: Optional[str] = None):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = Path(index_path) if index_path else self.base_dir / "catalog_index.json"
        self.cache = DataFrameCache()
        self._load_index()

    def _load_index(self) -> None:
        if self.index_path.exists():
            try:
                with open(self.index_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self._catalog: List[CatalogEntry] = [CatalogEntry(**entry) for entry in data]
            except Exception as e:
                log_bus.log("data_storage", f"Error loading catalog index: {e}, initializing empty", LogLevel.WARNING)
                self._catalog = []
        else:
            self._catalog = []

    def _save_index(self) -> None:
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump([entry.to_dict() for entry in self._catalog], f, indent=2)

    def _compute_checksum(self, df: pd.DataFrame) -> str:
        sample_bytes = pd.util.hash_pandas_object(df.iloc[::max(1, len(df) // 100)]).values.tobytes()
        return hashlib.sha256(sample_bytes).hexdigest()[:16]

    def save_dataset(self, df: pd.DataFrame, symbol: str, timeframe: str) -> CatalogEntry:
        """
        Save DataFrame as Parquet named symbol_timeframe_start_end and register in catalog index.
        """
        symbol = symbol.upper()
        timeframe = timeframe.upper()

        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("DataFrame index must be a DatetimeIndex")

        df_sorted = df.sort_index()
        # Drop exact duplicate timestamps
        if not df_sorted.index.is_unique:
            df_sorted = df_sorted[~df_sorted.index.duplicated(keep="first")]

        start_str = df_sorted.index.min().strftime("%Y%m%d%H%M")
        end_str = df_sorted.index.max().strftime("%Y%m%d%H%M")
        filename = f"{symbol}_{timeframe}_{start_str}_{end_str}.parquet"
        file_path = self.base_dir / filename

        try:
            df_sorted.to_parquet(file_path, engine="auto")
        except (ImportError, Exception):
            file_path = file_path.with_suffix(".parquet.pkl")
            df_sorted.to_pickle(file_path)

        checksum = self._compute_checksum(df_sorted)
        entry = CatalogEntry(
            dataset_id=f"{symbol}_{timeframe}_{start_str}_{end_str}",
            symbol=symbol,
            timeframe=timeframe,
            start=df_sorted.index.min().isoformat(),
            end=df_sorted.index.max().isoformat(),
            rows=len(df_sorted),
            file_path=str(file_path),
            created_at=datetime.now(timezone.utc).isoformat(),
            checksum=checksum,
        )

        # Update catalog: replace existing entry with same dataset_id if present
        self._catalog = [e for e in self._catalog if e.dataset_id != entry.dataset_id]
        self._catalog.append(entry)
        self._save_index()

        # Cache in memory
        cache_key = self.cache.make_key(symbol, timeframe, start_str, end_str)
        self.cache.put(cache_key, df_sorted)

        log_bus.log(
            stage="data_storage",
            message=f"Saved dataset {entry.dataset_id} to {file_path}",
            row_count=len(df_sorted),
            symbol=symbol,
            timeframe=timeframe,
        )

        return entry

    def load_dataset(
        self,
        symbol: str,
        timeframe: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> Optional[pd.DataFrame]:
        """
        Load dataset from memory cache or Parquet on disk.
        """
        symbol = symbol.upper()
        timeframe = timeframe.upper()
        cache_key = self.cache.make_key(symbol, timeframe, start, end)

        cached_df = self.cache.get(cache_key)
        if cached_df is not None:
            return cached_df

        # Find matching entry in catalog
        matches = [e for e in self._catalog if e.symbol == symbol and e.timeframe == timeframe]
        if not matches:
            return None

        # Prefer most recent or largest
        matches.sort(key=lambda x: x.rows, reverse=True)
        entry = matches[0]

        df = None
        if os.path.exists(entry.file_path):
            if str(entry.file_path).endswith(".pkl"):
                df = pd.read_pickle(entry.file_path)
            else:
                try:
                    df = pd.read_parquet(entry.file_path)
                except (ImportError, Exception):
                    pkl = Path(entry.file_path).with_suffix(".parquet.pkl")
                    if pkl.exists():
                        df = pd.read_pickle(pkl)
                    else:
                        raise
        else:
            pkl = Path(entry.file_path).with_suffix(".parquet.pkl")
            if pkl.exists():
                df = pd.read_pickle(pkl)
            else:
                log_bus.log("data_storage", f"Catalog file not found on disk: {entry.file_path}", LogLevel.ERROR)
                return None
        if start:
            df = df[df.index >= pd.to_datetime(start)]
        if end:
            df = df[df.index <= pd.to_datetime(end)]

        self.cache.put(cache_key, df)
        log_bus.log(
            stage="data_storage",
            message=f"Loaded dataset {entry.dataset_id} (rows={len(df)})",
            row_count=len(df),
        )
        return df

    def list_datasets(self) -> List[CatalogEntry]:
        return list(self._catalog)

    def delete(self, dataset_id: str) -> bool:
        """Alias for delete_dataset."""
        return self.delete_dataset(dataset_id)

    def delete_dataset(self, dataset_id: str) -> bool:
        matches = [e for e in self._catalog if e.dataset_id == dataset_id]
        if not matches:
            return False
        entry = matches[0]
        if os.path.exists(entry.file_path):
            try:
                os.remove(entry.file_path)
            except Exception as e:
                log_bus.log("data_storage", f"Failed to delete file {entry.file_path}: {e}", LogLevel.WARNING)
        self._catalog = [e for e in self._catalog if e.dataset_id != dataset_id]
        self._save_index()
        self.cache.invalidate()
        log_bus.log("data_storage", f"Deleted dataset {dataset_id}")
        return True

    def load(self, dataset_id: str) -> Optional[pd.DataFrame]:
        """Convenience method to load DataFrame directly by dataset_id."""
        matches = [e for e in self._catalog if e.dataset_id == dataset_id]
        if not matches:
            # Fallback by splitting symbol and timeframe
            parts = dataset_id.split("_")
            if len(parts) >= 2:
                return self.load_dataset(parts[0], parts[1])
            return None
        entry = matches[0]
        cache_key = self.cache.make_key(entry.symbol, entry.timeframe, entry.start, entry.end)
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        if os.path.exists(entry.file_path):
            if str(entry.file_path).endswith(".pkl"):
                df = pd.read_pickle(entry.file_path)
            else:
                try:
                    df = pd.read_parquet(entry.file_path)
                except Exception:
                    pkl = Path(entry.file_path).with_suffix(".parquet.pkl")
                    if pkl.exists():
                        df = pd.read_pickle(pkl)
                    else:
                        raise
            self.cache.put(cache_key, df)
            return df
        return None

    def save(self, dataset_id_or_df, df_or_symbol=None, symbol: str = "XAUUSD", timeframe: str = "M15") -> CatalogEntry:
        """Convenience alias for save_dataset accepting flexible arguments."""
        if isinstance(dataset_id_or_df, pd.DataFrame):
            sym = df_or_symbol if isinstance(df_or_symbol, str) else symbol
            return self.save_dataset(dataset_id_or_df, sym, timeframe)
        elif isinstance(df_or_symbol, pd.DataFrame):
            return self.save_dataset(df_or_symbol, symbol, timeframe)
        raise ValueError("save requires a pandas DataFrame argument")

    def merge_datasets(self, dataset_id_1: str, dataset_id_2: str) -> Optional[CatalogEntry]:
        """Merge/extend two datasets and save the combined range."""
        e1 = next((e for e in self._catalog if e.dataset_id == dataset_id_1), None)
        e2 = next((e for e in self._catalog if e.dataset_id == dataset_id_2), None)
        if not e1 or not e2 or e1.symbol != e2.symbol or e1.timeframe != e2.timeframe:
            return None

        df1 = pd.read_parquet(e1.file_path)
        df2 = pd.read_parquet(e2.file_path)
        merged = pd.concat([df1, df2]).sort_index()
        merged = merged[~merged.index.duplicated(keep="first")]

        new_entry = self.save_dataset(merged, e1.symbol, e1.timeframe)
        log_bus.log("data_storage", f"Merged {dataset_id_1} and {dataset_id_2} into {new_entry.dataset_id}")
        return new_entry
