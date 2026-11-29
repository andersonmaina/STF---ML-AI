"""
In-memory LRU Cache for DataFrames.
Allows instant re-testing and interactive operations without re-reading disk.
"""

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import threading
from typing import Dict, Optional, Tuple
import pandas as pd


@dataclass
class CacheStats:
    hits: int
    misses: int
    current_size: int
    max_size: int
    estimated_memory_mb: float


class DataFrameCache:
    """Thread-safe LRU Cache for DataFrames."""

    def __init__(self, max_items: int = 20):
        self._max_items = max_items
        self._cache: OrderedDict[str, pd.DataFrame] = OrderedDict()
        self._timestamps: Dict[str, datetime] = {}
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0

    def make_key(self, symbol: str, timeframe: str, start: Optional[str] = None, end: Optional[str] = None) -> str:
        return f"{symbol.upper()}_{timeframe.upper()}_{start or 'ALL'}_{end or 'ALL'}"

    def get(self, key: str) -> Optional[pd.DataFrame]:
        with self._lock:
            if key in self._cache:
                self._hits += 1
                self._cache.move_to_end(key)
                # Return a copy to avoid external accidental mutation
                return self._cache[key].copy()
            self._misses += 1
            return None

    def put(self, key: str, df: pd.DataFrame) -> None:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = df.copy()
            self._timestamps[key] = datetime.now(timezone.utc)
            while len(self._cache) > self._max_items:
                oldest_key, _ = self._cache.popitem(last=False)
                self._timestamps.pop(oldest_key, None)

    def invalidate(self, key: Optional[str] = None) -> None:
        with self._lock:
            if key:
                self._cache.pop(key, None)
                self._timestamps.pop(key, None)
            else:
                self._cache.clear()
                self._timestamps.clear()

    def get_stats(self) -> CacheStats:
        with self._lock:
            total_bytes = sum(df.memory_usage(deep=True).sum() for df in self._cache.values())
            mb = total_bytes / (1024 * 1024)
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                current_size=len(self._cache),
                max_size=self._max_items,
                estimated_memory_mb=round(mb, 2),
            )
