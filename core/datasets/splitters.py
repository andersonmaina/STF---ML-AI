"""
Time-Ordered Splitters with Purge and Embargo Gaps.
Strict Rule: Splits are ALWAYS strictly time-ordered (no random shuffle).
Includes an embargo/purge gap between train and test/validation sets to prevent
overlapping label leakage (where a label computed on bar t spans t..t+k).
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import pandas as pd
from core.logging import log_bus, LogLevel


@dataclass
class DatasetSplits:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: Optional[pd.DataFrame]
    y_val: Optional[pd.Series]
    X_test: pd.DataFrame
    y_test: pd.Series
    train_indices: Tuple[int, int]
    val_indices: Optional[Tuple[int, int]]
    test_indices: Tuple[int, int]
    embargo_bars: int


class TimeSplitter:
    """Performs strictly chronological train/val/test splits with embargo buffer."""

    @staticmethod
    def split(
        X: pd.DataFrame,
        y: pd.Series,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        embargo_bars: int = 50,
    ) -> DatasetSplits:
        n = len(X)
        if n != len(y):
            raise ValueError(f"X (len {n}) and y (len {len(y)}) must have identical lengths")

        if not (X.index == y.index).all():
            raise ValueError("X and y must share the identical time index")

        # Normalize ratios
        total_ratio = train_ratio + val_ratio + test_ratio
        r_train = train_ratio / total_ratio
        r_val = val_ratio / total_ratio

        # Determine split points
        train_end = int(n * r_train)
        # Apply embargo gap between Train and Val: skip embargo_bars
        val_start = min(n, train_end + embargo_bars)
        val_end = min(n, val_start + int(n * r_val))

        # Apply embargo gap between Val and Test: skip embargo_bars
        test_start = min(n, val_end + embargo_bars)
        test_end = n

        # Train slices
        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]

        # Validation slices
        if val_start < val_end:
            X_val = X.iloc[val_start:val_end]
            y_val = y.iloc[val_start:val_end]
            val_idx = (val_start, val_end)
        else:
            X_val, y_val, val_idx = None, None, None

        # Test slices
        if test_start < test_end:
            X_test = X.iloc[test_start:test_end]
            y_test = y.iloc[test_start:test_end]
        else:
            # Fallback if dataset is very small
            test_start = max(val_end, train_end)
            X_test = X.iloc[test_start:]
            y_test = y.iloc[test_start:]

        test_idx = (test_start, test_end)

        log_bus.log(
            stage="time_splitter",
            message=(
                f"Split dataset (N={n}): Train={len(X_train)} bars, "
                f"Embargo={embargo_bars} bars, "
                f"Val={len(X_val) if X_val is not None else 0} bars, "
                f"Test={len(X_test)} bars"
            ),
            row_count=n,
            train_rows=len(X_train),
            test_rows=len(X_test),
        )

        return DatasetSplits(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            train_indices=(0, train_end),
            val_indices=val_idx,
            test_indices=test_idx,
            embargo_bars=embargo_bars,
        )
