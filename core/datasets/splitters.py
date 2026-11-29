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
        if total_ratio <= 0:
            train_ratio, val_ratio, test_ratio = 0.70, 0.15, 0.15
            total_ratio = 1.0

        r_train = train_ratio / total_ratio
        r_val = val_ratio / total_ratio
        r_test = test_ratio / total_ratio

        if n == 0:
            empty_df = X.iloc[0:0]
            empty_s = y.iloc[0:0]
            return DatasetSplits(
                X_train=empty_df,
                y_train=empty_s,
                X_val=None,
                y_val=None,
                X_test=empty_df,
                y_test=empty_s,
                train_indices=(0, 0),
                val_indices=None,
                test_indices=(0, 0),
                embargo_bars=0,
            )

        # Allocate target sample counts — guarantee test has at least 1 sample if n >= 2
        n_test = max(1, int(round(n * r_test))) if n >= 2 else 1
        n_train = max(1, int(round(n * r_train))) if n >= 2 else 1

        if n_train + n_test > n:
            n_train = max(1, n - n_test)

        headroom = max(0, n - n_train - n_test)

        if r_val > 0 and headroom > 0:
            # We have headroom to allocate to validation and embargo gaps
            # Share headroom: up to 1/3 each for emb1, val, emb2
            max_emb = headroom // 3
            eff_emb = min(embargo_bars, max_emb)
            val_bars = max(0, headroom - 2 * eff_emb)

            train_end = n_train
            val_start = train_end + eff_emb
            val_end = val_start + val_bars
            test_start = max(val_end + eff_emb, n - n_test)
            test_end = n

            if val_start < val_end:
                X_val = X.iloc[val_start:val_end]
                y_val = y.iloc[val_start:val_end]
                val_idx = (val_start, val_end)
            else:
                X_val, y_val, val_idx = None, None, None
                test_start = max(train_end + min(embargo_bars, headroom), n - n_test)
                test_end = n
        else:
            eff_emb = min(embargo_bars, headroom)
            train_end = n_train
            test_start = max(train_end + eff_emb, n - n_test)
            test_end = n
            X_val, y_val, val_idx = None, None, None

        # Final guarantee: test_start strictly before test_end
        if test_start >= test_end:
            test_start = max(0, test_end - n_test)
        if train_end > test_start:
            train_end = max(1, test_start)

        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]
        X_test = X.iloc[test_start:test_end]
        y_test = y.iloc[test_start:test_end]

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
