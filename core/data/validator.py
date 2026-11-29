"""
Data validation for trading dataframes.
Detects:
- Missing timestamps / time gaps exceeding expected timeframe step
- Duplicate timestamps
- Bad bars (High < Low, High < Open, High < Close, Low > Open, Low > Close)
- Non-positive prices or NaNs
"""

from datetime import timedelta
import pandas as pd
from core.data.base import ValidationResult, ValidationIssue
from core.logging import log_bus, LogLevel


TIMEFRAME_DELTAS = {
    "M1": timedelta(minutes=1),
    "M5": timedelta(minutes=5),
    "M15": timedelta(minutes=15),
    "M30": timedelta(minutes=30),
    "H1": timedelta(hours=1),
    "H4": timedelta(hours=4),
    "D1": timedelta(days=1),
}


class DataValidator:
    """Validates integrity of OHLCV data."""

    @staticmethod
    def validate(df: pd.DataFrame, timeframe: str = "M15") -> ValidationResult:
        if df.empty:
            return ValidationResult(is_valid=False, total_bars=0, summary="DataFrame is empty")

        required_cols = ["open", "high", "low", "close"]
        missing_cols = [c for c in required_cols if c not in df.columns]
        if missing_cols:
            return ValidationResult(
                is_valid=False,
                total_bars=len(df),
                issues=[ValidationIssue(issue_type="missing_columns", message=f"Missing required columns: {missing_cols}")],
                summary=f"Missing columns: {missing_cols}",
            )

        issues = []

        # 1. Check duplicate timestamps
        if not df.index.is_unique:
            dup_mask = df.index.duplicated(keep="first")
            dup_count = int(dup_mask.sum())
            issues.append(
                ValidationIssue(
                    issue_type="duplicate",
                    message=f"Found {dup_count} duplicate timestamps",
                    count=dup_count,
                    indices=list(df.index[dup_mask][:10]),
                )
            )

        # 2. Check NaNs
        nan_counts = df[required_cols].isna().sum().to_dict()
        total_nans = sum(nan_counts.values())
        if total_nans > 0:
            issues.append(
                ValidationIssue(
                    issue_type="nan_price",
                    message=f"Found NaN values in price columns: {nan_counts}",
                    count=total_nans,
                )
            )

        # 3. Check Bad Bars (High must be max, Low must be min)
        bad_high = (df["high"] < df["low"]) | (df["high"] < df["open"]) | (df["high"] < df["close"])
        bad_low = (df["low"] > df["open"]) | (df["low"] > df["close"])
        bad_bar_mask = bad_high | bad_low
        bad_bar_count = int(bad_bar_mask.sum())
        if bad_bar_count > 0:
            issues.append(
                ValidationIssue(
                    issue_type="bad_bar",
                    message=f"Found {bad_bar_count} invalid bars where High/Low violated bounds",
                    count=bad_bar_count,
                    indices=list(df.index[bad_bar_mask][:10]),
                )
            )

        # 4. Check negative or zero prices
        non_positive = (df["open"] <= 0) | (df["high"] <= 0) | (df["low"] <= 0) | (df["close"] <= 0)
        np_count = int(non_positive.sum())
        if np_count > 0:
            issues.append(
                ValidationIssue(
                    issue_type="negative_price",
                    message=f"Found {np_count} bars with non-positive price",
                    count=np_count,
                )
            )

        # 5. Check gaps (excluding standard weekend gap)
        expected_delta = TIMEFRAME_DELTAS.get(timeframe)
        if expected_delta and len(df) > 1 and isinstance(df.index, pd.DatetimeIndex):
            time_diffs = df.index.to_series().diff().dropna()
            # Flag gaps larger than 3 * expected delta (allowing weekend gaps if > 48h)
            gap_mask = (time_diffs > 3 * expected_delta) & (time_diffs < timedelta(hours=65))
            gap_count = int(gap_mask.sum())
            if gap_count > 0:
                issues.append(
                    ValidationIssue(
                        issue_type="gap",
                        message=f"Found {gap_count} unexpected time gaps (> 3 bars, excluding standard weekend)",
                        count=gap_count,
                    )
                )

        is_valid = len([i for i in issues if i.issue_type in ("bad_bar", "negative_price", "duplicate")]) == 0
        summary = "Data is valid" if is_valid else f"Data has {len(issues)} validation warning(s)/issue(s)"

        log_level = LogLevel.INFO if is_valid else LogLevel.WARNING
        log_bus.log(
            stage="data_validation",
            message=f"{summary} (total_bars={len(df)})",
            level=log_level,
            row_count=len(df),
            issues_count=len(issues),
        )

        return ValidationResult(is_valid=is_valid, total_bars=len(df), issues=issues, summary=summary)
