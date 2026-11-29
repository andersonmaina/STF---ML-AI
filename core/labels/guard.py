"""
Label-Feature Separation Guard.
Labels use future forward data by mathematical design (e.g. forward returns, triple-barrier exits).
Therefore, they must NEVER be allowed to leak into feature sets or be used as predictors.
This module strictly audits and enforces the separation in code.
"""

from typing import List, Set
import pandas as pd
from core.logging import log_bus, LogLevel


class LabelContaminationError(Exception):
    """Raised when label or target columns are detected inside a feature matrix."""
    pass


# Reserved label-specific column names
RESERVED_LABEL_COLUMNS: Set[str] = {
    "label",
    "target",
    "pnl_r",
    "exit_price",
    "exit_reason",
    "bars_to_exit",
    "future_return",
    "future_close",
    "forward_return",
    "y",
    "target_class",
}


class LabelLeakageGuard:
    """Enforces strict isolation between feature inputs and future target labels."""

    @staticmethod
    def audit_feature_columns(feature_cols: List[str]) -> None:
        """Reject any feature list that includes reserved label/target column names."""
        for col in feature_cols:
            lower = col.lower().strip()
            if lower in RESERVED_LABEL_COLUMNS or "future_" in lower or "forward_" in lower:
                raise LabelContaminationError(
                    f"Label Contamination Detected! Column '{col}' is a future label target "
                    f"and must never be present in the feature matrix X!"
                )

    @staticmethod
    def verify_split_isolation(X: pd.DataFrame, y: pd.Series) -> None:
        """Verify that y column is not duplicated or disguised inside X."""
        LabelLeakageGuard.audit_feature_columns(list(X.columns))

        if y.name and y.name in X.columns:
            raise LabelContaminationError(f"Target column '{y.name}' found in feature matrix X!")

        # Correlation check: reject any feature having correlation == 1.0 with target
        # (which would indicate a disguised forward label)
        for col in X.columns:
            if pd.api.types.is_numeric_dtype(X[col]) and pd.api.types.is_numeric_dtype(y):
                corr = X[col].corr(y)
                if abs(corr) >= 0.9999:
                    raise LabelContaminationError(
                        f"Perfect correlation detected between feature '{col}' and target ({corr:.4f}). "
                        f"Blocked potential lookahead contamination."
                    )
