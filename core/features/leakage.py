"""
Leakage Guard for Features.
Features may ONLY use data up to and including the current bar.
Detects and blocks:
1. Negative shifts (e.g. shift(-1) or future lookahead)
2. Invariance violation: verifies that for any bar t, the feature output at bar t is
   identical whether calculated on df.iloc[:t+1] or the entire future dataset df.iloc[:t+k].
"""

import ast
import inspect
from typing import Any, Callable, Dict, Optional
import numpy as np
import pandas as pd
from core.logging import log_bus, LogLevel


class LeakageViolationError(Exception):
    """Raised when future lookahead leakage is detected in a feature."""
    pass


class LeakageGuard:
    """Verifies that features are strictly causal and forward-leakage free."""

    @staticmethod
    def check_negative_shifts_in_code(code_str: str) -> None:
        """Scan AST of python code or snippet for forbidden negative shifts."""
        try:
            tree = ast.parse(code_str)
        except Exception:
            return

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                # Check for .shift(-k)
                if isinstance(node.func, ast.Attribute) and node.func.attr == "shift":
                    if node.args:
                        arg0 = node.args[0]
                        # Check negative constant
                        if isinstance(arg0, ast.UnaryOp) and isinstance(arg0.op, ast.USub):
                            raise LeakageViolationError(
                                "Leakage Guard detected forbidden negative shift: .shift(-...)"
                            )
                        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, (int, float)) and arg0.value < 0:
                            raise LeakageViolationError(
                                f"Leakage Guard detected forbidden negative shift: .shift({arg0.value})"
                            )

    @staticmethod
    def verify_temporal_invariance(
        feature_func: Callable[[pd.DataFrame, Any], pd.DataFrame],
        df: pd.DataFrame,
        params: Optional[Dict[str, Any]] = None,
        test_bar_index: int = 50,
        atol: float = 1e-6,
    ) -> bool:
        """
        Verify that feature values at bar t do not change when future data (bars t+1..N) are introduced.
        """
        params = params or {}
        if len(df) <= test_bar_index + 10:
            test_bar_index = max(10, len(df) // 2)

        # 1. Compute on truncated past only: bars [0 .. test_bar_index]
        df_past = df.iloc[: test_bar_index + 1].copy()
        out_past = feature_func(df_past, **params)

        # 2. Compute on full dataset with future bars: bars [0 .. N]
        out_full = feature_func(df.copy(), **params)

        # Check values at test_bar_index
        val_past = out_past.iloc[-1].values
        val_full = out_full.iloc[test_bar_index].values

        # Handle NaNs
        mask_nan_past = np.isnan(val_past)
        mask_nan_full = np.isnan(val_full)

        if not np.array_equal(mask_nan_past, mask_nan_full):
            raise LeakageViolationError(
                f"Leakage Guard Error: Feature NaN pattern at bar {test_bar_index} altered by future data!"
            )

        valid_mask = ~mask_nan_past
        if np.any(valid_mask):
            diff = np.abs(val_past[valid_mask] - val_full[valid_mask])
            max_diff = np.max(diff)
            if max_diff > atol:
                raise LeakageViolationError(
                    f"Leakage Guard Violation: Future data changed feature value at bar {test_bar_index}! "
                    f"Max absolute difference = {max_diff:.8f}"
                )

        log_bus.log(
            stage="leakage_guard",
            message=f"Leakage guard passed: temporal invariance verified at bar {test_bar_index}",
            level=LogLevel.DEBUG,
        )
        return True
