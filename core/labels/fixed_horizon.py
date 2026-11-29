"""
Fixed Horizon Labeling Engine.
Computes forward returns and classification labels after N bars:
- Binary Direction: 1 (Up), 0 or -1 (Down)
- Regression Target: Future return over horizon bars
- Multi-class with Dead Zone: 1 (Up > threshold), -1 (Down < -threshold), 0 (Flat)
"""

from typing import Dict
import numpy as np
import pandas as pd

from core.config import FixedHorizonConfig
from core.labels.base import LabelResult
from core.logging import log_bus, LogLevel


class FixedHorizonLabeler:
    """Computes fixed-horizon forward labels."""

    def __init__(self, config: FixedHorizonConfig):
        self.config = config

    def create_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convenience alias returning the labeled DataFrame directly."""
        return self.compute(df).df

    def compute(self, df: pd.DataFrame) -> LabelResult:
        h = self.config.horizon_bars
        target_col = self.config.target_column
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataframe")

        future_price = df[target_col].shift(-h)
        future_return = (future_price - df[target_col]) / df[target_col]

        out_df = pd.DataFrame(index=df.index)
        out_df["future_return"] = future_return
        out_df["exit_price"] = future_price
        out_df["bars_to_exit"] = h

        if self.config.task == "regression":
            out_df["label"] = future_return
            out_df["exit_reason"] = "horizon"
            out_df["pnl_r"] = future_return

        elif self.config.task == "multiclass":
            # 1: Up, -1: Down, 0: Flat (within threshold_pct dead-zone)
            th = self.config.threshold_pct
            conditions = [future_return > th, future_return < -th]
            choices = [1, -1]
            out_df["label"] = np.select(conditions, choices, default=0)
            out_df["exit_reason"] = np.select([out_df["label"] == 1, out_df["label"] == -1], ["up", "down"], default="flat")
            out_df["pnl_r"] = future_return

        else:  # binary classification
            out_df["label"] = np.where(future_return > 0, 1, 0)
            out_df["exit_reason"] = np.where(out_df["label"] == 1, "up", "down")
            out_df["pnl_r"] = np.where(out_df["label"] == 1, 1.0, -1.0)

        # Drop the last h bars because future price is not yet available
        valid_mask = ~out_df["label"].isna()
        valid_labels = out_df.loc[valid_mask, "label"]

        counts = valid_labels.value_counts().to_dict()
        distribution = {str(k): int(v) for k, v in counts.items()}
        total = sum(distribution.values()) or 1
        class_balance = {k: round(v / total, 4) for k, v in distribution.items()}

        summary = f"Fixed Horizon (h={h}) labeled {total} bars. Distribution: {distribution}"
        log_bus.log("label_engine", summary, row_count=len(df), distribution=distribution)

        return LabelResult(
            df=out_df,
            distribution=distribution,
            class_balance=class_balance,
            summary=summary,
        )
