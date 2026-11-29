"""
Feature Selection and Correlation Filtering.
Drops redundant features with pairwise correlation higher than threshold.
"""

from typing import List, Tuple
import numpy as np
import pandas as pd
from core.logging import log_bus


class CorrelationFilter:
    """Filters out collinear features based on pairwise absolute correlation."""

    @staticmethod
    def filter(
        df_features: pd.DataFrame,
        threshold: float = 0.95,
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Calculates correlation matrix and drops features exceeding threshold.
        Returns (filtered_df, dropped_columns).
        """
        if df_features.empty or len(df_features.columns) <= 1:
            return df_features, []

        corr_matrix = df_features.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

        to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
        filtered_df = df_features.drop(columns=to_drop)

        if to_drop:
            log_bus.log(
                "correlation_filter",
                f"Dropped {len(to_drop)} collinear features (threshold > {threshold}): {to_drop}",
                dropped_count=len(to_drop),
            )

        return filtered_df, to_drop
