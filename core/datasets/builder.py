"""
Dataset Builder.
Orchestrates:
1. Feature extraction (built-ins, formulas, plugins)
2. Label generation (fixed horizon or triple barrier)
3. Label-Feature isolation check (verifies no lookahead targets leak into X)
4. NaN dropping & alignment
5. Feature selection (correlation filter)
6. Time-ordered train/val/test splitting with embargo gaps
7. Train-only feature scaling
8. Config hashing for full reproducibility
"""

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Dict, List, Optional
import pandas as pd

from core.config import DatasetConfig, LabelType
from core.datasets.scalers import get_scaler, FeatureScaler
from core.datasets.selection import CorrelationFilter
from core.datasets.splitters import TimeSplitter, DatasetSplits
from core.features.registry import feature_registry
from core.labels.fixed_horizon import FixedHorizonLabeler
from core.labels.triple_barrier import TripleBarrierLabeler
from core.labels.guard import LabelLeakageGuard
from core.logging import log_bus, LogLevel


@dataclass
class PreparedDataset:
    splits: DatasetSplits
    feature_names: List[str]
    scaler: FeatureScaler
    config_hash: str
    metadata: Dict[str, Any]
    full_labeled_df: pd.DataFrame


class DatasetBuilder:
    """Builds clean, leakage-free datasets from OHLC data and configs."""

    def __init__(self, config: DatasetConfig):
        self.config = config

    def _compute_config_hash(self) -> str:
        s = json.dumps(self.config.model_dump(), sort_keys=True)
        return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

    def build(self, df_raw: pd.DataFrame) -> PreparedDataset:
        log_bus.log("dataset_builder", f"Starting dataset build on {len(df_raw)} bars", row_count=len(df_raw))

        # 1. Compute features
        feature_frames = []
        for feat_cfg in self.config.features:
            if not feat_cfg.enabled:
                continue
            f_df = feature_registry.compute_feature(
                df=df_raw,
                name=feat_cfg.name,
                params=feat_cfg.params,
                formula=feat_cfg.formula,
            )
            feature_frames.append(f_df)

        if not feature_frames:
            # Fallback to minimal default feature if none specified
            f_df = feature_registry.compute_feature(df_raw, "rsi", {"period": 14})
            feature_frames.append(f_df)

        X_all = pd.concat(feature_frames, axis=1)

        # 2. Compute labels
        lbl_cfg = self.config.label
        if lbl_cfg.label_type == LabelType.FIXED_HORIZON:
            labeler = FixedHorizonLabeler(lbl_cfg.fixed_horizon)
            lbl_res = labeler.compute(df_raw)
        else:
            labeler = TripleBarrierLabeler(lbl_cfg.triple_barrier)
            lbl_res = labeler.compute(df_raw)

        y_all = lbl_res.df["label"]

        # 3. Label-Feature Isolation Check
        LabelLeakageGuard.audit_feature_columns(list(X_all.columns))

        # 4. Combine and clean
        combined = pd.concat([X_all, lbl_res.df], axis=1)
        if self.config.drop_na:
            clean_mask = ~(X_all.isna().any(axis=1) | y_all.isna())
            # Also exclude incomplete timeout buffer bars at the tail
            if "exit_reason" in combined.columns:
                clean_mask = clean_mask & (combined["exit_reason"] != "incomplete") & (combined["exit_reason"] != "nan")
            combined = combined[clean_mask]

        X_clean = combined[X_all.columns]
        y_clean = combined["label"]

        if len(X_clean) == 0:
            raise ValueError(
                "Dataset has 0 valid bars after dropping NaNs and incomplete labels. "
                "Ensure your input dataset has enough bars (at least 200 bars recommended)."
            )

        # 5. Correlation Filter
        dropped_cols = []
        if self.config.correlation_threshold and self.config.correlation_threshold < 1.0:
            X_clean, dropped_cols = CorrelationFilter.filter(
                X_clean,
                threshold=self.config.correlation_threshold,
            )

        feature_names = list(X_clean.columns)

        # 6. Time-Ordered Split
        splits = TimeSplitter.split(
            X=X_clean,
            y=y_clean,
            train_ratio=self.config.train_ratio,
            val_ratio=self.config.val_ratio,
            test_ratio=self.config.test_ratio,
            embargo_bars=self.config.embargo_bars,
        )

        # 7. Train-Only Feature Scaling
        scaler = get_scaler(self.config.scaler_type)
        if self.config.scale_features:
            scaler.fit(splits.X_train)
            scaled_X_train = scaler.transform(splits.X_train)
            scaled_X_val = scaler.transform(splits.X_val) if splits.X_val is not None else None
            scaled_X_test = scaler.transform(splits.X_test)

            splits = DatasetSplits(
                X_train=scaled_X_train,
                y_train=splits.y_train,
                X_val=scaled_X_val,
                y_val=splits.y_val,
                X_test=scaled_X_test,
                y_test=splits.y_test,
                train_indices=splits.train_indices,
                val_indices=splits.val_indices,
                test_indices=splits.test_indices,
                embargo_bars=splits.embargo_bars,
            )

        config_hash = self._compute_config_hash()
        metadata = {
            "total_bars_input": len(df_raw),
            "clean_bars": len(X_clean),
            "features_count": len(feature_names),
            "dropped_correlated": dropped_cols,
            "label_distribution": lbl_res.distribution,
            "config_hash": config_hash,
        }

        log_bus.log("dataset_builder", f"Dataset build complete. Hash={config_hash}", **metadata)

        return PreparedDataset(
            splits=splits,
            feature_names=feature_names,
            scaler=scaler,
            config_hash=config_hash,
            metadata=metadata,
            full_labeled_df=combined,
        )
