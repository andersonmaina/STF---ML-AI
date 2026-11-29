"""
Dataset Builder Tab.
Clean iOS / Meta design:
- Feature checklist selection with category groupings
- Chronological train/validation/test split ratios
- Embargo gap configuration (lookahead prevention)
- Scaler selection (Robust, Standard, MinMax) fit only on train split
- Pairwise collinearity threshold filter
- Embedded correlation matrix heatmap
- Informative tooltips on all controls
"""

import threading
import tkinter as tk
from tkinter import ttk, messagebox
import customtkinter as ctk
import pandas as pd

from core.config import DatasetConfig, FeatureConfig, SplitType
from core.datasets.builder import DatasetBuilder
from core.features.registry import feature_registry
from core.logging import log_bus, LogLevel
from ui.charts import EmbeddedChart
from ui.state import app_state
from ui.theme import COLORS, FONTS
from ui.tooltip import add_tooltip


class DatasetTab(ctk.CTkFrame):
    """Tab for assembling feature-matrix X and target y with time-ordered splits."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._check_vars = {}
        self._build_ui()
        self._populate_features()

    def _build_ui(self):
        # Header toolbar
        toolbar = ctk.CTkFrame(self, fg_color=COLORS["surface"], height=52)
        toolbar.pack(fill="x", padx=10, pady=(10, 6))
        toolbar.pack_propagate(False)

        title = ctk.CTkLabel(
            toolbar,
            text="Dataset Assembly & Splits",
            font=FONTS["title"],
            text_color=COLORS["text"],
        )
        title.pack(side="left", padx=16, pady=12)

        self.btn_build = ctk.CTkButton(
            toolbar,
            text="Build Dataset (Leakage-Free)",
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            font=FONTS["small_bold"],
            corner_radius=6,
            height=30,
            command=self._build_dataset,
        )
        self.btn_build.pack(side="right", padx=16, pady=10)
        add_tooltip(
            self.btn_build,
            "Aligns selected features with forward labels, applies time-ordered train/val/test splits, fits scaler strictly on train, and drops redundant collinear features.",
            title="Assemble Dataset",
        )

        # Main Split
        split = ctk.CTkFrame(self, fg_color="transparent")
        split.pack(fill="both", expand=True, padx=10, pady=(0, 6))

        # Left Column: Features Checklist & Split Parameters
        left_col = ctk.CTkFrame(
            split,
            fg_color=COLORS["surface"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=8,
            width=430,
        )
        left_col.pack(side="left", fill="both", padx=(0, 6), pady=0)
        left_col.pack_propagate(False)

        ctk.CTkLabel(left_col, text="Feature Matrix Checklist", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=16, pady=(12, 4))

        # Scrollable checklist for features
        self.scroll_features = ctk.CTkScrollableFrame(left_col, fg_color=COLORS["surface_variant"], corner_radius=6, height=160)
        self.scroll_features.pack(fill="x", padx=16, pady=4)
        add_tooltip(self.scroll_features, "Check features to include in the training dataset X matrix.", title="Feature Selection")

        # Split Parameters Box
        ctk.CTkLabel(left_col, text="Chronological Splits & Embargo", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=16, pady=(10, 4))

        params_box = ctk.CTkFrame(left_col, fg_color=COLORS["surface_variant"], corner_radius=6)
        params_box.pack(fill="x", padx=16, pady=4)

        # Train Ratio
        ctk.CTkLabel(params_box, text="Train Ratio:", font=FONTS["small"]).grid(row=0, column=0, sticky="w", padx=12, pady=4)
        self.entry_train_ratio = ctk.CTkEntry(params_box, width=80)
        self.entry_train_ratio.insert(0, "0.70")
        self.entry_train_ratio.grid(row=0, column=1, sticky="w", padx=12, pady=4)
        add_tooltip(self.entry_train_ratio, "Proportion of oldest chronological bars reserved strictly for training (default 0.70).", title="Train Split Ratio")

        # Validation Ratio
        ctk.CTkLabel(params_box, text="Validation Ratio:", font=FONTS["small"]).grid(row=1, column=0, sticky="w", padx=12, pady=4)
        self.entry_val_ratio = ctk.CTkEntry(params_box, width=80)
        self.entry_val_ratio.insert(0, "0.15")
        self.entry_val_ratio.grid(row=1, column=1, sticky="w", padx=12, pady=4)
        add_tooltip(self.entry_val_ratio, "Proportion of bars reserved for hyperparameter tuning & validation (default 0.15).", title="Validation Split Ratio")

        # Embargo Bars
        ctk.CTkLabel(params_box, text="Embargo Gap (Bars):", font=FONTS["small"]).grid(row=2, column=0, sticky="w", padx=12, pady=4)
        self.entry_embargo = ctk.CTkEntry(params_box, width=80)
        self.entry_embargo.insert(0, "50")
        self.entry_embargo.grid(row=2, column=1, sticky="w", padx=12, pady=4)
        add_tooltip(self.entry_embargo, "Bars purged between train, validation, and test splits to prevent multi-bar label overlap leakage.", title="Embargo Gap")

        # Scaler
        ctk.CTkLabel(params_box, text="Feature Scaler:", font=FONTS["small"]).grid(row=3, column=0, sticky="w", padx=12, pady=4)
        self.combo_scaler = ctk.CTkComboBox(params_box, values=["robust", "standard", "minmax", "none"], width=120)
        self.combo_scaler.set("robust")
        self.combo_scaler.grid(row=3, column=1, sticky="w", padx=12, pady=4)
        add_tooltip(self.combo_scaler, "Robust scaler uses median and IQR, preventing outlier distortion and fit strictly on train split.", title="Feature Scaler")

        # Correlation Threshold
        ctk.CTkLabel(params_box, text="Max Correlation:", font=FONTS["small"]).grid(row=4, column=0, sticky="w", padx=12, pady=4)
        self.entry_corr_th = ctk.CTkEntry(params_box, width=80)
        self.entry_corr_th.insert(0, "0.85")
        self.entry_corr_th.grid(row=4, column=1, sticky="w", padx=12, pady=4)
        add_tooltip(self.entry_corr_th, "Features with absolute pairwise correlation above this threshold are automatically pruned.", title="Collinearity Pruning")

        # Right Column: Summary Cards & Correlation Heatmap
        right_col = ctk.CTkFrame(
            split,
            fg_color=COLORS["surface"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=8,
        )
        right_col.pack(side="right", fill="both", expand=True, padx=0, pady=0)

        ctk.CTkLabel(right_col, text="Dataset Configuration Summary", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=16, pady=(12, 4))

        # Dataset Stats Cards
        cards_frame = ctk.CTkFrame(right_col, fg_color="transparent")
        cards_frame.pack(fill="x", padx=12, pady=4)

        self.card_train = self._create_card(cards_frame, "Training Set", "0 bars", "0 features")
        self.card_train.pack(side="left", fill="x", expand=True, padx=4)

        self.card_val = self._create_card(cards_frame, "Validation Set", "0 bars", "Purged: 0")
        self.card_val.pack(side="left", fill="x", expand=True, padx=4)

        self.card_test = self._create_card(cards_frame, "Test Set (OOS)", "0 bars", "Untouched")
        self.card_test.pack(side="left", fill="x", expand=True, padx=4)

        # Embedded Correlation Heatmap Chart
        chart_frame = ctk.CTkFrame(right_col, fg_color=COLORS["surface_variant"], corner_radius=6)
        chart_frame.pack(fill="both", expand=True, padx=12, pady=(4, 12))
        self.chart = EmbeddedChart(chart_frame, figsize=(6.5, 3.2))

    def _create_card(self, parent, title: str, main_val: str, sub_val: str):
        card = ctk.CTkFrame(parent, fg_color=COLORS["surface_variant"], corner_radius=6)
        ctk.CTkLabel(card, text=title, font=FONTS["small"], text_color=COLORS["text_muted"]).pack(pady=(8, 1))
        lbl_val = ctk.CTkLabel(card, text=main_val, font=FONTS["header"], text_color=COLORS["primary"])
        lbl_val.pack(pady=(0, 2))
        lbl_sub = ctk.CTkLabel(card, text=sub_val, font=FONTS["small"], text_color=COLORS["text_muted"])
        lbl_sub.pack(pady=(0, 8))
        card.lbl_val = lbl_val
        card.lbl_sub = lbl_sub
        return card

    def _populate_features(self):
        default_selected = {"rsi", "atr", "ema_20", "returns", "candle_body", "hour_of_day"}
        specs = feature_registry.list_specs()

        for spec in specs:
            var = ctk.BooleanVar(value=(spec.name in default_selected))
            chk = ctk.CTkCheckBox(self.scroll_features, text=f"{spec.name} ({spec.category})", variable=var, font=FONTS["small"])
            chk.pack(anchor="w", padx=10, pady=2)
            self._check_vars[spec.name] = var

    def _build_dataset(self):
        raw_df = app_state.raw_df
        if raw_df is None:
            messagebox.showwarning("Notice", "Please load market data in the Data tab first.")
            return

        selected_features = [name for name, var in self._check_vars.items() if var.get()]
        if not selected_features:
            messagebox.showwarning("Notice", "Select at least one feature to include in the dataset.")
            return

        self.btn_build.configure(state="disabled", text="Assembling...")

        try:
            tr_ratio = float(self.entry_train_ratio.get())
            val_ratio = float(self.entry_val_ratio.get())
            embargo = int(self.entry_embargo.get())
            scaler = self.combo_scaler.get()
            corr_th = float(self.entry_corr_th.get())

            feat_configs = [FeatureConfig(name=f) for f in selected_features]

            ds_config = DatasetConfig(
                features=feat_configs,
                label=app_state.preset.default_label,
                train_ratio=tr_ratio,
                val_ratio=val_ratio,
                test_ratio=1.0 - tr_ratio - val_ratio,
                embargo_bars=embargo,
                scaler=scaler if scaler != "none" else None,
                correlation_threshold=corr_th,
            )

            builder = DatasetBuilder(ds_config)
            prepared = builder.build(raw_df)
            app_state.set_prepared_dataset(prepared)

            # Update UI cards
            n_tr = len(prepared.splits.X_train)
            n_val = len(prepared.splits.X_val) if prepared.splits.X_val is not None else 0
            n_te = len(prepared.splits.X_test)
            n_cols = len(prepared.feature_names)

            self.card_train.lbl_val.configure(text=f"{n_tr:,} bars")
            self.card_train.lbl_sub.configure(text=f"{n_cols} active features")

            self.card_val.lbl_val.configure(text=f"{n_val:,} bars")
            self.card_val.lbl_sub.configure(text=f"Purged: {embargo} bars")

            self.card_test.lbl_val.configure(text=f"{n_te:,} bars")
            self.card_test.lbl_sub.configure(text="Untouched holdout")

            # Plot Correlation Heatmap
            corr_df = prepared.splits.X_train.corr()
            self.chart.plot_correlation_heatmap(corr_df)

            messagebox.showinfo(
                "Dataset Ready",
                f"Dataset assembled successfully!\n\nTrain: {n_tr:,} bars\nValidation: {n_val:,} bars\nTest: {n_te:,} bars\nFeatures: {n_cols} columns\nHash: {prepared.config_hash[:10]}",
            )
        except Exception as e:
            messagebox.showerror("Build Error", f"Dataset build failed: {e}")
        finally:
            self.btn_build.configure(state="normal", text="Build Dataset (Leakage-Free)")
