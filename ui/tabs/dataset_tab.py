"""
Dataset Builder Tab.
Allows:
- Feature checklist selection
- Time-ordered split configuration (Train / Validation / Test ratios)
- Embargo gap slider (preventing overlap leakage)
- Feature scaling options (Robust, Standard, MinMax)
- Collinearity correlation filter threshold
- "Build Dataset" execution button
- Summary cards and prepared dataset inspection table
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


class DatasetTab(ctk.CTkFrame):
    """Tab for assembling feature-matrix X and target y with time-ordered splits."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._check_vars = {}
        self._build_ui()
        self._populate_features()

    def _build_ui(self):
        # Header toolbar
        toolbar = ctk.CTkFrame(self, fg_color=COLORS["surface"])
        toolbar.pack(fill="x", padx=10, pady=(10, 5))

        title = ctk.CTkLabel(toolbar, text="Dataset Assembly & Time-Ordered Splits", font=FONTS["title"], text_color=COLORS["text"])
        title.pack(side="left", padx=15, pady=10)

        self.btn_build = ctk.CTkButton(
            toolbar,
            text="Build Dataset (Leakage-Free)",
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            font=FONTS["body_bold"],
            command=self._build_dataset,
        )
        self.btn_build.pack(side="right", padx=15, pady=10)

        # Main Split
        split = ctk.CTkFrame(self, fg_color="transparent")
        split.pack(fill="both", expand=True, padx=10, pady=5)

        # Left Column: Features Checklist & Split Parameters
        left_col = ctk.CTkFrame(split, fg_color=COLORS["surface"], width=460)
        left_col.pack(side="left", fill="both", padx=(0, 5), pady=5)
        left_col.pack_propagate(False)

        ctk.CTkLabel(left_col, text="Select Features to Include", font=FONTS["header"], text_color=COLORS["accent"]).pack(anchor="w", padx=15, pady=(10, 5))

        # Scrollable checklist for features
        self.scroll_features = ctk.CTkScrollableFrame(left_col, fg_color=COLORS["surface_variant"], height=160)
        self.scroll_features.pack(fill="x", padx=15, pady=5)

        # Split Parameters Box
        ctk.CTkLabel(left_col, text="Chronological Splits & Embargo", font=FONTS["header"], text_color=COLORS["accent"]).pack(anchor="w", padx=15, pady=(10, 5))

        params_box = ctk.CTkFrame(left_col, fg_color=COLORS["surface_variant"])
        params_box.pack(fill="x", padx=15, pady=5)

        # Train Ratio
        ctk.CTkLabel(params_box, text="Train Ratio:").grid(row=0, column=0, sticky="w", padx=10, pady=4)
        self.entry_train_ratio = ctk.CTkEntry(params_box, width=80)
        self.entry_train_ratio.insert(0, "0.70")
        self.entry_train_ratio.grid(row=0, column=1, sticky="w", padx=10, pady=4)

        # Validation Ratio
        ctk.CTkLabel(params_box, text="Val Ratio:").grid(row=1, column=0, sticky="w", padx=10, pady=4)
        self.entry_val_ratio = ctk.CTkEntry(params_box, width=80)
        self.entry_val_ratio.insert(0, "0.15")
        self.entry_val_ratio.grid(row=1, column=1, sticky="w", padx=10, pady=4)

        # Embargo Bars
        ctk.CTkLabel(params_box, text="Embargo Gap (Bars):").grid(row=2, column=0, sticky="w", padx=10, pady=4)
        self.entry_embargo = ctk.CTkEntry(params_box, width=80)
        self.entry_embargo.insert(0, "50")
        self.entry_embargo.grid(row=2, column=1, sticky="w", padx=10, pady=4)

        # Feature Scaler
        ctk.CTkLabel(params_box, text="Scaler (Train only):").grid(row=3, column=0, sticky="w", padx=10, pady=4)
        self.combo_scaler = ctk.CTkComboBox(params_box, values=["robust", "standard", "minmax"])
        self.combo_scaler.set("robust")
        self.combo_scaler.grid(row=3, column=1, sticky="w", padx=10, pady=4)

        # Correlation Threshold
        ctk.CTkLabel(params_box, text="Collinear Filter:").grid(row=4, column=0, sticky="w", padx=10, pady=4)
        self.entry_corr = ctk.CTkEntry(params_box, width=80)
        self.entry_corr.insert(0, "0.95")
        self.entry_corr.grid(row=4, column=1, sticky="w", padx=10, pady=4)

        # Right Column: Split Breakdown & Table Preview
        right_col = ctk.CTkFrame(split, fg_color=COLORS["surface"])
        right_col.pack(side="right", fill="both", expand=True, padx=(5, 0), pady=5)

        ctk.CTkLabel(right_col, text="Prepared Dataset Summary", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=15, pady=(10, 5))

        # Cards for split sizes
        cards = ctk.CTkFrame(right_col, fg_color="transparent")
        cards.pack(fill="x", padx=10, pady=5)

        self.card_train = self._create_card(cards, "Train Bars", "0")
        self.card_train.pack(side="left", fill="x", expand=True, padx=4)

        self.card_embargo = self._create_card(cards, "Embargo Gap", "50")
        self.card_embargo.pack(side="left", fill="x", expand=True, padx=4)

        self.card_val = self._create_card(cards, "Validation Bars", "0")
        self.card_val.pack(side="left", fill="x", expand=True, padx=4)

        self.card_test = self._create_card(cards, "Test (OOS) Bars", "0")
        self.card_test.pack(side="left", fill="x", expand=True, padx=4)

        # Hash and metadata
        self.lbl_hash = ctk.CTkLabel(right_col, text="Dataset Hash: Not Built Yet", font=FONTS["small"], text_color=COLORS["text_muted"])
        self.lbl_hash.pack(anchor="w", padx=15, pady=2)

        # Embedded Correlation Heatmap
        chart_frame = ctk.CTkFrame(right_col, fg_color=COLORS["surface_variant"], height=180)
        chart_frame.pack(fill="x", padx=10, pady=5)
        chart_frame.pack_propagate(False)
        self.chart = EmbeddedChart(chart_frame, figsize=(5.5, 2.2))

        # Features Preview Table
        ctk.CTkLabel(right_col, text="Scaled Features Preview (X_train)", font=FONTS["body_bold"]).pack(anchor="w", padx=15, pady=(10, 2))

        table_frame = ctk.CTkFrame(right_col, fg_color=COLORS["surface_variant"])
        table_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self.tree = ttk.Treeview(table_frame, show="headings")
        self.tree.pack(fill="both", expand=True, padx=5, pady=5)

    def _create_card(self, parent, title: str, value: str):
        card = ctk.CTkFrame(parent, fg_color=COLORS["surface_variant"])
        ctk.CTkLabel(card, text=title, font=FONTS["small"], text_color=COLORS["text_muted"]).pack(pady=(6, 1))
        lbl = ctk.CTkLabel(card, text=value, font=FONTS["header"], text_color=COLORS["accent"])
        lbl.pack(pady=(0, 6))
        card.lbl_val = lbl
        return card

    def _populate_features(self):
        for widget in self.scroll_features.winfo_children():
            widget.destroy()

        specs = feature_registry.list_specs()
        default_names = {f.name for f in app_state.preset.default_features}

        self._check_vars = {}
        for spec in specs:
            var = ctk.BooleanVar(value=(spec.name in default_names))
            self._check_vars[spec.name] = var
            cb = ctk.CTkCheckBox(self.scroll_features, text=f"{spec.name} ({spec.category})", variable=var)
            cb.pack(anchor="w", padx=5, pady=3)

    def _build_dataset(self):
        df = app_state.raw_df
        if df is None or df.empty:
            messagebox.showwarning("Notice", "Please load or generate data in the Data tab first.")
            return

        selected_feats = [name for name, var in self._check_vars.items() if var.get()]
        if not selected_feats:
            messagebox.showerror("Error", "Please select at least one feature.")
            return

        try:
            self.btn_build.configure(state="disabled", text="Building Dataset...")

            feat_configs = [FeatureConfig(name=name, params={}) for name in selected_feats]
            train_r = float(self.entry_train_ratio.get())
            val_r = float(self.entry_val_ratio.get())
            emb = int(self.entry_embargo.get())
            scaler_t = self.combo_scaler.get()
            corr_th = float(self.entry_corr.get())

            ds_config = DatasetConfig(
                features=feat_configs,
                label=app_state.preset.default_label,
                split_type=SplitType.RATIO,
                train_ratio=train_r,
                val_ratio=val_r,
                test_ratio=1.0 - train_r - val_r,
                embargo_bars=emb,
                scale_features=True,
                scaler_type=scaler_t,
                correlation_threshold=corr_th,
            )

            builder = DatasetBuilder(ds_config)
            prepared = builder.build(df)
            app_state.set_prepared_dataset(prepared)

            # Update UI Cards
            splits = prepared.splits
            self.card_train.lbl_val.configure(text=f"{len(splits.X_train):,}")
            self.card_embargo.lbl_val.configure(text=f"{splits.embargo_bars}")
            self.card_val.lbl_val.configure(text=f"{len(splits.X_val):,}" if splits.X_val is not None else "0")
            self.card_test.lbl_val.configure(text=f"{len(splits.X_test):,}")
            self.lbl_hash.configure(text=f"Dataset Config Hash: {prepared.config_hash} | Features: {len(prepared.feature_names)}")

            # Plot Correlation Heatmap
            self.chart.plot_correlation_heatmap(splits.X_train.corr())

            # Update preview table
            self.tree.delete(*self.tree.get_children())
            display_cols = list(splits.X_train.columns[:6])
            self.tree["columns"] = ["Timestamp"] + display_cols
            self.tree.heading("Timestamp", text="Timestamp")
            self.tree.column("Timestamp", width=130)

            for col in display_cols:
                self.tree.heading(col, text=col)
                self.tree.column(col, width=100, anchor="center")

            for ts, row in splits.X_train.head(15).iterrows():
                ts_str = ts.strftime("%Y-%m-%d %H:%M") if hasattr(ts, "strftime") else str(ts)
                vals = [ts_str] + [f"{row[c]:.3f}" for c in display_cols]
                self.tree.insert("", "end", values=vals)

            messagebox.showinfo("Success", f"Dataset built successfully! Config Hash: {prepared.config_hash}")

        except Exception as e:
            messagebox.showerror("Build Error", f"Failed to build dataset: {e}")
        finally:
            self.btn_build.configure(state="normal", text="Build Dataset (Leakage-Free)")
