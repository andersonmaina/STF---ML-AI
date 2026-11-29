"""
Features Tab.
Displays:
- Built-in & registered technical indicators
- Parameter inspection & live preview stats (NaNs, min, max, mean, std)
- CUSTOM INDICATOR CREATOR:
  1) Safe Formula Editor (whitelist AST parsing, syntax validation, leakage check)
  2) Python Snippet Editor (write custom python feature, automatic leakage guard audit,
     saves to plugins/features/<name>.py and hot-reloads instantly into registry!)
"""

import tkinter as tk
from tkinter import ttk, messagebox
import customtkinter as ctk
import pandas as pd

from core.features.formula import SafeFormulaEngine, FormulaSecurityError
from core.features.leakage import LeakageGuard, LeakageViolationError
from core.features.registry import feature_registry
from core.logging import log_bus, LogLevel
from ui.charts import EmbeddedChart
from ui.state import app_state
from ui.theme import COLORS, FONTS


class FeaturesTab(ctk.CTkFrame):
    """Tab for exploring built-in features and creating custom indicators."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._build_ui()
        self._refresh_feature_list()

    def _build_ui(self):
        # Header toolbar
        toolbar = ctk.CTkFrame(self, fg_color=COLORS["surface"])
        toolbar.pack(fill="x", padx=10, pady=(10, 5))

        title = ctk.CTkLabel(toolbar, text="Feature Engine & Custom Indicator Studio", font=FONTS["title"], text_color=COLORS["text"])
        title.pack(side="left", padx=15, pady=10)

        # Custom Indicator Creation Buttons
        btn_snippet = ctk.CTkButton(
            toolbar,
            text="+ New Python Plugin Indicator",
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            font=FONTS["body_bold"],
            command=self._open_snippet_editor,
        )
        btn_snippet.pack(side="right", padx=10, pady=10)

        btn_formula = ctk.CTkButton(
            toolbar,
            text="+ New Formula Indicator",
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            font=FONTS["body_bold"],
            command=self._open_formula_editor,
        )
        btn_formula.pack(side="right", padx=5, pady=10)

        # Main split container
        split_frame = ctk.CTkFrame(self, fg_color="transparent")
        split_frame.pack(fill="both", expand=True, padx=10, pady=5)

        # Left Column: Registered Features List
        left_col = ctk.CTkFrame(split_frame, fg_color=COLORS["surface"], width=460)
        left_col.pack(side="left", fill="both", padx=(0, 5), pady=5)
        left_col.pack_propagate(False)

        ctk.CTkLabel(left_col, text="Registered Features & Indicators", font=FONTS["header"], text_color=COLORS["accent"]).pack(anchor="w", padx=15, pady=(10, 5))

        list_frame = ctk.CTkFrame(left_col, fg_color=COLORS["surface_variant"])
        list_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self.tree = ttk.Treeview(list_frame, columns=("Name", "Category", "Description"), show="headings", height=12)
        self.tree.heading("Name", text="Feature")
        self.tree.heading("Category", text="Category")
        self.tree.heading("Description", text="Description")
        self.tree.column("Name", width=120)
        self.tree.column("Category", width=80)
        self.tree.column("Description", width=220)
        self.tree.pack(fill="both", expand=True, padx=5, pady=5)
        self.tree.bind("<<TreeviewSelect>>", self._on_select_feature)

        btn_reload = ctk.CTkButton(left_col, text="Hot-Reload Plugins", command=self._reload_plugins)
        btn_reload.pack(padx=10, pady=10, fill="x")

        # Right Column: Feature Preview & Statistics
        right_col = ctk.CTkFrame(split_frame, fg_color=COLORS["surface"])
        right_col.pack(side="right", fill="both", expand=True, padx=(5, 0), pady=5)

        ctk.CTkLabel(right_col, text="Feature Live Stats & Preview", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=15, pady=(10, 5))

        # Stats display cards
        stats_frame = ctk.CTkFrame(right_col, fg_color=COLORS["surface_variant"])
        stats_frame.pack(fill="x", padx=10, pady=5)

        self.lbl_feat_name = ctk.CTkLabel(stats_frame, text="Select an indicator to preview", font=FONTS["body_bold"])
        self.lbl_feat_name.pack(anchor="w", padx=15, pady=(10, 2))

        self.lbl_stats = ctk.CTkLabel(
            stats_frame,
            text="NaN Count: - | Mean: - | Std: - | Min: - | Max: -",
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
        )
        self.lbl_stats.pack(anchor="w", padx=15, pady=(2, 10))

        # Embedded Feature Distribution Chart
        chart_frame = ctk.CTkFrame(right_col, fg_color=COLORS["surface_variant"], height=190)
        chart_frame.pack(fill="x", padx=10, pady=5)
        chart_frame.pack_propagate(False)
        self.chart = EmbeddedChart(chart_frame, figsize=(5.5, 2.2))

        # Preview Data Table
        ctk.CTkLabel(right_col, text="Recent Output Values", font=FONTS["body_bold"]).pack(anchor="w", padx=15, pady=(5, 2))
        preview_table_frame = ctk.CTkFrame(right_col, fg_color=COLORS["surface_variant"])
        preview_table_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self.val_tree = ttk.Treeview(preview_table_frame, columns=("Timestamp", "Value"), show="headings")
        self.val_tree.heading("Timestamp", text="Timestamp")
        self.val_tree.heading("Value", text="Feature Output")
        self.val_tree.column("Timestamp", width=160)
        self.val_tree.column("Value", width=180)
        self.val_tree.pack(fill="both", expand=True, padx=5, pady=5)

    def _refresh_feature_list(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

        specs = feature_registry.list_specs()
        for spec in specs:
            self.tree.insert("", "end", iid=spec.name, values=(spec.name, spec.category, spec.description))

    def _reload_plugins(self):
        feature_registry.reload_plugins()
        self._refresh_feature_list()
        messagebox.showinfo("Hot-Reload", "Plugin features successfully reloaded from plugins/features/.")

    def _on_select_feature(self, event):
        selected = self.tree.selection()
        if not selected:
            return
        feat_name = selected[0]
        self.lbl_feat_name.configure(text=f"Selected: {feat_name}")

        df = app_state.raw_df
        if df is None or df.empty:
            self.lbl_stats.configure(text="Please load a dataset in the Data tab to preview live stats.")
            return

        try:
            res_df = feature_registry.compute_feature(df, feat_name)
            col = res_df.columns[0]
            series = res_df[col].dropna()

            nan_cnt = int(res_df[col].isna().sum())
            if len(series) > 0:
                stats_str = (
                    f"NaN Count: {nan_cnt} | Mean: {series.mean():.4f} | "
                    f"Std: {series.std():.4f} | Min: {series.min():.4f} | Max: {series.max():.4f}"
                )
            else:
                stats_str = f"NaN Count: {nan_cnt} (All values are NaN)"

            self.lbl_stats.configure(text=stats_str)
            self.chart.plot_feature_distribution(res_df[col], feat_name)

            for item in self.val_tree.get_children():
                self.val_tree.delete(item)

            for ts, val in res_df[col].tail(15).items():
                ts_str = ts.strftime("%Y-%m-%d %H:%M") if hasattr(ts, "strftime") else str(ts)
                val_str = f"{val:.5f}" if pd.notnull(val) else "NaN"
                self.val_tree.insert("", "end", values=(ts_str, val_str))

        except Exception as e:
            self.lbl_stats.configure(text=f"Error computing preview: {e}")

    def _open_formula_editor(self):
        """Dialog to create custom indicator using Safe AST Formula language."""
        dialog = ctk.CTkToplevel(self)
        dialog.title("Create Custom Formula Indicator")
        dialog.geometry("560x420")
        dialog.transient(self)
        dialog.grab_set()

        ctk.CTkLabel(dialog, text="Formula Expression Editor", font=FONTS["header"]).pack(pady=(15, 5))
        ctk.CTkLabel(
            dialog,
            text="Safe math expressions over columns. Helpers: ema, sma, rsi, atr, lag, abs, log",
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
        ).pack(pady=(0, 10))

        form = ctk.CTkFrame(dialog, fg_color="transparent")
        form.pack(fill="x", padx=20)

        ctk.CTkLabel(form, text="Indicator Name:").grid(row=0, column=0, sticky="w", pady=5)
        entry_name = ctk.CTkEntry(form, width=320)
        entry_name.insert(0, "custom_ratio")
        entry_name.grid(row=0, column=1, pady=5)

        ctk.CTkLabel(form, text="Formula:").grid(row=1, column=0, sticky="w", pady=5)
        entry_formula = ctk.CTkEntry(form, width=320)
        entry_formula.insert(0, "(close - ema(close, 50)) / atr(14)")
        entry_formula.grid(row=1, column=1, pady=5)

        lbl_status = ctk.CTkLabel(dialog, text="", font=FONTS["small"], text_color=COLORS["success"])
        lbl_status.pack(pady=5)

        def test_formula():
            df = app_state.raw_df
            if df is None:
                messagebox.showwarning("Notice", "Load data in the Data tab first to test.")
                return
            try:
                engine = SafeFormulaEngine(df)
                formula_str = entry_formula.get().strip()
                s = engine.evaluate(formula_str)
                lbl_status.configure(
                    text=f"Valid Formula! Output shape: {len(s)} rows, {s.isna().sum()} NaNs",
                    text_color=COLORS["success"],
                )
            except Exception as e:
                lbl_status.configure(text=f"Error: {e}", text_color=COLORS["danger"])

        def save_formula():
            name = entry_name.get().strip()
            formula_str = entry_formula.get().strip()
            if not name or not formula_str:
                messagebox.showerror("Error", "Name and Formula are required.")
                return

            try:
                df = app_state.raw_df
                if df is not None:
                    SafeFormulaEngine(df).evaluate(formula_str)

                # Save snippet wrapper plugin to plugins/features/
                code = (
                    f"# Custom Formula Plugin: {name}\n"
                    f"from core.features.formula import SafeFormulaEngine\n\n"
                    f"def feature(df, **params):\n"
                    f"    engine = SafeFormulaEngine(df)\n"
                    f"    return engine.evaluate('{formula_str}')\n"
                )
                feature_registry.plugin_loader.save_snippet_plugin(name, code)
                feature_registry.reload_plugins()
                self._refresh_feature_list()
                dialog.destroy()
                messagebox.showinfo("Saved", f"Formula indicator '{name}' created and loaded into registry!")
            except Exception as e:
                messagebox.showerror("Save Error", f"Failed to save indicator: {e}")

        btn_test = ctk.CTkButton(dialog, text="Test Expression", command=test_formula)
        btn_test.pack(pady=5)

        btn_save = ctk.CTkButton(dialog, text="Save to Feature Registry", fg_color=COLORS["accent"], command=save_formula)
        btn_save.pack(pady=5)

    def _open_snippet_editor(self):
        """Dialog to write and hot-reload custom Python plugin indicator."""
        dialog = ctk.CTkToplevel(self)
        dialog.title("Custom Python Indicator Plugin Editor")
        dialog.geometry("640x520")
        dialog.transient(self)
        dialog.grab_set()

        ctk.CTkLabel(dialog, text="Python Snippet Editor", font=FONTS["header"]).pack(pady=(15, 2))
        ctk.CTkLabel(
            dialog,
            text="Write def feature(df, **params). Strict Leakage Guard blocks negative shifts.",
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
        ).pack(pady=(0, 5))

        top_bar = ctk.CTkFrame(dialog, fg_color="transparent")
        top_bar.pack(fill="x", padx=20, pady=5)

        ctk.CTkLabel(top_bar, text="Indicator Name:").pack(side="left", padx=5)
        entry_name = ctk.CTkEntry(top_bar, width=200)
        entry_name.insert(0, "custom_momentum")
        entry_name.pack(side="left", padx=5)

        # Code editor text area
        text_code = ctk.CTkTextbox(dialog, font=FONTS["mono"], height=260)
        text_code.pack(fill="both", expand=True, padx=20, pady=5)

        default_code = (
            "import numpy as np\n"
            "import pandas as pd\n\n"
            "def feature(df, period=10):\n"
            "    # Note: Only past data is allowed. shift(-k) is strictly blocked.\n"
            "    momentum = df['close'] - df['close'].shift(period)\n"
            "    return momentum\n"
        )
        text_code.insert("1.0", default_code)

        lbl_audit = ctk.CTkLabel(dialog, text="", font=FONTS["small"])
        lbl_audit.pack(pady=2)

        def save_snippet():
            name = entry_name.get().strip()
            code_str = text_code.get("1.0", "end-1c")
            if not name:
                messagebox.showerror("Error", "Indicator name is required.")
                return

            try:
                # Audit for leakage
                LeakageGuard.check_negative_shifts_in_code(code_str)

                # Save and hot-reload
                feature_registry.plugin_loader.save_snippet_plugin(name, code_str)
                feature_registry.reload_plugins()
                self._refresh_feature_list()
                dialog.destroy()
                messagebox.showinfo("Success", f"Custom indicator '{name}' hot-reloaded into plugins/features/!")
            except LeakageViolationError as le:
                lbl_audit.configure(text=f"Leakage Guard Rejected: {le}", text_color=COLORS["danger"])
            except Exception as e:
                lbl_audit.configure(text=f"Save Error: {e}", text_color=COLORS["danger"])

        btn_save = ctk.CTkButton(dialog, text="Save & Hot-Reload Plugin", fg_color=COLORS["primary"], command=save_snippet)
        btn_save.pack(pady=10)
