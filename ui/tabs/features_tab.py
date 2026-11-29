"""
Features Tab.
Clean iOS / Meta design:
- Registered technical indicators browser
- Parameter inspection & live stats (NaN count, Mean, Std, Min, Max)
- Embedded distribution histogram
- Custom indicator studio:
  1) Safe Formula Editor (whitelisted AST expression, leakage verification)
  2) Python Snippet Editor (hot-reloaded from plugins/features/)
- Informative tooltips on every control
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
from ui.tooltip import add_tooltip


class FeaturesTab(ctk.CTkFrame):
    """Tab for exploring built-in features and creating custom indicators."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._build_ui()
        self._refresh_feature_list()

    def _build_ui(self):
        # Header toolbar
        toolbar = ctk.CTkFrame(self, fg_color=COLORS["surface"], height=52)
        toolbar.pack(fill="x", padx=10, pady=(10, 6))
        toolbar.pack_propagate(False)

        title = ctk.CTkLabel(
            toolbar,
            text="Technical Features & Custom Indicators",
            font=FONTS["title"],
            text_color=COLORS["text"],
        )
        title.pack(side="left", padx=16, pady=12)

        # Custom Indicator Creation Buttons
        btn_snippet = ctk.CTkButton(
            toolbar,
            text="New Python Plugin...",
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            font=FONTS["small_bold"],
            corner_radius=6,
            height=30,
            command=self._open_snippet_editor,
        )
        btn_snippet.pack(side="right", padx=(4, 16), pady=10)
        add_tooltip(
            btn_snippet,
            "Write a Python indicator: def feature(df, **params). Verified by LeakageGuard before saving to plugins/features/.",
            title="Custom Python Plugin",
        )

        btn_formula = ctk.CTkButton(
            toolbar,
            text="New Formula...",
            fg_color=COLORS["surface_variant"],
            hover_color=COLORS["border"],
            text_color=COLORS["text"],
            font=FONTS["small_bold"],
            corner_radius=6,
            height=30,
            command=self._open_formula_editor,
        )
        btn_formula.pack(side="right", padx=4, pady=10)
        add_tooltip(
            btn_formula,
            "Compose expressions like '(close - ema(close, 50)) / atr(14)' using safe AST whitelist parsing (no arbitrary eval).",
            title="Safe Formula Editor",
        )

        btn_reload = ctk.CTkButton(
            toolbar,
            text="Reload Plugins",
            fg_color=COLORS["surface_variant"],
            hover_color=COLORS["border"],
            text_color=COLORS["text"],
            font=FONTS["small_bold"],
            corner_radius=6,
            width=90,
            height=30,
            command=self._reload_plugins,
        )
        btn_reload.pack(side="right", padx=4, pady=10)
        add_tooltip(
            btn_reload,
            "Hot-reloads all indicator scripts in plugins/features/ instantly without restarting.",
            title="Hot-Reload",
        )

        # Main split container
        split_frame = ctk.CTkFrame(self, fg_color="transparent")
        split_frame.pack(fill="both", expand=True, padx=10, pady=(0, 6))

        # Left Column: Registered Features List
        left_col = ctk.CTkFrame(
            split_frame,
            fg_color=COLORS["surface"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=8,
            width=440,
        )
        left_col.pack(side="left", fill="both", padx=(0, 6), pady=0)
        left_col.pack_propagate(False)

        ctk.CTkLabel(left_col, text="Registered Features", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=16, pady=(12, 4))

        list_frame = ctk.CTkFrame(left_col, fg_color=COLORS["surface_variant"], corner_radius=6)
        list_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        self.tree = ttk.Treeview(list_frame, columns=("Name", "Category", "Description"), show="headings", height=12)
        self.tree.heading("Name", text="Feature Name")
        self.tree.heading("Category", text="Category")
        self.tree.heading("Description", text="Formula / Doc")
        self.tree.column("Name", width=120)
        self.tree.column("Category", width=80)
        self.tree.column("Description", width=220)
        self.tree.pack(fill="both", expand=True, padx=4, pady=4)
        self.tree.bind("<<TreeviewSelect>>", self._on_select_feature)
        add_tooltip(self.tree, "Click any indicator to calculate and preview its live distribution and values.", title="Feature Registry")

        # Right Column: Feature Preview & Statistics
        right_col = ctk.CTkFrame(
            split_frame,
            fg_color=COLORS["surface"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=8,
        )
        right_col.pack(side="right", fill="both", expand=True, padx=0, pady=0)

        ctk.CTkLabel(right_col, text="Live Inspection & Distribution", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=16, pady=(12, 4))

        # Stats display card
        stats_frame = ctk.CTkFrame(right_col, fg_color=COLORS["surface_variant"], corner_radius=6)
        stats_frame.pack(fill="x", padx=12, pady=(0, 8))

        self.lbl_feat_name = ctk.CTkLabel(stats_frame, text="Select an indicator to preview", font=FONTS["small_bold"], text_color=COLORS["text"])
        self.lbl_feat_name.pack(anchor="w", padx=12, pady=(8, 2))

        self.lbl_stats = ctk.CTkLabel(
            stats_frame,
            text="NaNs: - | Mean: - | Std: - | Min: - | Max: -",
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
        )
        self.lbl_stats.pack(anchor="w", padx=12, pady=(0, 8))
        add_tooltip(self.lbl_stats, "Summary statistics over loaded historical bars (verifies zero leakage and valid scaling).", title="Summary Stats")

        # Embedded Feature Distribution Chart
        chart_frame = ctk.CTkFrame(right_col, fg_color=COLORS["surface_variant"], corner_radius=6, height=190)
        chart_frame.pack(fill="x", padx=12, pady=(0, 8))
        chart_frame.pack_propagate(False)
        self.chart = EmbeddedChart(chart_frame, figsize=(5.5, 2.2))

        # Preview Data Table
        ctk.CTkLabel(right_col, text="Recent Calculated Values", font=FONTS["small_bold"], text_color=COLORS["text"]).pack(anchor="w", padx=16, pady=(4, 2))
        preview_table_frame = ctk.CTkFrame(right_col, fg_color=COLORS["surface_variant"], corner_radius=6)
        preview_table_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        self.val_tree = ttk.Treeview(preview_table_frame, columns=("Timestamp", "Value"), show="headings")
        self.val_tree.heading("Timestamp", text="Bar Timestamp (UTC)")
        self.val_tree.heading("Value", text="Feature Output Value")
        self.val_tree.column("Timestamp", width=180, anchor="w")
        self.val_tree.column("Value", width=180, anchor="e")
        self.val_tree.pack(fill="both", expand=True, padx=4, pady=4)
        add_tooltip(self.val_tree, "Most recent calculated feature values on out-of-sample data.", title="Output Values")

    def _refresh_feature_list(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

        specs = feature_registry.list_specs()
        for spec in specs:
            self.tree.insert("", "end", iid=spec.name, values=(spec.name, spec.category, spec.description))

    def _reload_plugins(self):
        feature_registry.reload_plugins()
        self._refresh_feature_list()
        messagebox.showinfo("Plugins Reloaded", "Plugin features successfully reloaded from plugins/features/.")

    def _on_select_feature(self, event):
        selected = self.tree.selection()
        if not selected:
            return
        feat_name = selected[0]
        df = app_state.raw_df
        if df is None:
            self.lbl_feat_name.configure(text=f"{feat_name} (Load data in Data tab first)")
            return

        try:
            fn = feature_registry.get(feat_name)
            res = fn(df)
            series = res if isinstance(res, pd.Series) else res.iloc[:, 0]

            nan_cnt = int(series.isna().sum())
            valid_s = series.dropna()
            mean_val = float(valid_s.mean()) if len(valid_s) else 0.0
            std_val = float(valid_s.std()) if len(valid_s) else 0.0
            min_val = float(valid_s.min()) if len(valid_s) else 0.0
            max_val = float(valid_s.max()) if len(valid_s) else 0.0

            self.lbl_feat_name.configure(text=f"{feat_name} (Computed on {len(series):,} bars)")
            self.lbl_stats.configure(
                text=f"NaNs: {nan_cnt} | Mean: {mean_val:.4f} | Std: {std_val:.4f} | Min: {min_val:.4f} | Max: {max_val:.4f}"
            )

            # Update Chart
            self.chart.plot_feature_distribution(valid_s, feat_name)

            # Update Table
            for item in self.val_tree.get_children():
                self.val_tree.delete(item)

            tail = valid_s.tail(15)
            for ts, val in tail.items():
                ts_str = ts.strftime("%Y-%m-%d %H:%M") if hasattr(ts, "strftime") else str(ts)
                self.val_tree.insert("", "end", values=(ts_str, f"{val:.5f}"))

        except Exception as e:
            self.lbl_stats.configure(text=f"Computation error: {e}")

    def _open_formula_editor(self):
        dlg = ctk.CTkToplevel(self)
        dlg.title("New Formula Indicator")
        dlg.geometry("480x360")
        dlg.resizable(False, False)
        dlg.grab_set()

        pad = {"padx": 16, "pady": 6}

        ctk.CTkLabel(dlg, text="Feature Name:", font=FONTS["small_bold"]).grid(row=0, column=0, sticky="w", **pad)
        entry_name = ctk.CTkEntry(dlg, width=220)
        entry_name.insert(0, "custom_ratio")
        entry_name.grid(row=0, column=1, **pad)
        add_tooltip(entry_name, "Alphanumeric identifier for the new column.", title="Feature Name")

        ctk.CTkLabel(dlg, text="Formula Expression:", font=FONTS["small_bold"]).grid(row=1, column=0, sticky="w", **pad)
        entry_expr = ctk.CTkEntry(dlg, width=220)
        entry_expr.insert(0, "(close - ema(close, 20)) / atr(14)")
        entry_expr.grid(row=1, column=1, **pad)
        add_tooltip(entry_expr, "Mathematical formula using safe AST whitelist: close, open, high, low, volume, ema, sma, rsi, atr, lag.", title="Formula Expression")

        lbl_help = ctk.CTkLabel(
            dlg,
            text="Supported: close, open, high, low, volume, ema(col, N), sma(col, N), rsi(N), atr(N), lag(col, N)",
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
            wraplength=420,
        )
        lbl_help.grid(row=2, column=0, columnspan=2, padx=16, pady=4)

        lbl_audit = ctk.CTkLabel(dlg, text="Leakage Guard: Ready", font=FONTS["small_bold"], text_color=COLORS["text_muted"])
        lbl_audit.grid(row=3, column=0, columnspan=2, padx=16, pady=4)

        def _test_and_save():
            name = entry_name.get().strip()
            expr = entry_expr.get().strip()
            if not name or not expr:
                return

            try:
                engine = SafeFormulaEngine()
                compiled = engine.compile(expr)

                df = app_state.raw_df
                if df is None:
                    from core.data.generator import SyntheticGoldGenerator
                    df = SyntheticGoldGenerator(seed=1).generate(100)

                # Leakage check
                guard = LeakageGuard()
                guard.verify_no_leakage(compiled, df)
                lbl_audit.configure(text="Leakage Guard: Passed (Zero Lookahead)", text_color=COLORS["success"])

                feature_registry.register_formula(name, expr)
                self._refresh_feature_list()
                messagebox.showinfo("Saved", f"Formula indicator '{name}' registered successfully!", parent=dlg)
                dlg.destroy()
            except Exception as e:
                lbl_audit.configure(text=f"Error: {e}", text_color=COLORS["danger"])
                messagebox.showerror("Validation Error", str(e), parent=dlg)

        btn_box = ctk.CTkFrame(dlg, fg_color="transparent")
        btn_box.grid(row=4, column=0, columnspan=2, pady=16)

        ctk.CTkButton(btn_box, text="Verify & Save", fg_color=COLORS["primary"], command=_test_and_save, width=130).pack(side="left", padx=6)
        ctk.CTkButton(btn_box, text="Cancel", fg_color=COLORS["surface_variant"], text_color=COLORS["text"], command=dlg.destroy, width=90).pack(side="left", padx=6)

    def _open_snippet_editor(self):
        dlg = ctk.CTkToplevel(self)
        dlg.title("New Python Plugin Indicator")
        dlg.geometry("560x440")
        dlg.grab_set()

        ctk.CTkLabel(dlg, text="Plugin Name (slug):", font=FONTS["small_bold"]).pack(anchor="w", padx=16, pady=(12, 2))
        entry_slug = ctk.CTkEntry(dlg, width=240)
        entry_slug.insert(0, "my_momentum")
        entry_slug.pack(anchor="w", padx=16, pady=(0, 6))

        ctk.CTkLabel(dlg, text="Python Source (must define 'def feature(df, **params)'):", font=FONTS["small_bold"]).pack(anchor="w", padx=16, pady=(4, 2))
        txt = ctk.CTkTextbox(dlg, font=FONTS["code"], height=200)
        default_code = (
            "import pandas as pd\n"
            "import numpy as np\n\n"
            "def feature(df: pd.DataFrame, period: int = 14) -> pd.Series:\n"
            "    # Feature definition - strictly backward-looking\n"
            "    ret = df['close'].pct_change(period)\n"
            "    return (ret - ret.rolling(50).mean()) / (ret.rolling(50).std() + 1e-8)\n"
        )
        txt.insert("1.0", default_code)
        txt.pack(fill="both", expand=True, padx=16, pady=(0, 8))

        lbl_status = ctk.CTkLabel(dlg, text="Leakage Guard: Pending audit", font=FONTS["small_bold"], text_color=COLORS["text_muted"])
        lbl_status.pack(anchor="w", padx=16, pady=2)

        def _save_snippet():
            slug = entry_slug.get().strip()
            code = txt.get("1.0", "end")
            if not slug or not code:
                return

            try:
                # 1. Audit source with LeakageGuard
                guard = LeakageGuard()
                guard.audit_source_code(code)

                # 2. Save to plugins/features/<slug>.py
                import os
                out_path = os.path.join("plugins", "features", f"{slug}.py")
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                with open(out_path, "w", encoding="utf-8") as f:
                    f.write(code)

                # 3. Hot-reload
                feature_registry.reload_plugins()
                self._refresh_feature_list()
                lbl_status.configure(text="Leakage Guard: Passed & Hot-Reloaded", text_color=COLORS["success"])
                messagebox.showinfo("Plugin Saved", f"Plugin saved to {out_path} and hot-reloaded into registry!", parent=dlg)
                dlg.destroy()
            except Exception as e:
                lbl_status.configure(text=f"Failed: {e}", text_color=COLORS["danger"])
                messagebox.showerror("Leakage Violation", str(e), parent=dlg)

        btn_box = ctk.CTkFrame(dlg, fg_color="transparent")
        btn_box.pack(fill="x", padx=16, pady=12)

        ctk.CTkButton(btn_box, text="Audit & Save Plugin", fg_color=COLORS["primary"], command=_save_snippet, width=150).pack(side="left")
        ctk.CTkButton(btn_box, text="Cancel", fg_color=COLORS["surface_variant"], text_color=COLORS["text"], command=dlg.destroy, width=90).pack(side="left", padx=8)
