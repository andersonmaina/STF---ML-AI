"""
Experiments Tab.
Maintains a log of all runs and trials.
Side-by-side comparison of iterations.
Multiple testing & overfitting warnings when > 20 experiments run on the same holdout set.
"""

import tkinter as tk
from tkinter import ttk, messagebox
import customtkinter as ctk

from ui.charts import EmbeddedChart
from ui.state import app_state
from ui.theme import COLORS, FONTS


class ExperimentsTab(ctk.CTkFrame):
    """Tab for tracking and comparing multiple discovery experiments."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._build_ui()
        app_state.add_listener(self._on_state_change)

    def _build_ui(self):
        # Header toolbar
        toolbar = ctk.CTkFrame(self, fg_color=COLORS["surface"])
        toolbar.pack(fill="x", padx=10, pady=(10, 5))

        title = ctk.CTkLabel(toolbar, text="Experiment Tracker & Model Comparison", font=FONTS["title"], text_color=COLORS["text"])
        title.pack(side="left", padx=15, pady=10)

        # Warning banner for multiple testing
        self.warning_banner = ctk.CTkLabel(
            toolbar,
            text="",
            font=FONTS["small"],
            text_color=COLORS["accent"],
        )
        self.warning_banner.pack(side="right", padx=15, pady=10)

        # Main Split container
        split = ctk.CTkFrame(self, fg_color="transparent")
        split.pack(fill="both", expand=True, padx=10, pady=5)

        # Left Column: Table of Runs
        table_frame = ctk.CTkFrame(split, fg_color=COLORS["surface"], width=520)
        table_frame.pack(side="left", fill="both", padx=(0, 5), pady=5)
        table_frame.pack_propagate(False)

        ctk.CTkLabel(table_frame, text="Historical Strategy Runs", font=FONTS["header"], text_color=COLORS["accent"]).pack(anchor="w", padx=15, pady=(10, 5))

        tree_frame = ctk.CTkFrame(table_frame, fg_color=COLORS["surface_variant"])
        tree_frame.pack(fill="both", expand=True, padx=10, pady=5)

        cols = ("Exp #", "Trades", "Win Rate", "PF", "Sharpe", "Max DD", "Net PnL")
        self.tree = ttk.Treeview(tree_frame, columns=cols, show="headings")
        for col in cols:
            self.tree.heading(col, text=col)
            width = 50 if col in ("Exp #", "Trades") else (60 if col in ("PF", "Sharpe") else 75)
            self.tree.column(col, width=width, anchor="center")
        self.tree.pack(fill="both", expand=True, padx=5, pady=5)

        # Right Column: Comparison & Visuals
        right_col = ctk.CTkFrame(split, fg_color=COLORS["surface"])
        right_col.pack(side="right", fill="both", expand=True, padx=(5, 0), pady=5)

        ctk.CTkLabel(right_col, text="Multi-Experiment Overlay & Comparison", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=15, pady=(10, 5))

        chart_frame = ctk.CTkFrame(right_col, fg_color=COLORS["surface_variant"])
        chart_frame.pack(fill="both", expand=True, padx=10, pady=5)
        self.chart = EmbeddedChart(chart_frame, figsize=(5.5, 3.0))

    def _on_state_change(self, event_type: str, data):
        if event_type == "backtest_completed":
            self._refresh_experiments()

    def _refresh_experiments(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

        exps = app_state.experiments
        for exp in exps:
            self.tree.insert(
                "",
                "end",
                values=(
                    exp["id"],
                    exp["symbol"],
                    exp["timeframe"],
                    exp["trades"],
                    exp["win_rate"],
                    exp["profit_factor"],
                    exp["expectancy_r"],
                    exp["sharpe"],
                    exp["max_dd"],
                    exp["net_pnl"],
                ),
            )

        n = len(exps)
        if n >= 20:
            self.warning_banner.configure(
                text=f"WARNING: {n} experiments run. Watch out for p-hacking & overfitting!",
                text_color=COLORS["danger"],
            )
        else:
            self.warning_banner.configure(
                text=f"Experiments logged: {n}",
                text_color=COLORS["text_muted"],
            )
