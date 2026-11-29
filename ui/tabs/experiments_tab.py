"""
Experiments Tab.
Clean iOS / Meta design:
- Experiment tracker & historical run comparison
- Multiple-testing & p-hacking warning when > 20 experiments run on the same holdout set
- Multi-run equity curve overlay
- Informative tooltips on all metrics
"""

import tkinter as tk
from tkinter import ttk, messagebox
import customtkinter as ctk

from ui.charts import EmbeddedChart
from ui.state import app_state
from ui.theme import COLORS, FONTS
from ui.tooltip import add_tooltip


class ExperimentsTab(ctk.CTkFrame):
    """Tab for tracking and comparing multiple discovery experiments."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._build_ui()
        app_state.add_listener(self._on_state_change)

    def _build_ui(self):
        # Header toolbar
        toolbar = ctk.CTkFrame(self, fg_color=COLORS["surface"], height=52)
        toolbar.pack(fill="x", padx=10, pady=(10, 6))
        toolbar.pack_propagate(False)

        title = ctk.CTkLabel(
            toolbar,
            text="Experiment Tracker & Model Comparison",
            font=FONTS["title"],
            text_color=COLORS["text"],
        )
        title.pack(side="left", padx=16, pady=12)

        # Multiple testing warning banner
        self.warning_banner = ctk.CTkLabel(
            toolbar,
            text="",
            font=FONTS["small_bold"],
            text_color=COLORS["warning"],
        )
        self.warning_banner.pack(side="right", padx=16, pady=12)

        # Main Split container
        split = ctk.CTkFrame(self, fg_color="transparent")
        split.pack(fill="both", expand=True, padx=10, pady=(0, 6))

        # Left Column: Table of Runs
        table_frame = ctk.CTkFrame(
            split,
            fg_color=COLORS["surface"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=8,
            width=500,
        )
        table_frame.pack(side="left", fill="both", padx=(0, 6), pady=0)
        table_frame.pack_propagate(False)

        ctk.CTkLabel(table_frame, text="Experiment History", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=16, pady=(12, 4))

        tree_frame = ctk.CTkFrame(table_frame, fg_color=COLORS["surface_variant"], corner_radius=6)
        tree_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        cols = ("Exp #", "Trades", "Win Rate", "PF", "Sharpe", "Max DD", "Net PnL")
        self.tree = ttk.Treeview(tree_frame, columns=cols, show="headings")
        for col in cols:
            self.tree.heading(col, text=col)
            width = 45 if col in ("Exp #", "Trades") else (60 if col in ("PF", "Sharpe") else 75)
            self.tree.column(col, width=width, anchor="center")
        self.tree.pack(fill="both", expand=True, padx=4, pady=4)
        add_tooltip(
            self.tree,
            "Track all historical parameter iterations. Note: repeatedly tuning on the same test set inflates false discovery rates.",
            title="Experiment History",
        )

        # Right Column: Visual Comparison
        right_col = ctk.CTkFrame(
            split,
            fg_color=COLORS["surface"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=8,
        )
        right_col.pack(side="right", fill="both", expand=True, padx=0, pady=0)

        ctk.CTkLabel(right_col, text="Multi-Experiment Overlay & Comparison", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=16, pady=(12, 4))

        chart_frame = ctk.CTkFrame(right_col, fg_color=COLORS["surface_variant"], corner_radius=6)
        chart_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.chart = EmbeddedChart(chart_frame, figsize=(6.0, 3.2))

    def _on_state_change(self, event_type: str, data):
        if event_type == "backtest_completed" and data is not None:
            self._add_experiment(data)

    def _add_experiment(self, res):
        m = res.metrics
        exp_num = len(self.tree.get_children()) + 1

        self.tree.insert(
            "",
            "end",
            values=(
                f"#{exp_num}",
                m.total_trades,
                f"{m.win_rate*100:.1f}%",
                f"{m.profit_factor:.2f}",
                f"{m.sharpe_ratio:.2f}",
                f"{m.max_drawdown_pct:.1f}%",
                f"${m.total_net_pnl:+,.2f}",
            ),
        )

        # Update Multiple Testing / Overfitting Warning
        if exp_num >= 20:
            self.warning_banner.configure(
                text=f"Multiple Testing Alert ({exp_num} runs): High probability of p-hacking / curve fitting on test set.",
                text_color=COLORS["danger"],
            )
        elif exp_num >= 10:
            self.warning_banner.configure(
                text=f"Notice: {exp_num} tests executed. Keep final untouched holdout to avoid selection bias.",
                text_color=COLORS["warning"],
            )
        else:
            self.warning_banner.configure(text=f"{exp_num} experiment(s) recorded.")

        # Update overlay chart
        self.chart.plot_equity_curve(res.equity_curve)
