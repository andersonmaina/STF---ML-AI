"""
Test & Backtest Tab.
Runs out-of-sample (OOS) testing on untouched test data with realistic friction:
- Spread, slippage, broker commission per lot
- Performance Metric Cards: Win Rate, Profit Factor, Sharpe Ratio, Expectancy R, Max Drawdown, Net PnL
- Complete trade execution log table
"""

import tkinter as tk
from tkinter import ttk, messagebox
import customtkinter as ctk
import pandas as pd

from core.backtest.engine import BacktestEngine
from core.config import BacktestConfig
from ui.state import app_state
from ui.theme import COLORS, FONTS


class TestTab(ctk.CTkFrame):
    """Tab for running out-of-sample tests and inspecting backtest results."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._build_ui()

    def _build_ui(self):
        # Header toolbar
        toolbar = ctk.CTkFrame(self, fg_color=COLORS["surface"])
        toolbar.pack(fill="x", padx=10, pady=(10, 5))

        title = ctk.CTkLabel(toolbar, text="Out-of-Sample (OOS) Backtest Engine", font=FONTS["title"], text_color=COLORS["text"])
        title.pack(side="left", padx=15, pady=10)

        btn_run = ctk.CTkButton(
            toolbar,
            text="Run OOS Backtest",
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            font=FONTS["body_bold"],
            command=self._run_backtest,
        )
        btn_run.pack(side="right", padx=15, pady=10)

        # Performance metric cards row
        cards_row = ctk.CTkFrame(self, fg_color="transparent")
        cards_row.pack(fill="x", padx=10, pady=5)

        self.card_trades = self._create_card(cards_row, "Total Trades", "0", COLORS["text"])
        self.card_trades.pack(side="left", fill="x", expand=True, padx=4)

        self.card_winrate = self._create_card(cards_row, "Win Rate", "0.0%", COLORS["success"])
        self.card_winrate.pack(side="left", fill="x", expand=True, padx=4)

        self.card_pf = self._create_card(cards_row, "Profit Factor", "0.0", COLORS["accent"])
        self.card_pf.pack(side="left", fill="x", expand=True, padx=4)

        self.card_exp = self._create_card(cards_row, "Expectancy", "0.0 R", COLORS["accent"])
        self.card_exp.pack(side="left", fill="x", expand=True, padx=4)

        self.card_sharpe = self._create_card(cards_row, "Sharpe Ratio", "0.0", COLORS["primary"])
        self.card_sharpe.pack(side="left", fill="x", expand=True, padx=4)

        self.card_dd = self._create_card(cards_row, "Max Drawdown", "0.0%", COLORS["danger"])
        self.card_dd.pack(side="left", fill="x", expand=True, padx=4)

        self.card_pnl = self._create_card(cards_row, "Net PnL", "$0.00", COLORS["success"])
        self.card_pnl.pack(side="left", fill="x", expand=True, padx=4)

        # Bottom section: Trade Log Table
        table_container = ctk.CTkFrame(self, fg_color=COLORS["surface"])
        table_container.pack(fill="both", expand=True, padx=10, pady=5)

        ctk.CTkLabel(table_container, text="Out-of-Sample Trades History", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=15, pady=(10, 5))

        tree_frame = ctk.CTkFrame(table_container, fg_color=COLORS["surface_variant"])
        tree_frame.pack(fill="both", expand=True, padx=10, pady=5)

        cols = ("#", "Entry Time", "Exit Time", "Dir", "Entry Px", "Exit Px", "Lots", "Gross", "Net PnL", "R", "Reason", "Bars")
        self.tree = ttk.Treeview(tree_frame, columns=cols, show="headings")
        for col in cols:
            self.tree.heading(col, text=col)
            width = 50 if col in ("#", "Dir", "Bars") else (80 if col in ("Lots", "Gross", "Net PnL", "R") else 120)
            self.tree.column(col, width=width, anchor="center")
        self.tree.pack(fill="both", expand=True, padx=5, pady=5)

    def _create_card(self, parent, title: str, value: str, color: str):
        card = ctk.CTkFrame(parent, fg_color=COLORS["surface"])
        ctk.CTkLabel(card, text=title, font=FONTS["small"], text_color=COLORS["text_muted"]).pack(pady=(8, 2))
        lbl = ctk.CTkLabel(card, text=value, font=FONTS["header"], text_color=color)
        lbl.pack(pady=(0, 8))
        card.lbl_val = lbl
        return card

    def _run_backtest(self):
        dataset = app_state.prepared_dataset
        model = app_state.trained_model
        raw_df = app_state.raw_df

        if dataset is None or model is None or raw_df is None:
            messagebox.showwarning("Notice", "Please prepare a dataset and train a model first.")
            return

        try:
            # 1. Predictions on OOS test set
            test_X = dataset.splits.X_test
            signals = model.predict(test_X)

            # 2. Extract test bar slice & labeled outcomes
            test_bars = raw_df.loc[test_X.index]
            test_outcomes = dataset.full_labeled_df.loc[test_X.index] if hasattr(dataset, "full_labeled_df") else None

            # 3. Execute backtest
            bt_engine = BacktestEngine(app_state.preset.default_backtest)
            res = bt_engine.run_backtest(
                df_bars=test_bars,
                signals=signals,
                labeled_outcomes=test_outcomes,
                experiment_number=len(app_state.experiments) + 1,
            )
            app_state.set_backtest_result(res)

            # 4. Update UI Metric Cards
            m = res.metrics
            self.card_trades.lbl_val.configure(text=f"{m.total_trades}")
            self.card_winrate.lbl_val.configure(text=f"{m.win_rate*100:.1f}%")
            self.card_pf.lbl_val.configure(text=f"{m.profit_factor}")
            self.card_exp.lbl_val.configure(text=f"{m.expectancy_r} R")
            self.card_sharpe.lbl_val.configure(text=f"{m.sharpe_ratio}")
            self.card_dd.lbl_val.configure(text=f"{m.max_drawdown_pct}%")

            pnl_color = COLORS["success"] if m.total_net_pnl >= 0 else COLORS["danger"]
            self.card_pnl.lbl_val.configure(text=f"${m.total_net_pnl:,.2f}", text_color=pnl_color)

            # 5. Populate trade table
            for item in self.tree.get_children():
                self.tree.delete(item)

            for t in res.trades:
                self.tree.insert(
                    "",
                    "end",
                    values=(
                        t.trade_id,
                        t.entry_time[5:],
                        t.exit_time[5:],
                        t.direction.upper(),
                        f"{t.entry_price:.2f}",
                        f"{t.exit_price:.2f}",
                        f"{t.lot_size:.2f}",
                        f"${t.pnl_gross:.2f}",
                        f"${t.pnl_net:.2f}",
                        f"{t.pnl_r:.2f}",
                        t.exit_reason.upper(),
                        t.bars_held,
                    ),
                )

            if res.multiple_testing_warning:
                messagebox.showwarning("Multiple-Testing Warning", res.multiple_testing_warning)

        except Exception as e:
            messagebox.showerror("Backtest Error", f"Backtest failed: {e}")
