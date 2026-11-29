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
from core.datasets.walk_forward import WalkForwardEngine, WindowMode
from ui.charts import EmbeddedChart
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
        btn_run.pack(side="right", padx=10, pady=10)

        btn_wf = ctk.CTkButton(
            toolbar,
            text="Walk-Forward Analysis...",
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            font=FONTS["body_bold"],
            command=self._open_walk_forward_dialog,
        )
        btn_wf.pack(side="right", padx=5, pady=10)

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

        # Middle Section: Embedded Equity Curve Chart
        chart_frame = ctk.CTkFrame(self, fg_color=COLORS["surface_variant"], height=210)
        chart_frame.pack(fill="x", padx=10, pady=5)
        chart_frame.pack_propagate(False)
        self.chart = EmbeddedChart(chart_frame, figsize=(7.0, 2.4))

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

            # Update Equity Curve Chart
            self.chart.plot_equity_curve(res.equity_curve)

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

    def _open_walk_forward_dialog(self):
        """Dialog to run and inspect Walk-Forward Optimization across folds."""
        dataset = app_state.prepared_dataset
        raw_df = app_state.raw_df

        if dataset is None or raw_df is None:
            messagebox.showwarning("Notice", "Build a dataset first before running Walk-Forward analysis.")
            return

        dialog = ctk.CTkToplevel(self)
        dialog.title("Walk-Forward Optimization (WFO)")
        dialog.geometry("720x540")
        dialog.transient(self)
        dialog.grab_set()

        ctk.CTkLabel(dialog, text="Walk-Forward Analysis Studio", font=FONTS["header"]).pack(pady=(15, 2))
        ctk.CTkLabel(dialog, text="Rolling/Expanding cross-validation across time folds. Evaluates out-of-sample decay.", font=FONTS["small"], text_color=COLORS["text_muted"]).pack(pady=(0, 10))

        cfg_frame = ctk.CTkFrame(dialog, fg_color="transparent")
        cfg_frame.pack(fill="x", padx=20)

        ctk.CTkLabel(cfg_frame, text="Number of Folds:").grid(row=0, column=0, sticky="w", pady=4)
        entry_folds = ctk.CTkEntry(cfg_frame, width=80)
        entry_folds.insert(0, "4")
        entry_folds.grid(row=0, column=1, sticky="w", pady=4)

        ctk.CTkLabel(cfg_frame, text="Window Mode:").grid(row=0, column=2, sticky="w", padx=(20, 5), pady=4)
        combo_mode = ctk.CTkComboBox(cfg_frame, values=["expanding", "rolling"], width=120)
        combo_mode.set("expanding")
        combo_mode.grid(row=0, column=3, sticky="w", pady=4)

        # Folds results treeview
        tree_frame = ctk.CTkFrame(dialog, fg_color=COLORS["surface_variant"])
        tree_frame.pack(fill="both", expand=True, padx=20, pady=10)

        cols = ("Fold", "Train Range", "Test Range", "Tr Sharpe", "Te Sharpe", "Te Trades", "Te Net PnL")
        wf_tree = ttk.Treeview(tree_frame, columns=cols, show="headings", height=6)
        for c in cols:
            wf_tree.heading(c, text=c)
            wf_tree.column(c, width=95, anchor="center")
        wf_tree.pack(fill="both", expand=True, padx=5, pady=5)

        lbl_summary = ctk.CTkLabel(dialog, text="", font=FONTS["body_bold"])
        lbl_summary.pack(pady=5)

        def on_run_wf():
            try:
                n_f = int(entry_folds.get())
                w_mode = WindowMode(combo_mode.get())

                lbl_summary.configure(text="Executing walk-forward folds in background...", text_color=COLORS["accent"])
                dialog.update_idletasks()

                outcomes = dataset.full_labeled_df.loc[dataset.splits.X_train.index.union(dataset.splits.X_test.index)]
                combined_X = pd.concat([dataset.splits.X_train, dataset.splits.X_test]).sort_index()
                combined_y = pd.concat([dataset.splits.y_train, dataset.splits.y_test]).sort_index()

                engine = WalkForwardEngine(app_state.preset.default_backtest, app_state.preset.default_model)
                wf_res = engine.run_walk_forward(
                    X=combined_X,
                    y=combined_y,
                    raw_df=raw_df,
                    labeled_outcomes=outcomes,
                    n_folds=n_f,
                    window_mode=w_mode,
                )

                wf_tree.delete(*wf_tree.get_children())
                for f in wf_res.fold_results:
                    wf_tree.insert(
                        "",
                        "end",
                        values=(
                            f"Fold {f.fold_index}",
                            f"{f.train_start[5:]}..{f.train_end[5:]}",
                            f"{f.test_start[5:]}..{f.test_end[5:]}",
                            f"{f.train_sharpe:.2f}",
                            f"{f.test_sharpe:.2f}",
                            f"{f.trades_count}",
                            f"${f.net_pnl:.2f}",
                        ),
                    )

                lbl_summary.configure(
                    text=f"Walk-Forward Complete! Overall Net PnL: ${wf_res.overall_metrics.total_net_pnl:.2f} | WFE: {wf_res.walk_forward_efficiency}",
                    text_color=COLORS["success"] if wf_res.overall_metrics.total_net_pnl >= 0 else COLORS["danger"],
                )

            except Exception as ex:
                lbl_summary.configure(text=f"Error: {ex}", text_color=COLORS["danger"])

        btn_execute = ctk.CTkButton(dialog, text="Execute Walk-Forward", fg_color=COLORS["primary"], command=on_run_wf)
        btn_execute.pack(pady=10)
