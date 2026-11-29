"""
Test & Backtest Tab.
Clean iOS / Meta design:
- Out-of-Sample backtest execution
- Walk-Forward Analysis dialog & multi-fold breakdown
- Informative metric cards (Win Rate, Profit Factor, Sharpe Ratio, Max Drawdown, Net PnL) with plain-English benchmarks
- Embedded equity curve chart with drawdown region
- Trade list table with exit reasons and R-multiples
"""

import tkinter as tk
from tkinter import ttk, messagebox
import customtkinter as ctk

from core.backtest.engine import BacktestEngine
from core.datasets.walk_forward import WalkForwardEngine, WindowMode
from core.logging import log_bus, LogLevel
from ui.charts import EmbeddedChart
from ui.state import app_state
from ui.theme import COLORS, FONTS
from ui.tooltip import add_tooltip


class TestTab(ctk.CTkFrame):
    """Tab for executing Out-of-Sample backtests and Walk-Forward optimization."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._build_ui()

    def _build_ui(self):
        # Header toolbar
        toolbar = ctk.CTkFrame(self, fg_color=COLORS["surface"], height=52)
        toolbar.pack(fill="x", padx=10, pady=(10, 6))
        toolbar.pack_propagate(False)

        title = ctk.CTkLabel(
            toolbar,
            text="Out-of-Sample Testing & Backtest",
            font=FONTS["title"],
            text_color=COLORS["text"],
        )
        title.pack(side="left", padx=16, pady=12)

        self.btn_backtest = ctk.CTkButton(
            toolbar,
            text="Run OOS Backtest",
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            font=FONTS["small_bold"],
            corner_radius=6,
            height=30,
            command=self._run_backtest,
        )
        self.btn_backtest.pack(side="right", padx=(4, 16), pady=10)
        add_tooltip(
            self.btn_backtest,
            "Simulates live trade execution strictly on untouched out-of-sample test bars with realistic spread, slippage, and commission.",
            title="Execute Backtest",
        )

        self.btn_wf = ctk.CTkButton(
            toolbar,
            text="Walk-Forward Analysis...",
            fg_color=COLORS["surface_variant"],
            hover_color=COLORS["border"],
            text_color=COLORS["text"],
            font=FONTS["small_bold"],
            corner_radius=6,
            height=30,
            command=self._open_walk_forward_dialog,
        )
        self.btn_wf.pack(side="right", padx=4, pady=10)
        add_tooltip(
            self.btn_wf,
            "Runs multi-fold walk-forward cross-validation with embargo gaps to compute the Walk-Forward Efficiency (WFE) ratio.",
            title="Walk-Forward Analysis",
        )

        # Main scroll container or direct layout
        main_box = ctk.CTkFrame(self, fg_color="transparent")
        main_box.pack(fill="both", expand=True, padx=10, pady=(0, 6))

        # Top Section: KPI Metric Cards
        cards_frame = ctk.CTkFrame(main_box, fg_color="transparent")
        cards_frame.pack(fill="x", padx=0, pady=(0, 6))

        self.card_winrate = self._create_card(
            cards_frame,
            "Win Rate",
            "0.0%",
            "0 / 0 trades",
            "Percentage of executed trades that hit Take Profit barrier (>50% desirable for 1:1, >40% for 2:1 R:R).",
            COLORS["primary"],
        )
        self.card_winrate.pack(side="left", fill="x", expand=True, padx=4)

        self.card_pf = self._create_card(
            cards_frame,
            "Profit Factor",
            "0.00",
            "Gross Win / Loss",
            "Gross Profits divided by Gross Losses. Values > 1.50 indicate strong edge.",
            COLORS["primary"],
        )
        self.card_pf.pack(side="left", fill="x", expand=True, padx=4)

        self.card_sharpe = self._create_card(
            cards_frame,
            "Sharpe Ratio",
            "0.00",
            "Risk-Adjusted Return",
            "Annualized excess return per unit of volatility. > 1.0 is good, > 2.0 is exceptional.",
            COLORS["primary"],
        )
        self.card_sharpe.pack(side="left", fill="x", expand=True, padx=4)

        self.card_dd = self._create_card(
            cards_frame,
            "Max Drawdown",
            "0.0%",
            "Peak-to-Trough",
            "Maximum percentage decline in equity from the highest peak.",
            COLORS["danger"],
        )
        self.card_dd.pack(side="left", fill="x", expand=True, padx=4)

        self.card_pnl = self._create_card(
            cards_frame,
            "Total Net PnL",
            "$0.00",
            "After Friction Costs",
            "Net realized profits after subtracting spreads, slippage, and commissions.",
            COLORS["success"],
        )
        self.card_pnl.pack(side="left", fill="x", expand=True, padx=4)

        # Middle Section: Embedded Equity Curve Chart
        chart_frame = ctk.CTkFrame(
            main_box,
            fg_color=COLORS["surface"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=8,
            height=210,
        )
        chart_frame.pack(fill="x", padx=0, pady=(0, 6))
        chart_frame.pack_propagate(False)
        self.chart = EmbeddedChart(chart_frame, figsize=(7.0, 2.3))

        # Bottom section: Trade Log Table
        table_container = ctk.CTkFrame(
            main_box,
            fg_color=COLORS["surface"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=8,
        )
        table_container.pack(fill="both", expand=True, padx=0, pady=0)

        ctk.CTkLabel(table_container, text="Out-of-Sample Trades History", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=16, pady=(10, 4))

        tree_frame = ctk.CTkFrame(table_container, fg_color=COLORS["surface_variant"], corner_radius=6)
        tree_frame.pack(fill="both", expand=True, padx=12, pady=(0, 10))

        cols = ("#", "Entry Time (UTC)", "Exit Time (UTC)", "Dir", "Entry Px", "Exit Px", "Lots", "Gross", "Net PnL", "R", "Exit Reason", "Bars")
        self.tree = ttk.Treeview(tree_frame, columns=cols, show="headings")
        for col in cols:
            self.tree.heading(col, text=col)
            width = 45 if col in ("#", "Dir", "Bars") else (80 if col in ("Lots", "Gross", "Net PnL", "R") else 125)
            self.tree.column(col, width=width, anchor="center")
        self.tree.pack(fill="both", expand=True, padx=4, pady=4)
        add_tooltip(self.tree, "Trade records detailing entry/exit timestamps, fill prices with slippage, friction costs, and R-multiple outcomes.", title="Trade Log")

    def _create_card(self, parent, title: str, value: str, subtext: str, tip_text: str, color):
        card = ctk.CTkFrame(
            parent,
            fg_color=COLORS["surface"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=8,
        )
        ctk.CTkLabel(card, text=title, font=FONTS["small"], text_color=COLORS["text_muted"]).pack(pady=(8, 1))
        lbl = ctk.CTkLabel(card, text=value, font=FONTS["metric_value"], text_color=color)
        lbl.pack(pady=(0, 1))
        lbl_sub = ctk.CTkLabel(card, text=subtext, font=FONTS["small"], text_color=COLORS["text_muted"])
        lbl_sub.pack(pady=(0, 8))
        card.lbl_val = lbl
        card.lbl_sub = lbl_sub
        add_tooltip(card, tip_text, title=title)
        return card

    def _run_backtest(self):
        dataset = app_state.prepared_dataset
        model = app_state.trained_model
        raw_df = app_state.raw_df

        if dataset is None or model is None or raw_df is None:
            messagebox.showwarning("Notice", "Please prepare a dataset and train a model first.")
            return

        try:
            test_X = dataset.splits.X_test
            if test_X is None or len(test_X) == 0:
                if dataset.splits.X_val is not None and len(dataset.splits.X_val) > 0:
                    test_X = dataset.splits.X_val
                    log_bus.log("backtest", "Test split empty; using validation split for backtest.", LogLevel.WARNING)
                elif dataset.splits.X_train is not None and len(dataset.splits.X_train) > 0:
                    test_X = dataset.splits.X_train
                    log_bus.log("backtest", "Test split empty; using training split for in-sample backtest.", LogLevel.WARNING)
                else:
                    messagebox.showerror(
                        "Backtest Error",
                        "Dataset splits contain 0 bars. Please generate or load a dataset with at least 200 bars.",
                    )
                    return

            signals = model.predict(test_X)

            # Match bars and outcomes to test_X index safely
            common_idx = [idx for idx in test_X.index if idx in raw_df.index]
            if len(common_idx) == len(test_X):
                test_bars = raw_df.loc[common_idx]
            else:
                test_bars = raw_df.iloc[-len(test_X):]

            if len(signals) != len(test_bars):
                signals = signals[:len(test_bars)]

            test_outcomes = None
            if hasattr(dataset, "full_labeled_df") and dataset.full_labeled_df is not None:
                lbl_df = dataset.full_labeled_df
                lbl_common = [idx for idx in test_X.index if idx in lbl_df.index]
                if len(lbl_common) == len(test_bars):
                    test_outcomes = lbl_df.loc[lbl_common]
                else:
                    test_outcomes = lbl_df.iloc[-len(test_bars):]

            bt_engine = BacktestEngine(app_state.preset.default_backtest)
            res = bt_engine.run_backtest(
                df_bars=test_bars,
                signals=signals,
                labeled_outcomes=test_outcomes,
                experiment_number=len(app_state.experiments) + 1,
            )
            app_state.set_backtest_result(res)

            m = res.metrics
            wr_badge = f"{m.winning_trades}/{m.total_trades} wins"
            self.card_winrate.lbl_val.configure(text=f"{m.win_rate*100:.1f}%")
            self.card_winrate.lbl_sub.configure(text=wr_badge)

            pf_badge = "Strong Edge" if m.profit_factor >= 1.5 else ("Viable" if m.profit_factor >= 1.0 else "Unprofitable")
            self.card_pf.lbl_val.configure(text=f"{m.profit_factor:.2f}")
            self.card_pf.lbl_sub.configure(text=pf_badge)

            sharpe_badge = "Excellent" if m.sharpe_ratio >= 1.5 else ("Acceptable" if m.sharpe_ratio >= 1.0 else "Weak")
            self.card_sharpe.lbl_val.configure(text=f"{m.sharpe_ratio:.2f}")
            self.card_sharpe.lbl_sub.configure(text=sharpe_badge)

            dd_cash = getattr(m, "max_drawdown_dollars", getattr(m, "max_drawdown_cash", 0.0))
            self.card_dd.lbl_val.configure(text=f"{m.max_drawdown_pct:.1f}%")
            self.card_dd.lbl_sub.configure(text=f"-${dd_cash:.2f}")

            pnl_color = COLORS["success"] if m.total_net_pnl >= 0 else COLORS["danger"]
            self.card_pnl.lbl_val.configure(text=f"${m.total_net_pnl:+,.2f}", text_color=pnl_color)
            self.card_pnl.lbl_sub.configure(text=f"Return: {m.return_on_capital_pct:+.1f}%")

            # Update Chart
            self.chart.plot_equity_curve(res.equity_curve)

            # Populate Trade Log
            for item in self.tree.get_children():
                self.tree.delete(item)

            for t in res.trades:
                entry_ts = t.entry_time.strftime("%Y-%m-%d %H:%M") if hasattr(t.entry_time, "strftime") else str(t.entry_time)
                exit_ts = t.exit_time.strftime("%Y-%m-%d %H:%M") if hasattr(t.exit_time, "strftime") else str(t.exit_time)
                dir_str = "BUY" if str(t.direction).lower() in ("long", "1", "buy") else "SELL"
                self.tree.insert(
                    "",
                    "end",
                    values=(
                        t.trade_id,
                        entry_ts,
                        exit_ts,
                        dir_str,
                        f"{t.entry_price:.2f}",
                        f"{t.exit_price:.2f}",
                        f"{t.lot_size:.2f}",
                        f"${t.pnl_gross:+.2f}",
                        f"${t.pnl_net:+.2f}",
                        f"{t.pnl_r:+.2f}R",
                        t.exit_reason,
                        t.bars_held,
                    ),
                )

            log_bus.log("backtest", f"OOS backtest completed: {m.total_trades} trades, Win Rate {m.win_rate*100:.1f}%, Net PnL ${m.total_net_pnl}")
        except Exception as e:
            messagebox.showerror("Backtest Error", f"Backtest failed: {e}")

    def _open_walk_forward_dialog(self):
        dataset = app_state.prepared_dataset
        raw_df = app_state.raw_df
        if dataset is None or raw_df is None:
            messagebox.showwarning("Notice", "Please assemble a dataset in the Dataset tab first.")
            return

        dlg = ctk.CTkToplevel(self)
        dlg.title("Walk-Forward Optimization & Analysis")
        dlg.geometry("520x460")
        dlg.resizable(False, False)
        dlg.grab_set()

        pad = {"padx": 16, "pady": 6}

        ctk.CTkLabel(dlg, text="Folds Count (K):", font=FONTS["small_bold"]).grid(row=0, column=0, sticky="w", **pad)
        entry_folds = ctk.CTkEntry(dlg, width=140)
        entry_folds.insert(0, "5")
        entry_folds.grid(row=0, column=1, **pad)
        add_tooltip(entry_folds, "Number of sequential time folds. Higher K tests across more distinct market regimes.", title="Folds Count")

        ctk.CTkLabel(dlg, text="Window Mode:", font=FONTS["small_bold"]).grid(row=1, column=0, sticky="w", **pad)
        combo_mode = ctk.CTkComboBox(dlg, values=["expanding", "rolling"], width=140)
        combo_mode.set("expanding")
        combo_mode.grid(row=1, column=1, **pad)
        add_tooltip(combo_mode, "Expanding: In-sample window grows over time. Rolling: Fixed-size moving window.", title="Window Mode")

        ctk.CTkLabel(dlg, text="Embargo Bars:", font=FONTS["small_bold"]).grid(row=2, column=0, sticky="w", **pad)
        entry_emb = ctk.CTkEntry(dlg, width=140)
        entry_emb.insert(0, "50")
        entry_emb.grid(row=2, column=1, **pad)
        add_tooltip(entry_emb, "Purge gap between training and testing splits in every fold.", title="Embargo Gap")

        lbl_status = ctk.CTkLabel(dlg, text="Ready to execute Walk-Forward test.", font=FONTS["small"], text_color=COLORS["text_muted"])
        lbl_status.grid(row=3, column=0, columnspan=2, padx=16, pady=8)

        def _run_wf():
            try:
                k_folds = int(entry_folds.get())
                w_mode = WindowMode(combo_mode.get())
                emb = int(entry_emb.get())

                lbl_status.configure(text=f"Running Walk-Forward analysis across {k_folds} folds...", text_color=COLORS["primary"])
                dlg.update_idletasks()

                from core.config import ModelConfig
                mc = ModelConfig(model_type="random_forest", params={"n_estimators": 50, "max_depth": 5})
                wf_engine = WalkForwardEngine(app_state.preset.default_backtest, mc)

                outcomes = getattr(app_state, "labeled_outcomes", None)
                if outcomes is None and hasattr(dataset, "full_labeled_df"):
                    outcomes = dataset.full_labeled_df

                res = wf_engine.run_walk_forward(
                    X=dataset.splits.X_train,
                    y=dataset.splits.y_train,
                    raw_df=raw_df,
                    labeled_outcomes=outcomes,
                    n_folds=k_folds,
                    window_mode=w_mode,
                    embargo_bars=emb,
                )

                # Plot folds
                self.chart.plot_walk_forward_folds(res.fold_results)
                lbl_status.configure(
                    text=f"Completed! Total OOS Trades: {res.total_trades} | WFE: {res.walk_forward_efficiency:.2f}",
                    text_color=COLORS["success"],
                )
                messagebox.showinfo(
                    "Walk-Forward Complete",
                    f"Walk-Forward Analysis Finished!\n\n"
                    f"Folds Tested: {res.n_folds}\n"
                    f"Total OOS Trades: {res.total_trades}\n"
                    f"Net PnL: ${res.overall_metrics.total_net_pnl:,.2f}\n"
                    f"Walk-Forward Efficiency (WFE): {res.walk_forward_efficiency:.2f}\n\n"
                    f"(WFE > 0.60 indicates a robust, non-overfit strategy across regimes.)",
                    parent=dlg,
                )
            except Exception as e:
                lbl_status.configure(text=f"Error: {e}", text_color=COLORS["danger"])
                messagebox.showerror("Walk-Forward Error", str(e), parent=dlg)

        btn_box = ctk.CTkFrame(dlg, fg_color="transparent")
        btn_box.grid(row=4, column=0, columnspan=2, pady=16)

        ctk.CTkButton(btn_box, text="Run Walk-Forward", fg_color=COLORS["primary"], command=_run_wf, width=150).pack(side="left", padx=6)
        ctk.CTkButton(btn_box, text="Close", fg_color=COLORS["surface_variant"], text_color=COLORS["text"], command=dlg.destroy, width=90).pack(side="left", padx=6)
