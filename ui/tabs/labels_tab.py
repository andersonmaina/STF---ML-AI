"""
Labels Tab.
Form-based configuration of Label plugins:
- Fixed Horizon: horizon bars, regression / binary / multi-class dead-zone
- Triple Barrier: ATR multiple, fixed points, percentage, SL/TP multiples, timeout bars,
  conservative same-bar resolution rule, transaction costs
- Live distribution and class balance metrics preview
"""

import tkinter as tk
from tkinter import ttk, messagebox
import customtkinter as ctk
import pandas as pd

from core.config import BarrierType, SameBarConflictRule, LabelType, FixedHorizonConfig, TripleBarrierConfig, LabelConfig
from core.labels.fixed_horizon import FixedHorizonLabeler
from core.labels.triple_barrier import TripleBarrierLabeler
from ui.state import app_state
from ui.theme import COLORS, FONTS


class LabelsTab(ctk.CTkFrame):
    """Tab for configuring and inspecting forward labels."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._build_ui()

    def _build_ui(self):
        # Header toolbar
        toolbar = ctk.CTkFrame(self, fg_color=COLORS["surface"])
        toolbar.pack(fill="x", padx=10, pady=(10, 5))

        title = ctk.CTkLabel(toolbar, text="Label Engine Configuration", font=FONTS["title"], text_color=COLORS["text"])
        title.pack(side="left", padx=15, pady=10)

        btn_compute = ctk.CTkButton(
            toolbar,
            text="Compute & Inspect Labels",
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            font=FONTS["body_bold"],
            command=self._compute_and_preview,
        )
        btn_compute.pack(side="right", padx=15, pady=10)

        # Main Split
        split = ctk.CTkFrame(self, fg_color="transparent")
        split.pack(fill="both", expand=True, padx=10, pady=5)

        # Left Column: Configuration Forms
        left_col = ctk.CTkFrame(split, fg_color=COLORS["surface"], width=460)
        left_col.pack(side="left", fill="both", padx=(0, 5), pady=5)
        left_col.pack_propagate(False)

        ctk.CTkLabel(left_col, text="Label Strategy", font=FONTS["header"], text_color=COLORS["accent"]).pack(anchor="w", padx=15, pady=(10, 5))

        # Mode Selector
        self.label_mode_var = ctk.StringVar(value="triple_barrier")
        seg = ctk.CTkSegmentedButton(
            left_col,
            values=["triple_barrier", "fixed_horizon"],
            variable=self.label_mode_var,
            command=self._on_mode_change,
        )
        seg.pack(fill="x", padx=15, pady=5)

        # Triple Barrier Frame
        self.tb_frame = ctk.CTkFrame(left_col, fg_color=COLORS["surface_variant"])
        self.tb_frame.pack(fill="both", expand=True, padx=15, pady=10)

        ctk.CTkLabel(self.tb_frame, text="Triple Barrier Parameters (TP / SL / Timeout)", font=FONTS["body_bold"]).grid(row=0, column=0, columnspan=2, padx=10, pady=(10, 5), sticky="w")

        ctk.CTkLabel(self.tb_frame, text="Barrier Type:").grid(row=1, column=0, sticky="w", padx=10, pady=4)
        self.combo_barrier_type = ctk.CTkComboBox(self.tb_frame, values=["atr_multiple", "fixed_points", "percentage"])
        self.combo_barrier_type.set("atr_multiple")
        self.combo_barrier_type.grid(row=1, column=1, padx=10, pady=4)

        ctk.CTkLabel(self.tb_frame, text="Stop Loss (SL) Mult:").grid(row=2, column=0, sticky="w", padx=10, pady=4)
        self.entry_sl_mult = ctk.CTkEntry(self.tb_frame)
        self.entry_sl_mult.insert(0, "1.0")
        self.entry_sl_mult.grid(row=2, column=1, padx=10, pady=4)

        ctk.CTkLabel(self.tb_frame, text="Take Profit (TP) Mult:").grid(row=3, column=0, sticky="w", padx=10, pady=4)
        self.entry_tp_mult = ctk.CTkEntry(self.tb_frame)
        self.entry_tp_mult.insert(0, "2.0")
        self.entry_tp_mult.grid(row=3, column=1, padx=10, pady=4)

        ctk.CTkLabel(self.tb_frame, text="Timeout Bars:").grid(row=4, column=0, sticky="w", padx=10, pady=4)
        self.entry_timeout = ctk.CTkEntry(self.tb_frame)
        self.entry_timeout.insert(0, "50")
        self.entry_timeout.grid(row=4, column=1, padx=10, pady=4)

        ctk.CTkLabel(self.tb_frame, text="Same-Bar Conflict:").grid(row=5, column=0, sticky="w", padx=10, pady=4)
        self.combo_same_bar = ctk.CTkComboBox(self.tb_frame, values=["conservative_sl", "optimistic_tp"])
        self.combo_same_bar.set("conservative_sl")
        self.combo_same_bar.grid(row=5, column=1, padx=10, pady=4)

        ctk.CTkLabel(self.tb_frame, text="ATR Period:").grid(row=6, column=0, sticky="w", padx=10, pady=4)
        self.entry_atr_period = ctk.CTkEntry(self.tb_frame)
        self.entry_atr_period.insert(0, "14")
        self.entry_atr_period.grid(row=6, column=1, padx=10, pady=4)

        # Fixed Horizon Frame (hidden by default)
        self.fh_frame = ctk.CTkFrame(left_col, fg_color=COLORS["surface_variant"])
        ctk.CTkLabel(self.fh_frame, text="Fixed Horizon Parameters", font=FONTS["body_bold"]).grid(row=0, column=0, columnspan=2, padx=10, pady=(10, 5), sticky="w")

        ctk.CTkLabel(self.fh_frame, text="Horizon Bars:").grid(row=1, column=0, sticky="w", padx=10, pady=4)
        self.entry_horizon = ctk.CTkEntry(self.fh_frame)
        self.entry_horizon.insert(0, "5")
        self.entry_horizon.grid(row=1, column=1, padx=10, pady=4)

        ctk.CTkLabel(self.fh_frame, text="Task Type:").grid(row=2, column=0, sticky="w", padx=10, pady=4)
        self.combo_fh_task = ctk.CTkComboBox(self.fh_frame, values=["classification", "regression", "multiclass"])
        self.combo_fh_task.set("classification")
        self.combo_fh_task.grid(row=2, column=1, padx=10, pady=4)

        # Right Column: Distribution & Preview
        right_col = ctk.CTkFrame(split, fg_color=COLORS["surface"])
        right_col.pack(side="right", fill="both", expand=True, padx=(5, 0), pady=5)

        ctk.CTkLabel(right_col, text="Label Class Distribution & Outcomes", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=15, pady=(10, 5))

        # Cards for distribution
        cards_frame = ctk.CTkFrame(right_col, fg_color="transparent")
        cards_frame.pack(fill="x", padx=10, pady=5)

        self.card_tp = self._create_stat_card(cards_frame, "Take Profit (1)", "0 (0.0%)", COLORS["success"])
        self.card_tp.pack(side="left", fill="x", expand=True, padx=5)

        self.card_sl = self._create_stat_card(cards_frame, "Stop Loss (-1)", "0 (0.0%)", COLORS["danger"])
        self.card_sl.pack(side="left", fill="x", expand=True, padx=5)

        self.card_to = self._create_stat_card(cards_frame, "Timeout (0)", "0 (0.0%)", COLORS["text_muted"])
        self.card_to.pack(side="left", fill="x", expand=True, padx=5)

        # Label Preview Table
        ctk.CTkLabel(right_col, text="Recent Labeled Bars", font=FONTS["body_bold"]).pack(anchor="w", padx=15, pady=(10, 2))

        table_frame = ctk.CTkFrame(right_col, fg_color=COLORS["surface_variant"])
        table_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self.tree = ttk.Treeview(table_frame, columns=("Timestamp", "Label", "PnL (R)", "Exit Reason", "Bars Held"), show="headings")
        for col in ("Timestamp", "Label", "PnL (R)", "Exit Reason", "Bars Held"):
            self.tree.heading(col, text=col)
            self.tree.column(col, width=110, anchor="center")
        self.tree.pack(fill="both", expand=True, padx=5, pady=5)

    def _create_stat_card(self, parent, title: str, value: str, color: str):
        card = ctk.CTkFrame(parent, fg_color=COLORS["surface_variant"])
        ctk.CTkLabel(card, text=title, font=FONTS["small"], text_color=COLORS["text_muted"]).pack(pady=(8, 2))
        lbl_val = ctk.CTkLabel(card, text=value, font=FONTS["header"], text_color=color)
        lbl_val.pack(pady=(0, 8))
        card.lbl_val = lbl_val
        return card

    def _on_mode_change(self, mode):
        if mode == "triple_barrier":
            self.fh_frame.pack_forget()
            self.tb_frame.pack(fill="both", expand=True, padx=15, pady=10)
        else:
            self.tb_frame.pack_forget()
            self.fh_frame.pack(fill="both", expand=True, padx=15, pady=10)

    def _compute_and_preview(self):
        df = app_state.raw_df
        if df is None or df.empty:
            messagebox.showwarning("No Data", "Please load or generate data in the Data tab first.")
            return

        try:
            mode = self.label_mode_var.get()
            if mode == "triple_barrier":
                cfg = TripleBarrierConfig(
                    barrier_type=BarrierType(self.combo_barrier_type.get()),
                    sl_atr_mult=float(self.entry_sl_mult.get()),
                    tp_atr_mult=float(self.entry_tp_mult.get()),
                    timeout_bars=int(self.entry_timeout.get()),
                    same_bar_rule=SameBarConflictRule(self.combo_same_bar.get()),
                    atr_period=int(self.entry_atr_period.get()),
                )
                labeler = TripleBarrierLabeler(cfg)
                res = labeler.compute(df)

                # Update state preset default_label
                app_state.preset.default_label = LabelConfig(
                    label_type=LabelType.TRIPLE_BARRIER,
                    triple_barrier=cfg,
                )
            else:
                cfg = FixedHorizonConfig(
                    horizon_bars=int(self.entry_horizon.get()),
                    task=self.combo_fh_task.get(),
                )
                labeler = FixedHorizonLabeler(cfg)
                res = labeler.compute(df)
                app_state.preset.default_label = LabelConfig(
                    label_type=LabelType.FIXED_HORIZON,
                    fixed_horizon=cfg,
                )

            # Update Stat Cards
            dist = res.distribution
            cb = res.class_balance
            self.card_tp.lbl_val.configure(text=f"{dist.get('1', 0):,} ({cb.get('1', 0.0)*100:.1f}%)")
            self.card_sl.lbl_val.configure(text=f"{dist.get('-1', 0):,} ({cb.get('-1', 0.0)*100:.1f}%)")
            self.card_to.lbl_val.configure(text=f"{dist.get('0', 0):,} ({cb.get('0', 0.0)*100:.1f}%)")

            # Update table
            for item in self.tree.get_children():
                self.tree.delete(item)

            slice_df = res.df.tail(20)
            for ts, row in slice_df.iterrows():
                ts_str = ts.strftime("%Y-%m-%d %H:%M") if hasattr(ts, "strftime") else str(ts)
                self.tree.insert(
                    "",
                    "end",
                    values=(
                        ts_str,
                        int(row["label"]) if pd.notnull(row["label"]) else 0,
                        f"{row['pnl_r']:.2f} R",
                        row["exit_reason"],
                        int(row["bars_to_exit"]),
                    ),
                )

        except Exception as e:
            messagebox.showerror("Error", f"Failed to compute labels: {e}")
