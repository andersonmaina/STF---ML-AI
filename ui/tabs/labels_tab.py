"""
Labels Tab.
Clean iOS / Meta design:
- Triple Barrier labeling configuration (TP / SL / Timeout)
- Fixed Horizon labeling configuration
- Distribution cards clearly indicating class counts, percentages, and win/loss balance
- Informative tooltips on every parameter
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
from ui.tooltip import add_tooltip


class LabelsTab(ctk.CTkFrame):
    """Tab for configuring and inspecting forward labels."""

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
            text="Target Label Generation",
            font=FONTS["title"],
            text_color=COLORS["text"],
        )
        title.pack(side="left", padx=16, pady=12)

        btn_compute = ctk.CTkButton(
            toolbar,
            text="Compute & Inspect Labels",
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            font=FONTS["small_bold"],
            corner_radius=6,
            height=30,
            command=self._compute_and_preview,
        )
        btn_compute.pack(side="right", padx=16, pady=10)
        add_tooltip(
            btn_compute,
            "Applies label rules forward across loaded historical bars and calculates class distributions.",
            title="Compute Labels",
        )

        # Main Split
        split = ctk.CTkFrame(self, fg_color="transparent")
        split.pack(fill="both", expand=True, padx=10, pady=(0, 6))

        # Left Column: Configuration Forms
        left_col = ctk.CTkFrame(
            split,
            fg_color=COLORS["surface"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=8,
            width=420,
        )
        left_col.pack(side="left", fill="both", padx=(0, 6), pady=0)
        left_col.pack_propagate(False)

        ctk.CTkLabel(left_col, text="Label Strategy", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=16, pady=(12, 4))

        # Mode Selector
        self.label_mode_var = ctk.StringVar(value="triple_barrier")
        seg = ctk.CTkSegmentedButton(
            left_col,
            values=["triple_barrier", "fixed_horizon"],
            variable=self.label_mode_var,
            command=self._on_mode_change,
            selected_color=COLORS["primary"],
            selected_hover_color=COLORS["primary_hover"],
            height=28,
        )
        seg.pack(fill="x", padx=16, pady=6)
        add_tooltip(
            seg,
            "Triple Barrier: Simulates real TP/SL orders with timeouts. Fixed Horizon: Predicts return direction N bars ahead.",
            title="Label Strategy Mode",
        )

        # Triple Barrier Frame
        self.tb_frame = ctk.CTkFrame(left_col, fg_color=COLORS["surface_variant"], corner_radius=6)
        self.tb_frame.pack(fill="both", expand=True, padx=16, pady=(4, 12))

        ctk.CTkLabel(self.tb_frame, text="Triple Barrier Parameters", font=FONTS["small_bold"], text_color=COLORS["text"]).grid(row=0, column=0, columnspan=2, padx=12, pady=(10, 6), sticky="w")

        ctk.CTkLabel(self.tb_frame, text="Barrier Scale:", font=FONTS["small"]).grid(row=1, column=0, sticky="w", padx=12, pady=5)
        self.combo_barrier_type = ctk.CTkComboBox(self.tb_frame, values=["atr_multiple", "fixed_points", "percentage"], width=150)
        self.combo_barrier_type.set("atr_multiple")
        self.combo_barrier_type.grid(row=1, column=1, padx=12, pady=5)
        add_tooltip(self.combo_barrier_type, "atr_multiple adapts barrier distance dynamically to current market volatility.", title="Barrier Scaling")

        ctk.CTkLabel(self.tb_frame, text="Stop Loss (SL):", font=FONTS["small"]).grid(row=2, column=0, sticky="w", padx=12, pady=5)
        self.entry_sl_mult = ctk.CTkEntry(self.tb_frame, width=150)
        self.entry_sl_mult.insert(0, "1.0")
        self.entry_sl_mult.grid(row=2, column=1, padx=12, pady=5)
        add_tooltip(self.entry_sl_mult, "Stop Loss barrier distance (e.g. 1.0x ATR). Represents risk unit (1R).", title="Stop Loss Multiplier")

        ctk.CTkLabel(self.tb_frame, text="Take Profit (TP):", font=FONTS["small"]).grid(row=3, column=0, sticky="w", padx=12, pady=5)
        self.entry_tp_mult = ctk.CTkEntry(self.tb_frame, width=150)
        self.entry_tp_mult.insert(0, "2.0")
        self.entry_tp_mult.grid(row=3, column=1, padx=12, pady=5)
        add_tooltip(self.entry_tp_mult, "Take Profit barrier distance (e.g. 2.0x ATR = 2:1 Reward:Risk ratio).", title="Take Profit Multiplier")

        ctk.CTkLabel(self.tb_frame, text="Max Hold (Bars):", font=FONTS["small"]).grid(row=4, column=0, sticky="w", padx=12, pady=5)
        self.entry_timeout = ctk.CTkEntry(self.tb_frame, width=150)
        self.entry_timeout.insert(0, "50")
        self.entry_timeout.grid(row=4, column=1, padx=12, pady=5)
        add_tooltip(self.entry_timeout, "Timeout vertical barrier: exits trade if neither TP nor SL is touched within N bars.", title="Timeout Limit")

        ctk.CTkLabel(self.tb_frame, text="Same-Bar Rule:", font=FONTS["small"]).grid(row=5, column=0, sticky="w", padx=12, pady=5)
        self.combo_same_bar = ctk.CTkComboBox(self.tb_frame, values=["conservative_sl", "optimistic_tp"], width=150)
        self.combo_same_bar.set("conservative_sl")
        self.combo_same_bar.grid(row=5, column=1, padx=12, pady=5)
        add_tooltip(self.combo_same_bar, "Conservative: If high and low of the same bar touch both TP and SL, assume SL hit first (loss).", title="Same-Bar Conflict")

        # Fixed Horizon Frame (hidden by default)
        self.fh_frame = ctk.CTkFrame(left_col, fg_color=COLORS["surface_variant"], corner_radius=6)

        ctk.CTkLabel(self.fh_frame, text="Fixed Horizon Parameters", font=FONTS["small_bold"], text_color=COLORS["text"]).grid(row=0, column=0, columnspan=2, padx=12, pady=(10, 6), sticky="w")

        ctk.CTkLabel(self.fh_frame, text="Forward Bars (N):", font=FONTS["small"]).grid(row=1, column=0, sticky="w", padx=12, pady=5)
        self.entry_horizon = ctk.CTkEntry(self.fh_frame, width=150)
        self.entry_horizon.insert(0, "5")
        self.entry_horizon.grid(row=1, column=1, padx=12, pady=5)
        add_tooltip(self.entry_horizon, "Number of bars ahead to measure price return.", title="Horizon Bars")

        ctk.CTkLabel(self.fh_frame, text="Task Type:", font=FONTS["small"]).grid(row=2, column=0, sticky="w", padx=12, pady=5)
        self.combo_fh_task = ctk.CTkComboBox(self.fh_frame, values=["binary", "multiclass", "regression"], width=150)
        self.combo_fh_task.set("binary")
        self.combo_fh_task.grid(row=2, column=1, padx=12, pady=5)
        add_tooltip(self.combo_fh_task, "Binary: Up/Down. Multiclass: Up/Neutral/Down with dead-zone. Regression: Continuous future return.", title="Task Type")

        ctk.CTkLabel(self.fh_frame, text="Dead-zone Threshold:", font=FONTS["small"]).grid(row=3, column=0, sticky="w", padx=12, pady=5)
        self.entry_dead_zone = ctk.CTkEntry(self.fh_frame, width=150)
        self.entry_dead_zone.insert(0, "0.0005")
        self.entry_dead_zone.grid(row=3, column=1, padx=12, pady=5)
        add_tooltip(self.entry_dead_zone, "Absolute return threshold below which price action is classified as Flat/Neutral (0).", title="Dead-zone Threshold")

        # Right Column: Inspection Cards & Table
        right_col = ctk.CTkFrame(
            split,
            fg_color=COLORS["surface"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=8,
        )
        right_col.pack(side="right", fill="both", expand=True, padx=0, pady=0)

        ctk.CTkLabel(right_col, text="Label Class Distribution & Outcomes", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=16, pady=(12, 4))

        # Distribution Cards
        cards_frame = ctk.CTkFrame(right_col, fg_color="transparent")
        cards_frame.pack(fill="x", padx=12, pady=4)

        self.card_pos = self._create_card(cards_frame, "Take Profit (Win)", "0", "0.0%", COLORS["success"])
        self.card_pos.pack(side="left", fill="x", expand=True, padx=4)
        add_tooltip(self.card_pos, "Class +1: Trades that successfully reached Take Profit barrier before timeout or stop.", title="Take Profit Outcomes")

        self.card_neg = self._create_card(cards_frame, "Stop Loss (Loss)", "0", "0.0%", COLORS["danger"])
        self.card_neg.pack(side="left", fill="x", expand=True, padx=4)
        add_tooltip(self.card_neg, "Class -1: Trades that hit Stop Loss barrier first.", title="Stop Loss Outcomes")

        self.card_flat = self._create_card(cards_frame, "Timeout / Neutral", "0", "0.0%", COLORS["text_muted"])
        self.card_flat.pack(side="left", fill="x", expand=True, padx=4)
        add_tooltip(self.card_flat, "Class 0: Positions that timed out before touching either profit or stop barrier.", title="Timeout Outcomes")

        # Imbalance warning banner
        self.lbl_imbalance = ctk.CTkLabel(
            right_col,
            text="Compute labels to inspect class balance.",
            font=FONTS["small_bold"],
            text_color=COLORS["text_muted"],
            padx=16,
        )
        self.lbl_imbalance.pack(anchor="w", padx=12, pady=4)

        # Labeled Bars Table
        ctk.CTkLabel(right_col, text="Sample Labeled Bars", font=FONTS["small_bold"], text_color=COLORS["text"]).pack(anchor="w", padx=16, pady=(8, 2))

        table_frame = ctk.CTkFrame(right_col, fg_color=COLORS["surface_variant"], corner_radius=6)
        table_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        self.tree = ttk.Treeview(
            table_frame,
            columns=("Timestamp", "Close", "Label", "Outcome", "PnL (R)", "Holding Bars"),
            show="headings",
        )
        col_specs = [
            ("Timestamp", 150, "w"),
            ("Close", 85, "e"),
            ("Label", 60, "center"),
            ("Outcome", 110, "center"),
            ("PnL (R)", 85, "center"),
            ("Holding Bars", 90, "center"),
        ]
        for c, w, al in col_specs:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=w, anchor=al)
        self.tree.pack(fill="both", expand=True, padx=4, pady=4)

    def _create_card(self, parent, title: str, count: str, pct: str, color):
        card = ctk.CTkFrame(parent, fg_color=COLORS["surface_variant"], corner_radius=6)
        ctk.CTkLabel(card, text=title, font=FONTS["small"], text_color=COLORS["text_muted"]).pack(pady=(8, 1))
        lbl_val = ctk.CTkLabel(card, text=f"{count} ({pct})", font=FONTS["header"], text_color=color)
        lbl_val.pack(pady=(0, 8))
        card.lbl_val = lbl_val
        return card

    def _on_mode_change(self, val):
        if val == "fixed_horizon":
            self.tb_frame.pack_forget()
            self.fh_frame.pack(fill="both", expand=True, padx=16, pady=(4, 12))
        else:
            self.fh_frame.pack_forget()
            self.tb_frame.pack(fill="both", expand=True, padx=16, pady=(4, 12))

    def _compute_and_preview(self):
        df = app_state.raw_df
        if df is None:
            messagebox.showwarning("Notice", "Please load a dataset in the Data tab first.")
            return

        mode = self.label_mode_var.get()

        try:
            if mode == "triple_barrier":
                b_type = BarrierType(self.combo_barrier_type.get())
                sl = float(self.entry_sl_mult.get())
                tp = float(self.entry_tp_mult.get())
                to = int(self.entry_timeout.get())
                same_bar = SameBarConflictRule(self.combo_same_bar.get())

                tb_cfg = TripleBarrierConfig(
                    barrier_type=b_type,
                    sl_multiplier=sl,
                    tp_multiplier=tp,
                    timeout_bars=to,
                    same_bar_rule=same_bar,
                )
                labeler = TripleBarrierLabeler(tb_cfg)
                res_df = labeler.create_labels(df)
            else:
                h = int(self.entry_horizon.get())
                task = self.combo_fh_task.get()
                dz = float(self.entry_dead_zone.get())
                fh_cfg = FixedHorizonConfig(horizon_bars=h, task_type=task, dead_zone_threshold=dz)
                labeler = FixedHorizonLabeler(fh_cfg)
                res_df = labeler.create_labels(df)

            # Store in app state
            app_state.set_labeled_outcomes(res_df)

            # Distribution stats
            labels = res_df["label"].dropna()
            total = len(labels)
            pos_cnt = int((labels == 1).sum())
            neg_cnt = int((labels == -1).sum())
            flat_cnt = int((labels == 0).sum())

            self.card_pos.lbl_val.configure(text=f"{pos_cnt:,} ({pos_cnt/total*100:.1f}%)")
            self.card_neg.lbl_val.configure(text=f"{neg_cnt:,} ({neg_cnt/total*100:.1f}%)")
            self.card_flat.lbl_val.configure(text=f"{flat_cnt:,} ({flat_cnt/total*100:.1f}%)")

            # Check balance
            max_class_pct = max(pos_cnt, neg_cnt, flat_cnt) / total
            if max_class_pct > 0.65:
                self.lbl_imbalance.configure(
                    text=f"Class Imbalance Alert: Dominant class represents {max_class_pct*100:.1f}% of bars. Consider adjusting barrier ratios.",
                    text_color=COLORS["warning"],
                )
            else:
                self.lbl_imbalance.configure(
                    text="Class Balance Healthy: No severe class skew detected.",
                    text_color=COLORS["success"],
                )

            # Populate table with recent bars
            for item in self.tree.get_children():
                self.tree.delete(item)

            tail = res_df.tail(25)
            for ts, row in tail.iterrows():
                ts_str = ts.strftime("%Y-%m-%d %H:%M") if hasattr(ts, "strftime") else str(ts)
                lbl_val = int(row.get("label", 0))
                reason = str(row.get("exit_reason", "-"))
                pnl_r = float(row.get("pnl_r", 0.0))
                bars = int(row.get("bars_to_exit", 0))
                self.tree.insert(
                    "",
                    "end",
                    values=(
                        ts_str,
                        f"{row.get('close', 0.0):.2f}",
                        lbl_val,
                        reason,
                        f"{pnl_r:+.2f}R",
                        bars,
                    ),
                )

            messagebox.showinfo("Labels Computed", f"Computed {len(res_df):,} forward labeled bars successfully.")
        except Exception as e:
            messagebox.showerror("Label Error", f"Failed to compute labels: {e}")
