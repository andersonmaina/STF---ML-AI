"""
Settings Tab.
Clean iOS / Meta design:
- Instrument Preset specs (contract size, point size, default timeframe)
- Execution friction costs (spread, slippage, commission per lot)
- In-memory cache maintenance
- Tooltips on all inputs
"""

import tkinter as tk
from tkinter import messagebox
import customtkinter as ctk

from core.project.preset import preset_manager
from ui.state import app_state
from ui.theme import COLORS, FONTS
from ui.tooltip import add_tooltip


class SettingsTab(ctk.CTkFrame):
    """Tab for global configuration, instrument presets, and cost assumptions."""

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
            text="Instrument Presets & Cost Settings",
            font=FONTS["title"],
            text_color=COLORS["text"],
        )
        title.pack(side="left", padx=16, pady=12)

        btn_save = ctk.CTkButton(
            toolbar,
            text="Save Preset Defaults",
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            font=FONTS["small_bold"],
            corner_radius=6,
            height=30,
            command=self._save_preset_settings,
        )
        btn_save.pack(side="right", padx=16, pady=10)
        add_tooltip(btn_save, "Persists the updated instrument specifications and cost assumptions to presets/XAUUSD.json.", title="Save Settings")

        # Main Split
        split = ctk.CTkFrame(self, fg_color="transparent")
        split.pack(fill="both", expand=True, padx=10, pady=(0, 6))

        # Left Column: Presets & Instrument Specs
        left_col = ctk.CTkFrame(
            split,
            fg_color=COLORS["surface"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=8,
            width=430,
        )
        left_col.pack(side="left", fill="both", padx=(0, 6), pady=0)
        left_col.pack_propagate(False)

        p = app_state.preset
        ctk.CTkLabel(left_col, text=f"Instrument Specs: {p.symbol}", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=16, pady=(12, 4))

        spec_box = ctk.CTkFrame(left_col, fg_color=COLORS["surface_variant"], corner_radius=6)
        spec_box.pack(fill="x", padx=16, pady=4)

        ctk.CTkLabel(spec_box, text="Contract Sizing:", font=FONTS["small"]).grid(row=0, column=0, sticky="w", padx=12, pady=5)
        self.entry_contract = ctk.CTkEntry(spec_box, width=130)
        self.entry_contract.insert(0, str(p.contract_size))
        self.entry_contract.grid(row=0, column=1, sticky="w", padx=12, pady=5)
        add_tooltip(self.entry_contract, "Units per standard lot (e.g. 100 ounces for Gold XAUUSD).", title="Contract Size")

        ctk.CTkLabel(spec_box, text="Point Size:", font=FONTS["small"]).grid(row=1, column=0, sticky="w", padx=12, pady=5)
        self.entry_point = ctk.CTkEntry(spec_box, width=130)
        self.entry_point.insert(0, str(p.point_size))
        self.entry_point.grid(row=1, column=1, sticky="w", padx=12, pady=5)
        add_tooltip(self.entry_point, "Minimum price fluctuation (e.g. 0.01 for 2-decimal gold pricing).", title="Point Size")

        ctk.CTkLabel(spec_box, text="Default Interval:", font=FONTS["small"]).grid(row=2, column=0, sticky="w", padx=12, pady=5)
        self.combo_tf = ctk.CTkComboBox(spec_box, values=["M1", "M5", "M15", "M30", "H1", "H4", "D1"], width=130)
        self.combo_tf.set(p.default_timeframe)
        self.combo_tf.grid(row=2, column=1, sticky="w", padx=12, pady=5)
        add_tooltip(self.combo_tf, "Base timeframe for strategy calculations.", title="Default Timeframe")

        # Right Column: Friction Costs & Cache Management
        right_col = ctk.CTkFrame(
            split,
            fg_color=COLORS["surface"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=8,
        )
        right_col.pack(side="right", fill="both", expand=True, padx=0, pady=0)

        ctk.CTkLabel(right_col, text="Friction Costs & Broker Execution", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=16, pady=(12, 4))

        costs_box = ctk.CTkFrame(right_col, fg_color=COLORS["surface_variant"], corner_radius=6)
        costs_box.pack(fill="x", padx=16, pady=4)

        costs = p.costs
        ctk.CTkLabel(costs_box, text="Spread (Pips):", font=FONTS["small"]).grid(row=0, column=0, sticky="w", padx=12, pady=5)
        self.entry_spread = ctk.CTkEntry(costs_box, width=130)
        self.entry_spread.insert(0, str(costs.spread_pips))
        self.entry_spread.grid(row=0, column=1, sticky="w", padx=12, pady=5)
        add_tooltip(self.entry_spread, "Typical broker bid-ask spread deducted on market entry (e.g. 2.0 pips).", title="Spread Cost")

        ctk.CTkLabel(costs_box, text="Slippage (Pips):", font=FONTS["small"]).grid(row=1, column=0, sticky="w", padx=12, pady=5)
        self.entry_slippage = ctk.CTkEntry(costs_box, width=130)
        self.entry_slippage.insert(0, str(costs.slippage_pips))
        self.entry_slippage.grid(row=1, column=1, sticky="w", padx=12, pady=5)
        add_tooltip(self.entry_slippage, "Adverse price deviation on entry and exit orders due to market impact / delay.", title="Slippage")

        ctk.CTkLabel(costs_box, text="Commission ($/Lot):", font=FONTS["small"]).grid(row=2, column=0, sticky="w", padx=12, pady=5)
        self.entry_comm = ctk.CTkEntry(costs_box, width=130)
        self.entry_comm.insert(0, str(costs.commission_per_lot))
        self.entry_comm.grid(row=2, column=1, sticky="w", padx=12, pady=5)
        add_tooltip(self.entry_comm, "Broker round-turn commission fee per 1.0 standard lot.", title="Commission")

        # Cache purge button
        ctk.CTkLabel(right_col, text="Cache Maintenance", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=16, pady=(16, 4))
        btn_purge = ctk.CTkButton(
            right_col,
            text="Purge In-Memory Cache",
            fg_color=COLORS["surface_variant"],
            hover_color=COLORS["danger"],
            text_color=COLORS["danger"],
            font=FONTS["small_bold"],
            corner_radius=6,
            height=30,
            command=self._purge_cache,
        )
        btn_purge.pack(anchor="w", padx=16, pady=4)
        add_tooltip(btn_purge, "Clears the active in-memory LRU cache to force fresh reloads from disk.", title="Purge Cache")

    def _save_preset_settings(self):
        try:
            p = app_state.preset
            p.contract_size = float(self.entry_contract.get())
            p.point_size = float(self.entry_point.get())
            p.default_timeframe = self.combo_tf.get()
            p.costs.spread_pips = float(self.entry_spread.get())
            p.costs.slippage_pips = float(self.entry_slippage.get())
            p.costs.commission_per_lot = float(self.entry_comm.get())

            preset_manager.save_preset(p.symbol, p)
            messagebox.showinfo("Saved", f"Settings for preset '{p.symbol}' saved successfully!")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save settings: {e}")

    def _purge_cache(self):
        app_state.storage.cache.invalidate()
        messagebox.showinfo("Cache Purged", "In-memory LRU cache was successfully cleared.")
