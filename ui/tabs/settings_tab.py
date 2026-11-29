"""
Settings Tab.
Provides:
- Instrument Preset switcher and editor (XAUUSD first)
- Default cost parameters (Spread, Slippage, Commission per lot)
- In-memory cache management
- Color theme switcher
"""

import tkinter as tk
from tkinter import messagebox
import customtkinter as ctk

from core.project.preset import preset_manager
from ui.state import app_state
from ui.theme import COLORS, FONTS


class SettingsTab(ctk.CTkFrame):
    """Tab for global configuration, instrument presets, and cost assumptions."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._build_ui()

    def _build_ui(self):
        # Header toolbar
        toolbar = ctk.CTkFrame(self, fg_color=COLORS["surface"])
        toolbar.pack(fill="x", padx=10, pady=(10, 5))

        title = ctk.CTkLabel(toolbar, text="Global Settings & Instrument Presets", font=FONTS["title"], text_color=COLORS["text"])
        title.pack(side="left", padx=15, pady=10)

        btn_save = ctk.CTkButton(
            toolbar,
            text="Save Preset Defaults",
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            font=FONTS["body_bold"],
            command=self._save_preset_settings,
        )
        btn_save.pack(side="right", padx=15, pady=10)

        # Main Split
        split = ctk.CTkFrame(self, fg_color="transparent")
        split.pack(fill="both", expand=True, padx=10, pady=5)

        # Left Column: Presets & Instrument Specs
        left_col = ctk.CTkFrame(split, fg_color=COLORS["surface"], width=460)
        left_col.pack(side="left", fill="both", padx=(0, 5), pady=5)
        left_col.pack_propagate(False)

        ctk.CTkLabel(left_col, text="Active Preset: XAUUSD", font=FONTS["header"], text_color=COLORS["accent"]).pack(anchor="w", padx=15, pady=(10, 5))

        spec_box = ctk.CTkFrame(left_col, fg_color=COLORS["surface_variant"])
        spec_box.pack(fill="x", padx=15, pady=5)

        p = app_state.preset
        ctk.CTkLabel(spec_box, text="Contract Size:").grid(row=0, column=0, sticky="w", padx=10, pady=4)
        self.entry_contract = ctk.CTkEntry(spec_box, width=120)
        self.entry_contract.insert(0, str(p.contract_size))
        self.entry_contract.grid(row=0, column=1, sticky="w", padx=10, pady=4)

        ctk.CTkLabel(spec_box, text="Point Size:").grid(row=1, column=0, sticky="w", padx=10, pady=4)
        self.entry_point = ctk.CTkEntry(spec_box, width=120)
        self.entry_point.insert(0, str(p.point_size))
        self.entry_point.grid(row=1, column=1, sticky="w", padx=10, pady=4)

        ctk.CTkLabel(spec_box, text="Default Timeframe:").grid(row=2, column=0, sticky="w", padx=10, pady=4)
        self.combo_tf = ctk.CTkComboBox(spec_box, values=["M1", "M5", "M15", "M30", "H1", "H4", "D1"], width=120)
        self.combo_tf.set(p.default_timeframe)
        self.combo_tf.grid(row=2, column=1, sticky="w", padx=10, pady=4)

        # Right Column: Friction Costs & Cache Management
        right_col = ctk.CTkFrame(split, fg_color=COLORS["surface"])
        right_col.pack(side="right", fill="both", expand=True, padx=(5, 0), pady=5)

        ctk.CTkLabel(right_col, text="Execution Costs & Slippage", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=15, pady=(10, 5))

        costs_box = ctk.CTkFrame(right_col, fg_color=COLORS["surface_variant"])
        costs_box.pack(fill="x", padx=15, pady=5)

        costs = p.costs
        ctk.CTkLabel(costs_box, text="Spread (Pips):").grid(row=0, column=0, sticky="w", padx=10, pady=4)
        self.entry_spread = ctk.CTkEntry(costs_box, width=120)
        self.entry_spread.insert(0, str(costs.spread_pips))
        self.entry_spread.grid(row=0, column=1, sticky="w", padx=10, pady=4)

        ctk.CTkLabel(costs_box, text="Slippage (Pips):").grid(row=1, column=0, sticky="w", padx=10, pady=4)
        self.entry_slippage = ctk.CTkEntry(costs_box, width=120)
        self.entry_slippage.insert(0, str(costs.slippage_pips))
        self.entry_slippage.grid(row=1, column=1, sticky="w", padx=10, pady=4)

        ctk.CTkLabel(costs_box, text="Commission ($/Lot):").grid(row=2, column=0, sticky="w", padx=10, pady=4)
        self.entry_comm = ctk.CTkEntry(costs_box, width=120)
        self.entry_comm.insert(0, str(costs.commission_per_lot))
        self.entry_comm.grid(row=2, column=1, sticky="w", padx=10, pady=4)

        # Cache purge button
        ctk.CTkLabel(right_col, text="Cache Maintenance", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=15, pady=(20, 5))
        btn_purge = ctk.CTkButton(
            right_col,
            text="Purge In-Memory LRU Cache",
            fg_color=COLORS["danger"],
            command=self._purge_cache,
        )
        btn_purge.pack(anchor="w", padx=15, pady=5)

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
        messagebox.showinfo("Cache", "In-memory LRU cache purged.")
