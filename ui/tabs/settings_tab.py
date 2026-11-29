"""
Settings Tab.
Clean iOS / Meta design:
- Instrument Preset specs (contract size, point size, default timeframe)
- Execution friction costs (spread, slippage, commission per lot)
- In-memory cache maintenance
- Tooltips on all inputs
"""

import threading
import tkinter as tk
from tkinter import messagebox
import customtkinter as ctk

from core.data.mt5_source import MT5DataSource, load_mt5_credentials, save_mt5_credentials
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
            width=450,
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

        # MetaTrader 5 Account & Terminal Settings
        ctk.CTkLabel(left_col, text="MetaTrader 5 Account & Broker Login", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=16, pady=(16, 4))

        mt5_box = ctk.CTkFrame(left_col, fg_color=COLORS["surface_variant"], corner_radius=6)
        mt5_box.pack(fill="x", padx=16, pady=4)

        creds = load_mt5_credentials()

        ctk.CTkLabel(mt5_box, text="Account Login:", font=FONTS["small"]).grid(row=0, column=0, sticky="w", padx=12, pady=4)
        self.entry_mt5_login = ctk.CTkEntry(mt5_box, width=170)
        if creds.get("login"):
            self.entry_mt5_login.insert(0, str(creds["login"]))
        self.entry_mt5_login.grid(row=0, column=1, sticky="w", padx=12, pady=4)
        add_tooltip(self.entry_mt5_login, "Your MT5 numeric trading account number.", title="MT5 Login")

        ctk.CTkLabel(mt5_box, text="Password:", font=FONTS["small"]).grid(row=1, column=0, sticky="w", padx=12, pady=4)
        self.entry_mt5_pwd = ctk.CTkEntry(mt5_box, width=170, show="*")
        if creds.get("password"):
            self.entry_mt5_pwd.insert(0, creds["password"])
        self.entry_mt5_pwd.grid(row=1, column=1, sticky="w", padx=12, pady=4)
        add_tooltip(self.entry_mt5_pwd, "Account password (stored locally with obfuscation, never uploaded or written to project files).", title="MT5 Password")

        ctk.CTkLabel(mt5_box, text="Server Name:", font=FONTS["small"]).grid(row=2, column=0, sticky="w", padx=12, pady=4)
        self.entry_mt5_server = ctk.CTkEntry(mt5_box, width=170)
        if creds.get("server"):
            self.entry_mt5_server.insert(0, creds["server"])
        self.entry_mt5_server.grid(row=2, column=1, sticky="w", padx=12, pady=4)
        add_tooltip(self.entry_mt5_server, "Exact broker MT5 server name (e.g. MetaQuotes-Demo, IC-Markets-Live).", title="Broker Server")

        ctk.CTkLabel(mt5_box, text="Terminal Path:", font=FONTS["small"]).grid(row=3, column=0, sticky="w", padx=12, pady=4)
        self.entry_mt5_path = ctk.CTkEntry(mt5_box, width=170)
        if creds.get("path_to_terminal"):
            self.entry_mt5_path.insert(0, creds["path_to_terminal"])
        self.entry_mt5_path.grid(row=3, column=1, sticky="w", padx=12, pady=4)
        add_tooltip(self.entry_mt5_path, "Optional path to terminal64.exe (leave empty to autodetect default MT5 installation).", title="Terminal Path")

        # Buttons for MT5
        mt5_btn_row = ctk.CTkFrame(left_col, fg_color="transparent")
        mt5_btn_row.pack(fill="x", padx=16, pady=6)

        btn_test_mt5 = ctk.CTkButton(
            mt5_btn_row,
            text="Test MT5 Connection",
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            font=FONTS["small_bold"],
            corner_radius=6,
            height=28,
            command=self._test_mt5_connection,
        )
        btn_test_mt5.pack(side="left", padx=(0, 6))

        btn_save_mt5 = ctk.CTkButton(
            mt5_btn_row,
            text="Save MT5 Login",
            fg_color=COLORS["surface_variant"],
            hover_color=COLORS["border"],
            text_color=COLORS["text"],
            font=FONTS["small_bold"],
            corner_radius=6,
            height=28,
            command=self._save_mt5_login,
        )
        btn_save_mt5.pack(side="left")

        self.lbl_mt5_status = ctk.CTkLabel(
            left_col,
            text="MT5: Credentials loaded.",
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
            wraplength=420,
            justify="left",
        )
        self.lbl_mt5_status.pack(anchor="w", padx=16, pady=(2, 6))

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

    def _save_mt5_login(self):
        login_str = self.entry_mt5_login.get().strip()
        login = int(login_str) if login_str.isdigit() else None
        pwd = self.entry_mt5_pwd.get().strip() or None
        server = self.entry_mt5_server.get().strip() or None
        path = self.entry_mt5_path.get().strip() or None

        save_mt5_credentials(login=login, password=pwd, server=server, path_to_terminal=path)
        self.lbl_mt5_status.configure(
            text="MT5 credentials saved securely.",
            text_color=COLORS["success"],
        )
        messagebox.showinfo("Saved", "MT5 login credentials have been saved locally.")

    def _test_mt5_connection(self):
        self.lbl_mt5_status.configure(
            text="Testing connection to MetaTrader 5...",
            text_color=COLORS["text_muted"],
        )

        def _run():
            login_str = self.entry_mt5_login.get().strip()
            login = int(login_str) if login_str.isdigit() else None
            pwd = self.entry_mt5_pwd.get().strip() or None
            server = self.entry_mt5_server.get().strip() or None
            path = self.entry_mt5_path.get().strip() or None

            source = MT5DataSource(login=login, password=pwd, server=server, path_to_terminal=path)
            ok, msg, info = source.test_connection()

            def _update_ui():
                if ok:
                    self.lbl_mt5_status.configure(
                        text=f"Connected: Account #{info.get('login', '')} ({info.get('server', '')}) | Bal: {info.get('currency', '')} {info.get('balance', 0):,.2f}",
                        text_color=COLORS["success"],
                    )
                    messagebox.showinfo("MT5 Connection", f"Success!\n\n{msg}")
                else:
                    self.lbl_mt5_status.configure(
                        text=f"Failed: {msg[:100]}",
                        text_color=COLORS["danger"],
                    )
                    messagebox.showwarning("MT5 Connection Failed", f"Could not connect:\n{msg}")

            self.after(0, _update_ui)

        threading.Thread(target=_run, daemon=True).start()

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
