"""
Data Manager Tab.
Clean iOS / Meta design:
- Saved datasets catalog
- Real-time data integrity validator with clear diagnostics
- Synthetic Gold generator (Brownian motion with session volatility)
- CSV / Parquet importer
- Live MT5 download dialog
- Every control and metric has informative tooltips
"""

import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import customtkinter as ctk
import pandas as pd

from core.data.base import DataRange
from core.data.csv_source import CSVDataSource
from core.data.generator import SyntheticGoldGenerator
from core.data.validator import DataValidator
from core.logging import log_bus, LogLevel
from ui.state import app_state
from ui.theme import COLORS, FONTS
from ui.tooltip import add_tooltip


class DataTab(ctk.CTkFrame):
    """Tab for managing datasets, importing, generating, and validating."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._build_ui()
        self._refresh_catalog()
        self._refresh_cache_stats()

    def _build_ui(self):
        # Top toolbar
        toolbar = ctk.CTkFrame(self, fg_color=COLORS["surface"], height=52)
        toolbar.pack(fill="x", padx=10, pady=(10, 6))
        toolbar.pack_propagate(False)

        title = ctk.CTkLabel(
            toolbar,
            text="Market Data Library",
            font=FONTS["title"],
            text_color=COLORS["text"],
        )
        title.pack(side="left", padx=16, pady=12)

        # Action buttons
        btn_mt5 = ctk.CTkButton(
            toolbar,
            text="Download from MT5...",
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            font=FONTS["small_bold"],
            corner_radius=6,
            height=30,
            command=self._open_mt5_dialog,
        )
        btn_mt5.pack(side="right", padx=(4, 16), pady=10)
        add_tooltip(
            btn_mt5,
            "Connect to MetaTrader 5 terminal to download live/historical M15 bars directly with broker specs and spreads.",
            title="MetaTrader 5 Source",
        )

        btn_generate = ctk.CTkButton(
            toolbar,
            text="Generate Gold Bars...",
            fg_color=COLORS["surface_variant"],
            hover_color=COLORS["border"],
            text_color=COLORS["text"],
            font=FONTS["small_bold"],
            corner_radius=6,
            height=30,
            command=self._open_generator_dialog,
        )
        btn_generate.pack(side="right", padx=4, pady=10)
        add_tooltip(
            btn_generate,
            "Synthesize realistic geometric Brownian motion Gold (XAUUSD) OHLCV bars with session volatility and drift.",
            title="Synthetic Generator",
        )

        btn_import = ctk.CTkButton(
            toolbar,
            text="Import CSV / Parquet...",
            fg_color=COLORS["surface_variant"],
            hover_color=COLORS["border"],
            text_color=COLORS["text"],
            font=FONTS["small_bold"],
            corner_radius=6,
            height=30,
            command=self._import_file_dialog,
        )
        btn_import.pack(side="right", padx=4, pady=10)
        add_tooltip(
            btn_import,
            "Import custom historical price bars from local CSV or Parquet files with automatic column mapping and timezone conversion.",
            title="File Importer",
        )

        # Split container: Left = Catalog / Cache, Right = Data Preview & Validation
        split_frame = ctk.CTkFrame(self, fg_color="transparent")
        split_frame.pack(fill="both", expand=True, padx=10, pady=(0, 6))

        # Left Column: Catalog & Cache
        left_col = ctk.CTkFrame(
            split_frame,
            fg_color=COLORS["surface"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=8,
            width=380,
        )
        left_col.pack(side="left", fill="y", padx=(0, 6), pady=0)
        left_col.pack_propagate(False)

        cat_title = ctk.CTkLabel(left_col, text="Saved Datasets", font=FONTS["header"], text_color=COLORS["text"])
        cat_title.pack(anchor="w", padx=16, pady=(12, 4))

        # Catalog Listbox (Treeview)
        tree_frame = ctk.CTkFrame(left_col, fg_color=COLORS["surface_variant"], corner_radius=6)
        tree_frame.pack(fill="both", expand=True, padx=12, pady=4)

        self.catalog_tree = ttk.Treeview(tree_frame, columns=("Symbol", "TF", "Bars"), show="headings", height=8)
        self.catalog_tree.heading("Symbol", text="Symbol")
        self.catalog_tree.heading("TF", text="Timeframe")
        self.catalog_tree.heading("Bars", text="Bar Count")
        self.catalog_tree.column("Symbol", width=100)
        self.catalog_tree.column("TF", width=70, anchor="center")
        self.catalog_tree.column("Bars", width=110, anchor="e")
        self.catalog_tree.pack(fill="both", expand=True, padx=4, pady=4)
        self.catalog_tree.bind("<<TreeviewSelect>>", self._on_catalog_select)
        add_tooltip(self.catalog_tree, "List of saved parquet datasets stored on disk with metadata indexing.", title="Catalog Index")

        # Catalog buttons
        cat_btn_frame = ctk.CTkFrame(left_col, fg_color="transparent")
        cat_btn_frame.pack(fill="x", padx=12, pady=8)

        btn_load = ctk.CTkButton(
            cat_btn_frame,
            text="Load Dataset",
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            font=FONTS["small_bold"],
            corner_radius=6,
            height=28,
            command=self._load_selected_dataset,
        )
        btn_load.pack(side="left", padx=(0, 4), expand=True, fill="x")
        add_tooltip(btn_load, "Loads selected dataset into active memory and populates feature inspection tabs.", title="Load")

        btn_del = ctk.CTkButton(
            cat_btn_frame,
            text="Delete",
            fg_color=COLORS["surface_variant"],
            hover_color=COLORS["danger"],
            text_color=COLORS["danger"],
            font=FONTS["small_bold"],
            corner_radius=6,
            width=70,
            height=28,
            command=self._delete_selected_dataset,
        )
        btn_del.pack(side="left", padx=4)
        add_tooltip(btn_del, "Deletes the selected parquet file and removes its entry from catalog_index.json.", title="Delete")

        btn_refresh = ctk.CTkButton(
            cat_btn_frame,
            text="Refresh",
            fg_color=COLORS["surface_variant"],
            hover_color=COLORS["border"],
            text_color=COLORS["text"],
            font=FONTS["small_bold"],
            corner_radius=6,
            width=65,
            height=28,
            command=self._refresh_catalog,
        )
        btn_refresh.pack(side="left", padx=(4, 0))
        add_tooltip(btn_refresh, "Rescans disk to reload saved datasets catalog.", title="Refresh")

        # Cache Status Box
        cache_box = ctk.CTkFrame(
            left_col,
            fg_color=COLORS["surface_variant"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=6,
        )
        cache_box.pack(fill="x", padx=12, pady=(4, 12))

        ctk.CTkLabel(cache_box, text="Memory Cache (LRU)", font=FONTS["small_bold"], text_color=COLORS["text"]).pack(anchor="w", padx=10, pady=(6, 1))
        self.cache_label = ctk.CTkLabel(
            cache_box,
            text="Items: 0 | Memory: 0.0 MB | Hits: 0",
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
        )
        self.cache_label.pack(anchor="w", padx=10, pady=(0, 6))
        add_tooltip(
            self.cache_label,
            "In-memory Least-Recently-Used (LRU) cache avoids disk I/O when re-running backtests across parameter sweeps.",
            title="LRU Cache Diagnostics",
        )

        # Right Column: Data Preview & Validation
        right_col = ctk.CTkFrame(
            split_frame,
            fg_color=COLORS["surface"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=8,
        )
        right_col.pack(side="right", fill="both", expand=True, padx=0, pady=0)

        # Validation status banner
        self.val_banner = ctk.CTkLabel(
            right_col,
            text="No dataset currently loaded in active memory.",
            font=FONTS["body"],
            text_color=COLORS["text_muted"],
            anchor="w",
            padx=16,
            pady=8,
        )
        self.val_banner.pack(fill="x", padx=12, pady=(10, 4))
        add_tooltip(
            self.val_banner,
            "Automatic data health audit: validates chronologically ordered timestamps, zero missing candles, valid spread, and high/low integrity.",
            title="Data Health Report",
        )

        # DataFrame Preview Table
        preview_lbl = ctk.CTkLabel(
            right_col,
            text="Price Bar Preview (OHLCV & Spread)",
            font=FONTS["header"],
            text_color=COLORS["text"],
        )
        preview_lbl.pack(anchor="w", padx=16, pady=(4, 4))

        table_frame = ctk.CTkFrame(right_col, fg_color=COLORS["surface_variant"], corner_radius=6)
        table_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        self.table = ttk.Treeview(
            table_frame,
            columns=("Time (UTC)", "Open", "High", "Low", "Close", "Volume", "Spread (pips)"),
            show="headings",
        )
        cols_cfg = [
            ("Time (UTC)", 150, "w"),
            ("Open", 85, "e"),
            ("High", 85, "e"),
            ("Low", 85, "e"),
            ("Close", 85, "e"),
            ("Volume", 90, "e"),
            ("Spread (pips)", 95, "center"),
        ]
        for col_name, width, align in cols_cfg:
            self.table.heading(col_name, text=col_name)
            self.table.column(col_name, width=width, anchor=align)

        self.table.pack(fill="both", expand=True, padx=4, pady=4)
        add_tooltip(
            self.table,
            "Standardized schema: UTC timestamp index, open, high, low, close, volume, and spread in pips.",
            title="Bar Schema",
        )

    def _refresh_catalog(self):
        for item in self.catalog_tree.get_children():
            self.catalog_tree.delete(item)

        entries = app_state.storage.list_datasets()
        for e in entries:
            self.catalog_tree.insert("", "end", iid=e.dataset_id, values=(e.symbol, e.timeframe, f"{e.rows:,}"))

    def _refresh_cache_stats(self):
        stats = app_state.storage.cache.get_stats()
        self.cache_label.configure(
            text=f"Items: {stats.current_size}/{stats.max_size} | Memory: {stats.estimated_memory_mb} MB | Hits: {stats.hits} / Misses: {stats.misses}"
        )

    def _on_catalog_select(self, event):
        pass

    def _load_selected_dataset(self):
        selected = self.catalog_tree.selection()
        if not selected:
            messagebox.showinfo("Select Dataset", "Please select a dataset from the list to load.")
            return

        dataset_id = selected[0]
        try:
            df = app_state.storage.load(dataset_id)
            app_state.set_raw_df(df)
            self._update_preview(df)
            self._refresh_cache_stats()

            # Run validation
            val_res = DataValidator.validate(df)
            gaps = getattr(val_res, "gaps_count", 0)
            bad_bars = getattr(val_res, "bad_bars_count", 0)
            dupes = getattr(val_res, "duplicates_count", 0)
            if val_res.is_valid:
                msg = f"Valid: {len(df):,} bars loaded. Gaps: {gaps}, Bad bars: {bad_bars}, Dupes: {dupes}"
                self.val_banner.configure(text=msg, text_color=COLORS["success"])
            else:
                issue_msgs = [i.message if hasattr(i, "message") else str(i) for i in val_res.issues[:2]]
                msg = f"Issues Detected ({len(val_res.issues)}): " + "; ".join(issue_msgs)
                self.val_banner.configure(text=msg, text_color=COLORS["danger"])

            log_bus.log("data", f"Loaded dataset {dataset_id} ({len(df)} bars)")
        except Exception as e:
            messagebox.showerror("Load Error", f"Failed to load dataset: {e}")

    def _delete_selected_dataset(self):
        selected = self.catalog_tree.selection()
        if not selected:
            return
        dataset_id = selected[0]
        if messagebox.askyesno("Confirm Delete", f"Permanently delete '{dataset_id}' from disk?"):
            app_state.storage.delete(dataset_id)
            self._refresh_catalog()
            self._refresh_cache_stats()

    def _update_preview(self, df: pd.DataFrame):
        for item in self.table.get_children():
            self.table.delete(item)

        # Show first 10 and last 10 bars
        slice_df = pd.concat([df.head(10), df.tail(10)]) if len(df) > 20 else df
        for idx, row in slice_df.iterrows():
            ts_str = idx.strftime("%Y-%m-%d %H:%M") if hasattr(idx, "strftime") else str(idx)
            self.table.insert(
                "",
                "end",
                values=(
                    ts_str,
                    f"{row.get('open', 0.0):.2f}",
                    f"{row.get('high', 0.0):.2f}",
                    f"{row.get('low', 0.0):.2f}",
                    f"{row.get('close', 0.0):.2f}",
                    f"{int(row.get('volume', 0)):,}",
                    f"{row.get('spread', 0.0):.1f}",
                ),
            )

    def _open_generator_dialog(self):
        dlg = ctk.CTkToplevel(self)
        dlg.title("Generate Synthetic Gold Bars")
        dlg.geometry("380x280")
        dlg.resizable(False, False)
        dlg.grab_set()

        pad = {"padx": 16, "pady": 6}

        ctk.CTkLabel(dlg, text="Bar Count (N):", font=FONTS["small_bold"]).grid(row=0, column=0, sticky="w", **pad)
        entry_n = ctk.CTkEntry(dlg, width=140)
        entry_n.insert(0, "4000")
        entry_n.grid(row=0, column=1, **pad)
        add_tooltip(entry_n, "Number of 15-minute bars to generate (4,000 bars = ~60 trading days).", title="Bar Count")

        ctk.CTkLabel(dlg, text="Random Seed:", font=FONTS["small_bold"]).grid(row=1, column=0, sticky="w", **pad)
        entry_seed = ctk.CTkEntry(dlg, width=140)
        entry_seed.insert(0, "42")
        entry_seed.grid(row=1, column=1, **pad)
        add_tooltip(entry_seed, "Deterministic seed for reproducible pseudorandom price paths.", title="Random Seed")

        ctk.CTkLabel(dlg, text="Start Price ($):", font=FONTS["small_bold"]).grid(row=2, column=0, sticky="w", **pad)
        entry_price = ctk.CTkEntry(dlg, width=140)
        entry_price.insert(0, "1850.0")
        entry_price.grid(row=2, column=1, **pad)
        add_tooltip(entry_price, "Starting Gold spot price per ounce.", title="Initial Price")

        def _generate():
            try:
                n = int(entry_n.get())
                seed = int(entry_seed.get())
                p0 = float(entry_price.get())
                gen = SyntheticGoldGenerator(seed=seed, initial_price=p0)
                df = gen.generate(n_bars=n, timeframe="M15")

                dataset_id = f"XAUUSD_M15_synthetic_{seed}"
                app_state.storage.save(dataset_id, df, symbol="XAUUSD", timeframe="M15")
                app_state.set_raw_df(df)
                self._refresh_catalog()
                self._load_dataset_by_id(dataset_id)
                dlg.destroy()
            except Exception as e:
                messagebox.showerror("Error", str(e), parent=dlg)

        btn_box = ctk.CTkFrame(dlg, fg_color="transparent")
        btn_box.grid(row=3, column=0, columnspan=2, pady=16)

        ctk.CTkButton(btn_box, text="Generate", fg_color=COLORS["primary"], command=_generate, width=110).pack(side="left", padx=6)
        ctk.CTkButton(btn_box, text="Cancel", fg_color=COLORS["surface_variant"], text_color=COLORS["text"], command=dlg.destroy, width=90).pack(side="left", padx=6)

    def _open_mt5_dialog(self):
        dlg = ctk.CTkToplevel(self)
        dlg.title("Download from MetaTrader 5")
        dlg.geometry("450x520")
        dlg.resizable(False, False)
        dlg.grab_set()

        pad = {"padx": 16, "pady": 5}

        ctk.CTkLabel(dlg, text="Symbol:", font=FONTS["small_bold"]).grid(row=0, column=0, sticky="w", **pad)
        entry_sym = ctk.CTkEntry(dlg, width=180)
        entry_sym.insert(0, "XAUUSD")
        entry_sym.grid(row=0, column=1, sticky="w", **pad)
        add_tooltip(entry_sym, "Broker symbol name (e.g. XAUUSD, GOLD).", title="Symbol")

        ctk.CTkLabel(dlg, text="Timeframe:", font=FONTS["small_bold"]).grid(row=1, column=0, sticky="w", **pad)
        combo_tf = ctk.CTkComboBox(dlg, values=["M1", "M5", "M15", "M30", "H1", "H4", "D1"], width=180)
        combo_tf.set("M15")
        combo_tf.grid(row=1, column=1, sticky="w", **pad)
        add_tooltip(combo_tf, "Bar interval for historical download.", title="Timeframe")

        ctk.CTkLabel(dlg, text="Range Mode:", font=FONTS["small_bold"]).grid(row=2, column=0, sticky="w", **pad)
        mode_seg = ctk.CTkSegmentedButton(
            dlg,
            values=["Last N Bars", "Date Range"],
            selected_color=COLORS["primary"],
            selected_hover_color=COLORS["primary_hover"],
            width=180,
        )
        mode_seg.set("Last N Bars")
        mode_seg.grid(row=2, column=1, sticky="w", **pad)

        ctk.CTkLabel(dlg, text="Bar Count (N):", font=FONTS["small_bold"]).grid(row=3, column=0, sticky="w", **pad)
        entry_bars = ctk.CTkEntry(dlg, width=180)
        entry_bars.insert(0, "3000")
        entry_bars.grid(row=3, column=1, sticky="w", **pad)
        add_tooltip(entry_bars, "Download the most recent N bars from broker terminal.", title="Last N Bars")

        ctk.CTkLabel(dlg, text="Start Date:", font=FONTS["small_bold"]).grid(row=4, column=0, sticky="w", **pad)
        entry_start = ctk.CTkEntry(dlg, width=180)
        entry_start.insert(0, "2024-01-01")
        entry_start.grid(row=4, column=1, sticky="w", **pad)
        entry_start.configure(state="disabled")
        add_tooltip(entry_start, "Start date in YYYY-MM-DD format (used in Date Range mode).", title="Start Date")

        ctk.CTkLabel(dlg, text="End Date:", font=FONTS["small_bold"]).grid(row=5, column=0, sticky="w", **pad)
        entry_end = ctk.CTkEntry(dlg, width=180)
        entry_end.insert(0, "2024-12-31")
        entry_end.grid(row=5, column=1, sticky="w", **pad)
        entry_end.configure(state="disabled")
        add_tooltip(entry_end, "End date in YYYY-MM-DD format (used in Date Range mode).", title="End Date")

        def _on_mode_change(value):
            if value == "Last N Bars":
                entry_bars.configure(state="normal")
                entry_start.configure(state="disabled")
                entry_end.configure(state="disabled")
            else:
                entry_bars.configure(state="disabled")
                entry_start.configure(state="normal")
                entry_end.configure(state="normal")

        mode_seg.configure(command=_on_mode_change)

        ctk.CTkLabel(dlg, text="Broker UTC Offset (h):", font=FONTS["small_bold"]).grid(row=6, column=0, sticky="w", **pad)
        entry_tz = ctk.CTkEntry(dlg, width=180)
        entry_tz.insert(0, "2.0")
        entry_tz.grid(row=6, column=1, sticky="w", **pad)
        add_tooltip(entry_tz, "Broker server timezone offset from UTC (most Forex brokers use EET: UTC+2 or UTC+3).", title="Timezone Offset")

        # Live Progress Section
        progress_bar = ctk.CTkProgressBar(dlg, width=380, progress_color=COLORS["primary"])
        progress_bar.set(0.0)
        progress_bar.grid(row=7, column=0, columnspan=2, padx=16, pady=(16, 4))

        lbl_progress = ctk.CTkLabel(
            dlg,
            text="Ready to download",
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
            wraplength=380,
            justify="center",
        )
        lbl_progress.grid(row=8, column=0, columnspan=2, padx=16, pady=(0, 10))

        btn_box = ctk.CTkFrame(dlg, fg_color="transparent")
        btn_box.grid(row=9, column=0, columnspan=2, pady=10)

        btn_download = ctk.CTkButton(btn_box, text="Download", fg_color=COLORS["primary"], width=120)
        btn_download.pack(side="left", padx=6)
        btn_cancel = ctk.CTkButton(btn_box, text="Cancel", fg_color=COLORS["surface_variant"], text_color=COLORS["text"], command=dlg.destroy, width=90)
        btn_cancel.pack(side="left", padx=6)

        def _do_download():
            from core.data.mt5_source import MT5DataSource
            sym = entry_sym.get().strip()
            tf = combo_tf.get().strip()
            mode = mode_seg.get()

            try:
                tz_offset = float(entry_tz.get().strip())
                if mode == "Last N Bars":
                    n_bars = int(entry_bars.get().strip())
                    dr = DataRange(last_n_bars=n_bars)
                    dataset_id = f"{sym}_{tf}_{n_bars}_bars"
                else:
                    s_str = entry_start.get().strip()
                    e_str = entry_end.get().strip()
                    s_dt = pd.to_datetime(s_str)
                    e_dt = pd.to_datetime(e_str)
                    if s_dt >= e_dt:
                        raise ValueError("Start date must be earlier than End date.")
                    dr = DataRange(start=s_dt, end=e_dt)
                    dataset_id = f"{sym}_{tf}_{s_str[:10]}_{e_str[:10]}"
            except Exception as ex:
                messagebox.showerror("Invalid Input", str(ex), parent=dlg)
                return

            btn_download.configure(state="disabled")
            btn_cancel.configure(state="disabled")

            def on_progress(fraction: float, msg: str):
                dlg.after(0, lambda: progress_bar.set(fraction))
                dlg.after(0, lambda: lbl_progress.configure(text=msg))

            def worker():
                try:
                    src = MT5DataSource(broker_utc_offset_hours=tz_offset)
                    df = src.fetch_bars(symbol=sym, timeframe=tf, data_range=dr, progress_callback=on_progress)
                    app_state.storage.save(dataset_id, df, symbol=sym, timeframe=tf)
                    app_state.set_raw_df(df)

                    def _on_success():
                        self._refresh_catalog()
                        self._load_dataset_by_id(dataset_id)
                        dlg.destroy()
                        messagebox.showinfo("Download Complete", f"Successfully loaded {len(df):,} bars for {sym} {tf}.")

                    self.after(0, _on_success)
                except Exception as e:
                    def _on_fail():
                        btn_download.configure(state="normal")
                        btn_cancel.configure(state="normal")
                        lbl_progress.configure(text=f"Error: {str(e)[:60]}", text_color=COLORS["danger"])
                        messagebox.showerror("MT5 Download Error", str(e), parent=dlg)
                    dlg.after(0, _on_fail)

            threading.Thread(target=worker, daemon=True).start()

        btn_download.configure(command=_do_download)

    def _import_file_dialog(self):
        file_path = filedialog.askopenfilename(
            title="Import Historical Data",
            filetypes=[("Data Files", "*.csv *.parquet *.parquet.pkl"), ("All Files", "*.*")],
        )
        if not file_path:
            return

        try:
            src = CSVDataSource(file_path=file_path)
            df = src.fetch_bars("XAUUSD", "M15")
            dataset_id = f"imported_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
            app_state.storage.save(dataset_id, df, symbol="XAUUSD", timeframe="M15")
            app_state.set_raw_df(df)
            self._refresh_catalog()
            self._load_dataset_by_id(dataset_id)
        except Exception as e:
            messagebox.showerror("Import Error", f"Failed to import file:\n{e}")

    def _load_dataset_by_id(self, dataset_id: str):
        for item in self.catalog_tree.get_children():
            if item == dataset_id:
                self.catalog_tree.selection_set(item)
                self._load_selected_dataset()
                break
