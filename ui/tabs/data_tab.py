"""
Data Manager Tab.
Allows:
- Browsing saved Parquet datasets in the data library
- Synthetic Gold generator (custom bars, seed, timeframe)
- CSV / Parquet file import with column mapping and timezone offset
- Data validation report (gaps, bad bars, duplicates)
- LRU in-memory cache status
- Dataframe preview table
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


class DataTab(ctk.CTkFrame):
    """Tab for managing datasets, importing, generating, and validating."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._build_ui()
        self._refresh_catalog()
        self._refresh_cache_stats()

    def _build_ui(self):
        # Top toolbar
        toolbar = ctk.CTkFrame(self, fg_color=COLORS["surface"])
        toolbar.pack(fill="x", padx=10, pady=(10, 5))

        title = ctk.CTkLabel(toolbar, text="Historical Data Library", font=FONTS["title"], text_color=COLORS["text"])
        title.pack(side="left", padx=15, pady=10)

        # Action buttons
        btn_mt5 = ctk.CTkButton(
            toolbar,
            text="Download from MT5...",
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            font=FONTS["body_bold"],
            command=self._open_mt5_dialog,
        )
        btn_mt5.pack(side="right", padx=5, pady=10)

        btn_generate = ctk.CTkButton(
            toolbar,
            text="Generate Synthetic Gold (M15)",
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            font=FONTS["body_bold"],
            command=self._open_generator_dialog,
        )
        btn_generate.pack(side="right", padx=5, pady=10)

        btn_import = ctk.CTkButton(
            toolbar,
            text="Import CSV / Parquet...",
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            font=FONTS["body_bold"],
            command=self._import_file_dialog,
        )
        btn_import.pack(side="right", padx=5, pady=10)

        # Split container: Left = Catalog / Cache, Right = Data Preview & Validation
        split_frame = ctk.CTkFrame(self, fg_color="transparent")
        split_frame.pack(fill="both", expand=True, padx=10, pady=5)

        # Left Column: Catalog & Cache
        left_col = ctk.CTkFrame(split_frame, fg_color=COLORS["surface"], width=420)
        left_col.pack(side="left", fill="y", padx=(0, 5), pady=5)
        left_col.pack_propagate(False)

        cat_title = ctk.CTkLabel(left_col, text="Saved Datasets", font=FONTS["header"], text_color=COLORS["accent"])
        cat_title.pack(anchor="w", padx=15, pady=(10, 5))

        # Catalog Listbox (Treeview)
        tree_frame = ctk.CTkFrame(left_col, fg_color=COLORS["surface_variant"])
        tree_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self.catalog_tree = ttk.Treeview(tree_frame, columns=("Symbol", "TF", "Bars"), show="headings", height=8)
        self.catalog_tree.heading("Symbol", text="Symbol")
        self.catalog_tree.heading("TF", text="TF")
        self.catalog_tree.heading("Bars", text="Bars")
        self.catalog_tree.column("Symbol", width=90)
        self.catalog_tree.column("TF", width=50)
        self.catalog_tree.column("Bars", width=80)
        self.catalog_tree.pack(fill="both", expand=True, padx=5, pady=5)
        self.catalog_tree.bind("<<TreeviewSelect>>", self._on_catalog_select)

        # Catalog buttons
        cat_btn_frame = ctk.CTkFrame(left_col, fg_color="transparent")
        cat_btn_frame.pack(fill="x", padx=10, pady=5)

        btn_load = ctk.CTkButton(cat_btn_frame, text="Load Selected", width=120, command=self._load_selected_dataset)
        btn_load.pack(side="left", padx=5)

        btn_del = ctk.CTkButton(cat_btn_frame, text="Delete", width=80, fg_color=COLORS["danger"], command=self._delete_selected_dataset)
        btn_del.pack(side="left", padx=5)

        btn_refresh = ctk.CTkButton(cat_btn_frame, text="Refresh", width=80, command=self._refresh_catalog)
        btn_refresh.pack(side="right", padx=5)

        # Cache Status Box
        cache_box = ctk.CTkFrame(left_col, fg_color=COLORS["surface_variant"])
        cache_box.pack(fill="x", padx=10, pady=(10, 10))

        ctk.CTkLabel(cache_box, text="In-Memory Cache (LRU)", font=FONTS["body_bold"], text_color=COLORS["text"]).pack(anchor="w", padx=10, pady=(5, 0))
        self.cache_label = ctk.CTkLabel(cache_box, text="Items: 0 | Memory: 0.0 MB | Hits: 0", font=FONTS["small"], text_color=COLORS["text_muted"])
        self.cache_label.pack(anchor="w", padx=10, pady=(0, 5))

        # Right Column: Data Preview & Validation
        right_col = ctk.CTkFrame(split_frame, fg_color=COLORS["surface"])
        right_col.pack(side="right", fill="both", expand=True, padx=(5, 0), pady=5)

        # Validation status banner
        self.val_banner = ctk.CTkLabel(
            right_col,
            text="No dataset currently loaded.",
            font=FONTS["body_bold"],
            text_color=COLORS["text_muted"],
            anchor="w",
        )
        self.val_banner.pack(fill="x", padx=15, pady=(10, 5))

        # DataFrame Preview Table
        preview_lbl = ctk.CTkLabel(right_col, text="Bar Data Preview (First & Last Bars)", font=FONTS["header"], text_color=COLORS["text"])
        preview_lbl.pack(anchor="w", padx=15, pady=(5, 5))

        table_frame = ctk.CTkFrame(right_col, fg_color=COLORS["surface_variant"])
        table_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self.table = ttk.Treeview(table_frame, columns=("Time", "Open", "High", "Low", "Close", "Volume", "Spread"), show="headings")
        for col in ("Time", "Open", "High", "Low", "Close", "Volume", "Spread"):
            self.table.heading(col, text=col)
            self.table.column(col, width=110, anchor="center")
        self.table.pack(fill="both", expand=True, padx=5, pady=5)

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
            messagebox.showinfo("Select Dataset", "Please select a dataset from the list.")
            return

        dataset_id = selected[0]
        entries = [e for e in app_state.storage.list_datasets() if e.dataset_id == dataset_id]
        if not entries:
            return

        entry = entries[0]
        df = app_state.storage.load_dataset(entry.symbol, entry.timeframe)
        if df is not None:
            self._display_dataframe(df, f"{entry.symbol} ({entry.timeframe})")
            app_state.set_raw_df(df)
            self._refresh_cache_stats()

    def _delete_selected_dataset(self):
        selected = self.catalog_tree.selection()
        if not selected:
            return
        dataset_id = selected[0]
        if messagebox.askyesno("Confirm Delete", f"Delete dataset {dataset_id}?"):
            app_state.storage.delete_dataset(dataset_id)
            self._refresh_catalog()
            self._refresh_cache_stats()

    def _open_mt5_dialog(self):
        """Dialog to fetch historical bars and auto-fill instrument specs from MT5."""
        from core.data.mt5_source import MT5DataSource

        dialog = ctk.CTkToplevel(self)
        dialog.title("Download Data from MetaTrader 5 (MT5)")
        dialog.geometry("450x420")
        dialog.transient(self)
        dialog.grab_set()

        ctk.CTkLabel(dialog, text="MetaTrader 5 Historical Downloader", font=FONTS["header"]).pack(pady=(15, 5))
        ctk.CTkLabel(dialog, text="Fetches bar data and auto-fills instrument specs from MT5", font=FONTS["small"], text_color=COLORS["text_muted"]).pack(pady=(0, 10))

        form = ctk.CTkFrame(dialog, fg_color="transparent")
        form.pack(padx=20, fill="x")

        ctk.CTkLabel(form, text="Symbol:").grid(row=0, column=0, sticky="w", pady=4)
        entry_sym = ctk.CTkEntry(form, width=140)
        entry_sym.insert(0, app_state.preset.symbol)
        entry_sym.grid(row=0, column=1, pady=4)

        ctk.CTkLabel(form, text="Timeframe:").grid(row=1, column=0, sticky="w", pady=4)
        entry_tf = ctk.CTkComboBox(form, values=["M1", "M5", "M15", "M30", "H1", "H4", "D1"], width=140)
        entry_tf.set(app_state.preset.default_timeframe)
        entry_tf.grid(row=1, column=1, pady=4)

        ctk.CTkLabel(form, text="Last N Bars:").grid(row=2, column=0, sticky="w", pady=4)
        entry_bars = ctk.CTkEntry(form, width=140)
        entry_bars.insert(0, "3000")
        entry_bars.grid(row=2, column=1, pady=4)

        ctk.CTkLabel(form, text="Broker UTC Offset (hrs):").grid(row=3, column=0, sticky="w", pady=4)
        entry_offset = ctk.CTkEntry(form, width=140)
        entry_offset.insert(0, "2.0")
        entry_offset.grid(row=3, column=1, pady=4)

        lbl_status = ctk.CTkLabel(dialog, text="", font=FONTS["small"])
        lbl_status.pack(pady=5)

        def on_fetch():
            try:
                sym = entry_sym.get().strip().upper()
                tf = entry_tf.get().strip().upper()
                nb = int(entry_bars.get().strip())
                off = float(entry_offset.get().strip())

                lbl_status.configure(text="Connecting to MT5 and downloading...", text_color=COLORS["accent"])
                dialog.update_idletasks()

                source = MT5DataSource(broker_utc_offset_hours=off)
                # Auto-fill specs if available
                specs = source.get_symbol_info(sym)
                if specs:
                    app_state.preset.contract_size = specs.get("contract_size", app_state.preset.contract_size)
                    app_state.preset.point_size = specs.get("point_size", app_state.preset.point_size)
                    app_state.preset.pip_value = specs.get("pip_value", app_state.preset.pip_value)
                    app_state.preset.min_lot = specs.get("min_lot", app_state.preset.min_lot)
                    app_state.preset.max_lot = specs.get("max_lot", app_state.preset.max_lot)
                    app_state.preset.lot_step = specs.get("lot_step", app_state.preset.lot_step)

                df = source.fetch_bars(symbol=sym, timeframe=tf, data_range=DataRange(last_n_bars=nb))
                app_state.storage.save_dataset(df, sym, tf)
                app_state.set_raw_df(df)
                self._display_dataframe(df, f"{sym} ({tf}) from MT5")
                self._refresh_catalog()
                self._refresh_cache_stats()

                dialog.destroy()
                messagebox.showinfo("MT5 Download Complete", f"Downloaded {len(df):,} bars for {sym} {tf}!\nInstrument specs auto-updated.")
            except Exception as ex:
                lbl_status.configure(text=f"Error: {ex}", text_color=COLORS["danger"])

        btn_fetch = ctk.CTkButton(dialog, text="Connect & Download", fg_color=COLORS["primary"], command=on_fetch)
        btn_fetch.pack(pady=15)

    def _open_generator_dialog(self):
        dialog = ctk.CTkToplevel(self)
        dialog.title("Generate Synthetic Gold (XAUUSD)")
        dialog.geometry("400x320")
        dialog.transient(self)
        dialog.grab_set()

        ctk.CTkLabel(dialog, text="Generate Realistic Bars", font=FONTS["header"]).pack(pady=(15, 10))

        form = ctk.CTkFrame(dialog, fg_color="transparent")
        form.pack(padx=20, fill="x")

        ctk.CTkLabel(form, text="Symbol:").grid(row=0, column=0, sticky="w", pady=5)
        entry_sym = ctk.CTkEntry(form)
        entry_sym.insert(0, "XAUUSD")
        entry_sym.grid(row=0, column=1, pady=5)

        ctk.CTkLabel(form, text="Timeframe:").grid(row=1, column=0, sticky="w", pady=5)
        entry_tf = ctk.CTkEntry(form)
        entry_tf.insert(0, "M15")
        entry_tf.grid(row=1, column=1, pady=5)

        ctk.CTkLabel(form, text="Number of Bars:").grid(row=2, column=0, sticky="w", pady=5)
        entry_bars = ctk.CTkEntry(form)
        entry_bars.insert(0, "2000")
        entry_bars.grid(row=2, column=1, pady=5)

        ctk.CTkLabel(form, text="Random Seed:").grid(row=3, column=0, sticky="w", pady=5)
        entry_seed = ctk.CTkEntry(form)
        entry_seed.insert(0, "42")
        entry_seed.grid(row=3, column=1, pady=5)

        def on_generate():
            try:
                sym = entry_sym.get().strip().upper()
                tf = entry_tf.get().strip().upper()
                nb = int(entry_bars.get().strip())
                sd = int(entry_seed.get().strip())
                dialog.destroy()

                gen = SyntheticGoldGenerator(seed=sd)
                df = gen.fetch_bars(symbol=sym, timeframe=tf, data_range=DataRange(last_n_bars=nb))
                app_state.storage.save_dataset(df, sym, tf)
                app_state.set_raw_df(df)
                self._display_dataframe(df, f"{sym} ({tf})")
                self._refresh_catalog()
                self._refresh_cache_stats()
            except Exception as ex:
                messagebox.showerror("Error", f"Failed to generate: {ex}")

        btn_run = ctk.CTkButton(dialog, text="Generate & Save", fg_color=COLORS["accent"], command=on_generate)
        btn_run.pack(pady=20)

    def _import_file_dialog(self):
        file_path = filedialog.askopenfilename(
            title="Import Historical Data",
            filetypes=[("Data Files", "*.csv *.parquet *.pq"), ("CSV Files", "*.csv"), ("Parquet Files", "*.parquet *.pq")],
        )
        if not file_path:
            return

        try:
            source = CSVDataSource(file_path=file_path)
            sym = app_state.preset.symbol
            tf = app_state.preset.default_timeframe
            df = source.fetch_bars(symbol=sym, timeframe=tf)
            app_state.storage.save_dataset(df, sym, tf)
            app_state.set_raw_df(df)
            self._display_dataframe(df, f"{sym} ({tf}) from {file_path}")
            self._refresh_catalog()
            self._refresh_cache_stats()
        except Exception as e:
            messagebox.showerror("Import Error", f"Failed to import data: {e}")

    def _display_dataframe(self, df: pd.DataFrame, source_desc: str):
        for item in self.table.get_children():
            self.table.delete(item)

        # Run validation
        val_res = DataValidator.validate(df, timeframe=app_state.preset.default_timeframe)
        if val_res.is_valid:
            self.val_banner.configure(
                text=f"Loaded {len(df):,} bars for {source_desc} | Integrity Status: VALID",
                text_color=COLORS["success"],
            )
        else:
            self.val_banner.configure(
                text=f"Loaded {len(df):,} bars for {source_desc} | WARNING: {val_res.summary}",
                text_color=COLORS["danger"],
            )

        # Show head and tail
        preview_slice = pd.concat([df.head(10), df.tail(10)])
        for ts, row in preview_slice.iterrows():
            ts_str = ts.strftime("%Y-%m-%d %H:%M") if hasattr(ts, "strftime") else str(ts)
            self.table.insert(
                "",
                "end",
                values=(
                    ts_str,
                    f"{row['open']:.2f}",
                    f"{row['high']:.2f}",
                    f"{row['low']:.2f}",
                    f"{row['close']:.2f}",
                    f"{row['volume']:.1f}",
                    f"{row['spread']:.1f}",
                ),
            )
