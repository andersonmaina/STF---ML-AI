"""
Logs Tab.
Clean iOS / Meta design:
- Subscribes directly to central LogBus
- Filter by severity (ALL, INFO, WARNING, ERROR, DEBUG)
- Live keyword search filtering
- Auto-scroll lock toggle
- Export log to text file
- Tooltips on all controls
"""

from datetime import datetime
import tkinter as tk
from tkinter import ttk, filedialog
import customtkinter as ctk

from core.logging import log_bus, LogEvent, LogLevel
from ui.theme import COLORS, FONTS
from ui.tooltip import add_tooltip


class LogsTab(ctk.CTkFrame):
    """Tab for monitoring central application logs and pipeline stage durations."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._auto_scroll = True
        self._all_events = []
        self._build_ui()
        log_bus.subscribe(self._on_log_event)

    def _build_ui(self):
        # Header toolbar
        toolbar = ctk.CTkFrame(self, fg_color=COLORS["surface"], height=52)
        toolbar.pack(fill="x", padx=10, pady=(10, 6))
        toolbar.pack_propagate(False)

        title = ctk.CTkLabel(
            toolbar,
            text="Application & Execution Logs",
            font=FONTS["title"],
            text_color=COLORS["text"],
        )
        title.pack(side="left", padx=16, pady=12)

        # Actions
        btn_clear = ctk.CTkButton(
            toolbar,
            text="Clear",
            font=FONTS["small_bold"],
            fg_color=COLORS["surface_variant"],
            hover_color=COLORS["border"],
            text_color=COLORS["text"],
            corner_radius=6,
            width=70,
            height=30,
            command=self._clear_logs,
        )
        btn_clear.pack(side="right", padx=(4, 16), pady=10)
        add_tooltip(btn_clear, "Clears the active log viewer text.", title="Clear Log")

        btn_export = ctk.CTkButton(
            toolbar,
            text="Export...",
            font=FONTS["small_bold"],
            fg_color=COLORS["surface_variant"],
            hover_color=COLORS["border"],
            text_color=COLORS["text"],
            corner_radius=6,
            width=80,
            height=30,
            command=self._export_logs,
        )
        btn_export.pack(side="right", padx=4, pady=10)
        add_tooltip(btn_export, "Saves full session log lines to a local text file.", title="Export Logs")

        # Filters toolbar
        filter_bar = ctk.CTkFrame(self, fg_color="transparent")
        filter_bar.pack(fill="x", padx=12, pady=(0, 6))

        ctk.CTkLabel(filter_bar, text="Level:", font=FONTS["small_bold"], text_color=COLORS["text"]).pack(side="left", padx=(0, 4))
        self.combo_level = ctk.CTkComboBox(
            filter_bar,
            values=["ALL", "INFO", "WARNING", "ERROR", "DEBUG"],
            width=100,
            height=28,
            command=self._apply_filter,
        )
        self.combo_level.set("ALL")
        self.combo_level.pack(side="left", padx=(0, 12))
        add_tooltip(self.combo_level, "Filter messages by severity level.", title="Severity Filter")

        ctk.CTkLabel(filter_bar, text="Search:", font=FONTS["small_bold"], text_color=COLORS["text"]).pack(side="left", padx=(0, 4))
        self.entry_search = ctk.CTkEntry(filter_bar, width=200, height=28)
        self.entry_search.pack(side="left", padx=(0, 12))
        self.entry_search.bind("<KeyRelease>", lambda e: self._apply_filter())
        add_tooltip(self.entry_search, "Type keywords to filter log messages in real-time.", title="Search Filter")

        self.cb_autoscroll = ctk.CTkCheckBox(
            filter_bar,
            text="Auto-Scroll",
            font=FONTS["small"],
            command=self._toggle_autoscroll,
        )
        self.cb_autoscroll.select()
        self.cb_autoscroll.pack(side="right", padx=(0, 4))
        add_tooltip(self.cb_autoscroll, "Automatically scrolls to the latest log entry.", title="Auto-Scroll")

        # Text Area
        txt_frame = ctk.CTkFrame(
            self,
            fg_color=COLORS["surface"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=8,
        )
        txt_frame.pack(fill="both", expand=True, padx=10, pady=(0, 6))

        self.txt_log = ctk.CTkTextbox(
            txt_frame,
            font=FONTS["code"],
            fg_color=COLORS["surface_variant"],
            text_color=COLORS["text"],
            wrap="none",
        )
        self.txt_log.pack(fill="both", expand=True, padx=8, pady=8)

    def _on_log_event(self, event: LogEvent):
        self._all_events.append(event)
        self.after(0, lambda: self._append_single_event(event))

    def _append_single_event(self, event: LogEvent):
        try:
            if not self.winfo_exists():
                return
            lvl_name = event.level.name if hasattr(event.level, "name") else str(event.level)
            lvl_filter = self.combo_level.get()
            if lvl_filter != "ALL" and lvl_name != lvl_filter:
                return

            stage = getattr(event, "stage", getattr(event, "component", "app"))
            query = self.entry_search.get().lower().strip()
            if query and query not in event.message.lower() and query not in stage.lower():
                return

            ts_str = event.timestamp.strftime("%H:%M:%S")
            line = f"[{ts_str}] [{lvl_name:<5}] [{stage:12}] {event.message}\n"
            self.txt_log.insert("end", line)

            if self._auto_scroll:
                self.txt_log.see("end")
        except Exception:
            pass

    def _apply_filter(self, *args):
        self.txt_log.delete("1.0", "end")
        for ev in self._all_events:
            self._append_single_event(ev)

    def _toggle_autoscroll(self):
        self._auto_scroll = bool(self.cb_autoscroll.get())

    def _clear_logs(self):
        self.txt_log.delete("1.0", "end")
        self._all_events.clear()

    def _export_logs(self):
        file_path = filedialog.asksaveasfilename(
            title="Export Log File",
            defaultextension=".log",
            filetypes=[("Log files", "*.log"), ("Text files", "*.txt")],
        )
        if file_path:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(self.txt_log.get("1.0", "end"))
