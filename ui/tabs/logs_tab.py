"""
Logs Tab.
Subscribes directly to central LogBus:
- Real-time event stream
- Filters by severity (DEBUG, INFO, WARNING, ERROR)
- Text search filter
- Auto-scroll lock
- Export log to text file
"""

from datetime import datetime
import tkinter as tk
from tkinter import ttk, filedialog
import customtkinter as ctk

from core.logging import log_bus, LogEvent, LogLevel
from ui.theme import COLORS, FONTS


class LogsTab(ctk.CTkFrame):
    """Tab for monitoring central application logs and pipeline stage durations."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._auto_scroll = True
        self._build_ui()
        log_bus.subscribe(self._on_log_event)

    def _build_ui(self):
        # Header toolbar
        toolbar = ctk.CTkFrame(self, fg_color=COLORS["surface"])
        toolbar.pack(fill="x", padx=10, pady=(10, 5))

        title = ctk.CTkLabel(toolbar, text="Central Transparency Log Bus", font=FONTS["title"], text_color=COLORS["text"])
        title.pack(side="left", padx=15, pady=10)

        # Actions
        btn_clear = ctk.CTkButton(toolbar, text="Clear", width=70, command=self._clear_logs)
        btn_clear.pack(side="right", padx=5, pady=10)

        btn_export = ctk.CTkButton(toolbar, text="Export...", width=80, command=self._export_logs)
        btn_export.pack(side="right", padx=5, pady=10)

        # Filters toolbar
        filter_bar = ctk.CTkFrame(self, fg_color="transparent")
        filter_bar.pack(fill="x", padx=10, pady=2)

        ctk.CTkLabel(filter_bar, text="Level:", font=FONTS["small"]).pack(side="left", padx=(5, 2))
        self.combo_level = ctk.CTkComboBox(filter_bar, values=["ALL", "INFO", "WARNING", "ERROR", "DEBUG"], width=90, command=self._apply_filter)
        self.combo_level.set("ALL")
        self.combo_level.pack(side="left", padx=2)

        ctk.CTkLabel(filter_bar, text="Search:", font=FONTS["small"]).pack(side="left", padx=(10, 2))
        self.entry_search = ctk.CTkEntry(filter_bar, width=180)
        self.entry_search.pack(side="left", padx=2)
        self.entry_search.bind("<KeyRelease>", lambda e: self._apply_filter())

        self.cb_autoscroll = ctk.CTkCheckBox(filter_bar, text="Auto-Scroll", font=FONTS["small"], command=self._toggle_autoscroll)
        self.cb_autoscroll.select()
        self.cb_autoscroll.pack(side="right", padx=10)

        # Log Text Box
        self.text_log = ctk.CTkTextbox(self, font=FONTS["mono"], wrap="none")
        self.text_log.pack(fill="both", expand=True, padx=10, pady=5)

        # Load initial history
        for ev in log_bus.get_history():
            self._append_line(ev.format_line())

    def _on_log_event(self, event: LogEvent):
        # Dispatch to main thread
        self.after(0, lambda: self._handle_event(event))

    def _handle_event(self, event: LogEvent):
        min_lvl = self.combo_level.get()
        if min_lvl != "ALL" and event.level.value != min_lvl:
            return

        search_q = self.entry_search.get().strip().lower()
        line = event.format_line()
        if search_q and search_q not in line.lower():
            return

        self._append_line(line)

    def _append_line(self, line: str):
        self.text_log.insert("end", line + "\n")
        if self._auto_scroll:
            self.text_log.see("end")

    def _toggle_autoscroll(self):
        self._auto_scroll = self.cb_autoscroll.get()

    def _clear_logs(self):
        self.text_log.delete("1.0", "end")
        log_bus.clear()

    def _export_logs(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text Files", "*.txt"), ("Log Files", "*.log")],
        )
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.text_log.get("1.0", "end"))

    def _apply_filter(self, *args):
        self.text_log.delete("1.0", "end")
        lvl = self.combo_level.get()
        q = self.entry_search.get().strip().lower()

        for ev in log_bus.get_history():
            if lvl != "ALL" and ev.level.value != lvl:
                continue
            line = ev.format_line()
            if q and q not in line.lower():
                continue
            self._append_line(line)
