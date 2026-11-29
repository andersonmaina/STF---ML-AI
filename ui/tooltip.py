"""
Tooltip Component for CustomTkinter & Tkinter widgets.
Clean iOS / Meta callout styling with title, description, and hover delay.
"""

import tkinter as tk
from typing import Optional


class Tooltip:
    """
    Displays an informative, floating tooltip when hovering over any widget.
    Designed with a clean, minimal callout aesthetic (iOS/Meta style).
    """

    def __init__(
        self,
        widget: tk.Widget,
        text: str,
        title: Optional[str] = None,
        delay_ms: int = 350,
        max_width: int = 280,
    ):
        self.widget = widget
        self.text = text
        self.title = title
        self.delay_ms = delay_ms
        self.max_width = max_width

        self._tip_window: Optional[tk.Toplevel] = None
        self._after_id: Optional[str] = None

        try:
            self.widget.bind("<Enter>", self._schedule, add="+")
            self.widget.bind("<Leave>", self._hide, add="+")
            self.widget.bind("<ButtonPress>", self._hide, add="+")
        except (NotImplementedError, Exception):
            # For composite CTk widgets (e.g. CTkSegmentedButton) that don't implement .bind()
            if hasattr(self.widget, "_canvas"):
                try:
                    self.widget._canvas.bind("<Enter>", self._schedule, add="+")
                    self.widget._canvas.bind("<Leave>", self._hide, add="+")
                    self.widget._canvas.bind("<ButtonPress>", self._hide, add="+")
                except Exception:
                    pass

    def _schedule(self, event=None):
        self._cancel()
        try:
            self._after_id = self.widget.after(self.delay_ms, self._show)
        except Exception:
            pass

    def _cancel(self):
        if self._after_id:
            try:
                self.widget.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _show(self):
        if self._tip_window or not self.text:
            return

        try:
            if not self.widget.winfo_exists():
                return
            x = self.widget.winfo_rootx() + 15
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        except Exception:
            return

        try:
            self._tip_window = tw = tk.Toplevel(self.widget)
            tw.wm_overrideredirect(True)
            tw.attributes("-topmost", True)
        except Exception:
            return

        # Light / Dark aware styling based on OS or appearance mode
        from ui.theme import is_dark_mode
        dark = is_dark_mode()

        bg = "#1E222B" if dark else "#FFFFFF"
        fg = "#F3F4F6" if dark else "#111827"
        fg_muted = "#9CA3AF" if dark else "#4B5563"
        border_col = "#374151" if dark else "#E5E7EB"
        title_col = "#60A5FA" if dark else "#0066FE"

        frame = tk.Frame(
            tw,
            bg=bg,
            highlightbackground=border_col,
            highlightcolor=border_col,
            highlightthickness=1,
            padx=10,
            pady=8,
        )
        frame.pack(fill="both", expand=True)

        if self.title:
            lbl_title = tk.Label(
                frame,
                text=self.title,
                bg=bg,
                fg=title_col,
                font=("Segoe UI", 9, "bold"),
                anchor="w",
            )
            lbl_title.pack(fill="x", anchor="w", pady=(0, 2))

        lbl_body = tk.Label(
            frame,
            text=self.text,
            justify="left",
            bg=bg,
            fg=fg,
            font=("Segoe UI", 8),
            wraplength=self.max_width,
            anchor="w",
        )
        lbl_body.pack(fill="x", anchor="w")

        tw.update_idletasks()
        # Keep inside screen bounds
        screen_w = tw.winfo_screenwidth()
        screen_h = tw.winfo_screenheight()
        tip_w = tw.winfo_width()
        tip_h = tw.winfo_height()

        if x + tip_w > screen_w - 10:
            x = max(10, screen_w - tip_w - 10)
        if y + tip_h > screen_h - 10:
            y = max(10, self.widget.winfo_rooty() - tip_h - 6)

        tw.wm_geometry(f"+{x}+{y}")

    def _hide(self, event=None):
        self._cancel()
        if self._tip_window:
            self._tip_window.destroy()
            self._tip_window = None

    def update_text(self, text: str, title: Optional[str] = None):
        self.text = text
        if title is not None:
            self.title = title


def add_tooltip(widget, text: str, title: Optional[str] = None, delay_ms: int = 350) -> Tooltip:
    """Helper to attach an iOS/Meta style tooltip to any widget in one line."""
    return Tooltip(widget, text=text, title=title, delay_ms=delay_ms)
