"""
Design System for Strategy Finder.
Inspired by iOS & Meta desktop applications:
- Clean, minimal, high-utility aesthetic
- Light Mode (pure white/gray surfaces) and Dark Mode support
- iOS / Meta blue primary accents (#0066FE / #007AFF)
- Subtle, refined 1px dividers and borders
- Clear typography hierarchy with generous whitespace
"""

import customtkinter as ctk

# Color Palette: (Light Mode, Dark Mode)
COLORS = {
    # Surfaces & Backgrounds
    "bg": ("#F7F8FA", "#0F1115"),
    "bg_dark": ("#F7F8FA", "#0F1115"),
    "surface": ("#FFFFFF", "#181A20"),
    "surface_variant": ("#F1F3F6", "#21242C"),
    "card_bg": ("#FFFFFF", "#181A20"),
    "badge_bg": ("#EFF6FF", "#1E2638"),

    # Dividers & Borders
    "border": ("#E5E7EB", "#2B2F3A"),
    "border_subtle": ("#F0F2F5", "#22252E"),

    # Brand & Interactive Accents (iOS / Meta Blue)
    "primary": ("#0066FE", "#007AFF"),
    "primary_hover": ("#0052CC", "#0A84FF"),
    "accent": ("#0066FE", "#0A84FF"),
    "accent_hover": ("#0052CC", "#0071E3"),

    # Semantic Status Colors (Calm, non-neon tones)
    "success": ("#059669", "#34D399"),
    "success_bg": ("#ECFDF5", "#064E3B"),
    "danger": ("#DC2626", "#F87171"),
    "danger_bg": ("#FEF2F2", "#450A0A"),
    "warning": ("#D97706", "#FBBF24"),

    # Typography
    "text": ("#111827", "#F9FAFB"),
    "text_muted": ("#6B7280", "#9CA3AF"),
    "text_subtle": ("#9CA3AF", "#6B7280"),
}

FONTS = {
    "title": ("Segoe UI", 14, "bold"),
    "header": ("Segoe UI", 12, "bold"),
    "body": ("Segoe UI", 10),
    "body_bold": ("Segoe UI", 10, "bold"),
    "small": ("Segoe UI", 9),
    "small_bold": ("Segoe UI", 9, "bold"),
    "badge": ("Segoe UI", 9, "bold"),
    "mono": ("Consolas", 10),
    "code": ("Consolas", 9),
    "metric_value": ("Segoe UI", 20, "bold"),
}

_current_mode = "Light"


def is_dark_mode() -> bool:
    """Return True if currently in Dark Mode."""
    return _current_mode.lower() == "dark"


def get_color(token: str) -> str:
    """Return single hex color string for standard Tkinter widgets based on active mode."""
    val = COLORS.get(token, "#000000")
    if isinstance(val, (tuple, list)):
        return val[1] if is_dark_mode() else val[0]
    return val


def get_appearance_mode() -> str:
    return _current_mode


def set_appearance(mode: str):
    """Set global appearance to 'Light' or 'Dark'."""
    global _current_mode
    _current_mode = "Dark" if mode.lower() == "dark" else "Light"
    ctk.set_appearance_mode(_current_mode)


def toggle_appearance_mode() -> str:
    """Toggle between Light and Dark mode."""
    new_mode = "Light" if is_dark_mode() else "Dark"
    set_appearance(new_mode)
    return new_mode


def apply_theme():
    """Initialize theme with clean Light mode by default."""
    ctk.set_appearance_mode("Light")
    ctk.set_default_color_theme("blue")
