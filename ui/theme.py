"""
Visual styling and palette configuration for CustomTkinter UI.
Dark theme optimized for high-density quantitative trading workflows.
"""

import customtkinter as ctk

# Color Palette
COLORS = {
    "bg_dark": "#121418",
    "surface": "#1A1D24",
    "surface_variant": "#222631",
    "border": "#2E3440",
    "primary": "#3B82F6",         # Modern blue
    "primary_hover": "#2563EB",
    "accent": "#F59E0B",          # Gold accent (for Gold/XAUUSD)
    "accent_hover": "#D97706",
    "success": "#10B981",         # Green (Win / Buy)
    "danger": "#EF4444",          # Red (Loss / Sell / Stop)
    "text": "#F3F4F6",
    "text_muted": "#9CA3AF",
}

FONTS = {
    "title": ("Segoe UI", 16, "bold"),
    "header": ("Segoe UI", 13, "bold"),
    "body": ("Segoe UI", 11),
    "body_bold": ("Segoe UI", 11, "bold"),
    "small": ("Segoe UI", 9),
    "mono": ("Consolas", 10),
    "code": ("Consolas", 9),
}


def apply_theme():
    """Apply default global styling."""
    ctk.set_appearance_mode("Dark")
    ctk.set_default_color_theme("blue")
