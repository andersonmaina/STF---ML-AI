"""
UI package for Strategy Finder.
Built on customtkinter / tkinter.
Zero core logic: purely a consumer of the headless core package.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ui.app import StrategyFinderApp


def __getattr__(name: str):
    if name == "StrategyFinderApp":
        from ui.app import StrategyFinderApp
        return StrategyFinderApp
    raise AttributeError(f"module 'ui' has no attribute '{name}'")


__all__ = ["StrategyFinderApp"]
