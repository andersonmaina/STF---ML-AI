"""
Dynamic Plugin Loader for Custom Python Features.
Loads user-defined feature functions from plugins/features/.
User writes:
    def feature(df: pd.DataFrame, **params) -> pd.DataFrame | pd.Series:
        ...
"""

import importlib.util
import os
from pathlib import Path
from typing import Callable, Dict, Optional
import pandas as pd

from core.features.leakage import LeakageGuard
from core.logging import log_bus, LogLevel


class PluginFeatureLoader:
    """Discovers, audits, and hot-reloads feature plugins from plugins/features/."""

    def __init__(self, plugins_dir: str = "plugins/features"):
        self.plugins_dir = Path(plugins_dir)
        self.plugins_dir.mkdir(parents=True, exist_ok=True)
        self._loaded_plugins: Dict[str, Callable] = {}

    def discover_and_load(self) -> Dict[str, Callable]:
        """Scan directory and load all valid .py plugins."""
        for py_file in self.plugins_dir.glob("*.py"):
            if py_file.name.startswith("__"):
                continue
            plugin_name = py_file.stem
            try:
                func = self.load_plugin_file(py_file)
                self._loaded_plugins[plugin_name] = func
                log_bus.log("plugin_loader", f"Loaded feature plugin: {plugin_name} from {py_file.name}")
            except Exception as e:
                log_bus.log("plugin_loader", f"Failed to load plugin {py_file.name}: {e}", LogLevel.ERROR)

        return dict(self._loaded_plugins)

    def load_plugin_file(self, file_path: Path) -> Callable:
        content = file_path.read_text(encoding="utf-8")
        # Run leakage guard code audit
        LeakageGuard.check_negative_shifts_in_code(content)

        spec = importlib.util.spec_from_file_location(file_path.stem, str(file_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load module spec for {file_path}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        # Find target feature callable: either 'feature' or matching plugin name
        target_func = getattr(module, "feature", None)
        if target_func is None:
            target_func = getattr(module, file_path.stem, None)

        if not callable(target_func):
            raise AttributeError(f"Plugin {file_path.name} must define a callable 'def feature(df, **params)'")

        return target_func

    def save_snippet_plugin(self, name: str, code_str: str) -> Path:
        """Save a new python snippet plugin to the plugins/features directory."""
        # Check code for negative shift leakage
        LeakageGuard.check_negative_shifts_in_code(code_str)

        file_path = self.plugins_dir / f"{name}.py"
        file_path.write_text(code_str, encoding="utf-8")
        func = self.load_plugin_file(file_path)
        self._loaded_plugins[name] = func
        log_bus.log("plugin_loader", f"Saved and loaded snippet plugin '{name}'")
        return file_path
