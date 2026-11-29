"""
Instrument Preset Manager.
Manages presets in presets/ directory (e.g. XAUUSD.json).
Allows creating, editing, duplicating, listing, and loading presets.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

from core.config import InstrumentPreset
from core.logging import log_bus, LogLevel


class PresetManager:
    """Manages instrument presets in JSON format."""

    def __init__(self, presets_dir: str = "presets"):
        self.presets_dir = Path(presets_dir)
        self.presets_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_built_in_xauusd()

    def _ensure_built_in_xauusd(self) -> None:
        """Create standard XAUUSD preset if it does not exist."""
        xau_path = self.presets_dir / "XAUUSD.json"
        if not xau_path.exists():
            preset = InstrumentPreset()
            self.save_preset("XAUUSD", preset)

    def list_presets(self) -> List[str]:
        """List all available preset names."""
        return [p.stem for p in self.presets_dir.glob("*.json")]

    def load_preset(self, name: str) -> InstrumentPreset:
        """Load an instrument preset by symbol/name."""
        path = self.presets_dir / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"Preset '{name}' not found at {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        preset = InstrumentPreset(**data)
        log_bus.log("preset_manager", f"Loaded preset '{name}' ({preset.name})")
        return preset

    def save_preset(self, name: str, preset: InstrumentPreset) -> Path:
        """Save an instrument preset to disk."""
        path = self.presets_dir / f"{name}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(preset.model_dump(), f, indent=2)
        log_bus.log("preset_manager", f"Saved preset '{name}' to {path}")
        return path

    def duplicate_preset(self, source_name: str, new_name: str) -> InstrumentPreset:
        """Duplicate an existing preset under a new name."""
        preset = self.load_preset(source_name)
        preset.symbol = new_name.upper()
        preset.name = f"{preset.name} (Copy)"
        self.save_preset(new_name, preset)
        return preset

    def delete_preset(self, name: str) -> bool:
        """Delete a preset file."""
        path = self.presets_dir / f"{name}.json"
        if path.exists():
            path.unlink()
            log_bus.log("preset_manager", f"Deleted preset '{name}'")
            return True
        return False


preset_manager = PresetManager()
