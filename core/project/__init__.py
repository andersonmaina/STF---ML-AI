"""
Project and Preset management.
"""

from core.project.preset import PresetManager, preset_manager
from core.project.runner import PipelineRunner, PipelineRunResult

__all__ = [
    "PresetManager",
    "preset_manager",
    "PipelineRunner",
    "PipelineRunResult",
]
