"""
Feature Engine for Strategy Finder.
"""

from core.features.base import FeatureParam, FeatureSpec, FeatureProtocol
from core.features.registry import FeatureRegistry, feature_registry
from core.features.formula import SafeFormulaEngine
from core.features.leakage import LeakageGuard, LeakageViolationError
from core.features.loader import PluginFeatureLoader

__all__ = [
    "FeatureParam",
    "FeatureSpec",
    "FeatureProtocol",
    "FeatureRegistry",
    "feature_registry",
    "SafeFormulaEngine",
    "LeakageGuard",
    "LeakageViolationError",
    "PluginFeatureLoader",
]
