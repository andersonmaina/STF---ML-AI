"""
Label Engine for Strategy Finder.
Configurable labeling: Fixed Horizon and Triple Barrier (TP/SL outcome).
Strict separation layer ensures labels are NEVER available as features.
"""

from core.labels.base import LabelSpec, LabelResult
from core.labels.fixed_horizon import FixedHorizonLabeler
from core.labels.triple_barrier import TripleBarrierLabeler
from core.labels.guard import LabelLeakageGuard

__all__ = [
    "LabelSpec",
    "LabelResult",
    "FixedHorizonLabeler",
    "TripleBarrierLabeler",
    "LabelLeakageGuard",
]
