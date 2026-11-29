"""
Base specifications and data containers for Labels.
"""

from dataclasses import dataclass, field
from typing import Dict
import pandas as pd


@dataclass
class LabelSpec:
    name: str
    description: str
    label_type: str  # "fixed_horizon", "triple_barrier", "custom"


@dataclass
class LabelResult:
    """
    Labels DataFrame contains:
    - label: categorical/integer target (e.g., 1 for Long Win, -1 for Loss, 0 for Timeout/Flat)
    - pnl_r: return in units of R (risk)
    - exit_price: price at barrier touch
    - bars_to_exit: holding duration in bars
    - exit_reason: 'tp', 'sl', 'timeout'
    """
    df: pd.DataFrame
    distribution: Dict[str, int]
    class_balance: Dict[str, float]
    summary: str = ""
