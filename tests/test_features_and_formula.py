"""
Unit tests for Feature Engine and Safe AST Formula Parser.
"""

import pandas as pd
import pytest

from core.data.generator import SyntheticGoldGenerator
from core.features.builtins import (
    calc_atr,
    calc_ema,
    calc_macd,
    calc_rsi,
    calc_session_tags,
)
from core.features.formula import SafeFormulaEngine, FormulaSecurityError
from core.features.registry import FeatureRegistry, feature_registry


@pytest.fixture
def df_bars():
    return SyntheticGoldGenerator(seed=42).fetch_bars(symbol="XAUUSD", timeframe="M15")


def test_builtin_indicators(df_bars):
    atr_df = calc_atr(df_bars, period=14)
    assert "atr_14" in atr_df.columns
    assert (atr_df["atr_14"].dropna() > 0).all()

    rsi_df = calc_rsi(df_bars, period=14)
    assert "rsi_14" in rsi_df.columns
    assert (rsi_df["rsi_14"].dropna() >= 0).all() and (rsi_df["rsi_14"].dropna() <= 100).all()

    ema_df = calc_ema(df_bars, period=50)
    assert "ema_50" in ema_df.columns

    sessions = calc_session_tags(df_bars)
    assert "session_asian" in sessions.columns
    assert "session_london" in sessions.columns
    assert "session_ny" in sessions.columns


def test_safe_formula_eval(df_bars):
    engine = SafeFormulaEngine(df_bars)
    # Valid mathematical expression
    s1 = engine.evaluate("(close - ema(close, 50)) / atr(14)")
    assert isinstance(s1, pd.Series)
    assert len(s1) == len(df_bars)

    # Valid indicator expression
    s2 = engine.evaluate("rsi(14) - 50")
    assert isinstance(s2, pd.Series)


def test_safe_formula_security_blocks(df_bars):
    engine = SafeFormulaEngine(df_bars)

    # Reject imports
    with pytest.raises(FormulaSecurityError):
        engine.evaluate("__import__('os').system('dir')")

    # Reject dunder access
    with pytest.raises(FormulaSecurityError):
        engine.evaluate("close.__class__")

    # Reject negative shift
    with pytest.raises(FormulaSecurityError):
        engine.evaluate("shift(close, -1)")

    # Reject execution / statements
    with pytest.raises(FormulaSecurityError):
        engine.evaluate("x = 5")
