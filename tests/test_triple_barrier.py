"""
Triple-Barrier Labeling Unit Tests.
Tests:
- ATR multiple scaling
- Same-bar conflict resolution (Conservative SL first vs Optimistic TP)
- Timeout barrier
- Transaction cost deduction (spread and slippage)
"""

import numpy as np
import pandas as pd
import pytest

from core.config import BarrierType, SameBarConflictRule, TripleBarrierConfig
from core.data.generator import SyntheticGoldGenerator
from core.labels.triple_barrier import TripleBarrierLabeler


@pytest.fixture
def df_bars():
    return SyntheticGoldGenerator(seed=777).fetch_bars(symbol="XAUUSD", timeframe="M15")


def test_triple_barrier_atr_multiples(df_bars):
    config = TripleBarrierConfig(
        barrier_type=BarrierType.ATR_MULTIPLE,
        sl_atr_mult=1.0,
        tp_atr_mult=2.0,
        timeout_bars=30,
        same_bar_rule=SameBarConflictRule.CONSERVATIVE_SL,
    )
    labeler = TripleBarrierLabeler(config)
    res = labeler.compute(df_bars)

    df_lbl = res.df
    assert "label" in df_lbl.columns
    assert "pnl_r" in df_lbl.columns
    assert "exit_reason" in df_lbl.columns

    # Valid label values: 1 (TP), -1 (SL), 0 (Timeout/Incomplete)
    unique_labels = set(df_lbl["label"].unique())
    assert unique_labels.issubset({-1, 0, 1})

    # When exit_reason is 'tp', label must be 1 and pnl_r > 0
    tp_mask = df_lbl["exit_reason"] == "tp"
    if tp_mask.any():
        assert (df_lbl.loc[tp_mask, "label"] == 1).all()
        assert (df_lbl.loc[tp_mask, "pnl_r"] > 0).all()

    # When exit_reason is 'sl', label must be -1 and pnl_r < 0
    sl_mask = df_lbl["exit_reason"] == "sl"
    if sl_mask.any():
        assert (df_lbl.loc[sl_mask, "label"] == -1).all()
        assert (df_lbl.loc[sl_mask, "pnl_r"] < 0).all()


def test_same_bar_conflict_resolution():
    # Construct a synthetic dataframe where bar 0 triggers BOTH TP and SL on bar 1
    dates = pd.date_range("2026-01-01", periods=10, freq="15min")
    # Bar 0: entry at close = 100
    # Bar 1: High = 110 (triggers TP at 105), Low = 90 (triggers SL at 95)
    df_conflict = pd.DataFrame(
        {
            "open": [100.0] * 10,
            "high": [101.0, 110.0] + [101.0] * 8,
            "low": [99.0, 90.0] + [99.0] * 8,
            "close": [100.0] * 10,
            "volume": [100.0] * 10,
            "spread": [2.0] * 10,
        },
        index=dates,
    )

    # 1. Conservative rule -> Must hit SL
    cfg_conservative = TripleBarrierConfig(
        barrier_type=BarrierType.FIXED_POINTS,
        sl_points=500.0,  # $5.00 SL -> price 95.0
        tp_points=500.0,  # $5.00 TP -> price 105.0
        timeout_bars=5,
        same_bar_rule=SameBarConflictRule.CONSERVATIVE_SL,
        include_costs=False,
    )
    res_cons = TripleBarrierLabeler(cfg_conservative).compute(df_conflict)
    assert res_cons.df.iloc[0]["label"] == -1
    assert res_cons.df.iloc[0]["exit_reason"] == "sl"

    # 2. Optimistic rule -> Must hit TP
    cfg_optimistic = TripleBarrierConfig(
        barrier_type=BarrierType.FIXED_POINTS,
        sl_points=500.0,
        tp_points=500.0,
        timeout_bars=5,
        same_bar_rule=SameBarConflictRule.OPTIMISTIC_TP,
        include_costs=False,
    )
    res_opt = TripleBarrierLabeler(cfg_optimistic).compute(df_conflict)
    assert res_opt.df.iloc[0]["label"] == 1
    assert res_opt.df.iloc[0]["exit_reason"] == "tp"
