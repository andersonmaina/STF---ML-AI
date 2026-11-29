"""
Phase 4 Unit Tests — Rule Canvas.
Tests the core data model, compiler and IndicatorPredictor integration
without spinning up a Tk window.
"""

import sys
import os
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


# ─────────────────────────────────────────────────────────────────────────────
# BlockNode data model
# ─────────────────────────────────────────────────────────────────────────────

class TestBlockNode:
    def test_node_id_increments(self):
        from ui.tabs.rules_tab import BlockNode
        n1 = BlockNode("RSI", 100, 100)
        n2 = BlockNode("EMA", 300, 100)
        assert n2.node_id > n1.node_id

    def test_feature_column_rsi(self):
        from ui.tabs.rules_tab import BlockNode
        node = BlockNode("RSI", 0, 0, period=14)
        assert "rsi" in node.feature_column()

    def test_feature_column_no_period(self):
        from ui.tabs.rules_tab import BlockNode
        node = BlockNode("Returns", 0, 0, period=0)
        # No period suffix expected for Returns
        col = node.feature_column()
        assert "returns" in col

    def test_to_dict_round_trip(self):
        from ui.tabs.rules_tab import BlockNode
        orig = BlockNode("MACD", 200, 150, operator="<", threshold=0.0, period=12)
        d = orig.to_dict()
        restored = BlockNode.from_dict(d)
        assert restored.indicator == "MACD"
        assert restored.threshold == 0.0
        assert restored.period == 12
        assert restored.node_id == orig.node_id


# ─────────────────────────────────────────────────────────────────────────────
# RuleCompiler
# ─────────────────────────────────────────────────────────────────────────────

class TestRuleCompiler:
    def _make_nodes(self, *specs):
        from ui.tabs.rules_tab import BlockNode
        nodes = []
        for ind, op, th in specs:
            nodes.append(BlockNode(ind, 0, 0, operator=op, threshold=th))
        return nodes

    def test_single_block_string(self):
        from ui.tabs.rules_tab import RuleCompiler
        from ui.tabs.rules_tab import BlockNode
        node = BlockNode("RSI", 0, 0, operator="<", threshold=30.0, period=14)
        compiler = RuleCompiler()
        result = compiler.compile_to_rule_string([node], [])
        assert "signal" in result
        assert "<" in result
        assert "30.0" in result

    def test_multi_block_includes_join_op(self):
        from ui.tabs.rules_tab import RuleCompiler, BlockNode
        n1 = BlockNode("RSI",  0,   0, operator="<",  threshold=30.0, join_op="AND")
        n2 = BlockNode("EMA",  200, 0, operator=">",  threshold=50.0, join_op="AND")
        compiler = RuleCompiler()
        rule = compiler.compile_to_rule_string([n1, n2], [(n1.node_id, n2.node_id)])
        assert "AND" in rule

    def test_empty_canvas_returns_comment(self):
        from ui.tabs.rules_tab import RuleCompiler
        compiler = RuleCompiler()
        result = compiler.compile_to_rule_string([], [])
        assert "#" in result  # comment line

    def test_compile_to_indicator_predictor_single(self):
        from ui.tabs.rules_tab import RuleCompiler, BlockNode
        from core.models.indicator_predictor import IndicatorPredictor
        node = BlockNode("RSI", 0, 0, operator="<", threshold=30.0, period=14)
        compiler = RuleCompiler()
        predictor = compiler.compile_to_indicator_predictor([node], [])
        assert isinstance(predictor, IndicatorPredictor)

    def test_compile_empty_returns_none(self):
        from ui.tabs.rules_tab import RuleCompiler
        compiler = RuleCompiler()
        result = compiler.compile_to_indicator_predictor([], [])
        assert result is None

    def test_compiled_predictor_predicts(self):
        from ui.tabs.rules_tab import RuleCompiler, BlockNode
        from core.models.indicator_predictor import IndicatorPredictor

        node = BlockNode("RSI", 0, 0, operator="<", threshold=0.5, period=14)
        # Override feature column to something we can synthesize
        node.indicator = "Custom Column"  # maps to 'custom_column' column

        compiler = RuleCompiler()
        predictor = compiler.compile_to_indicator_predictor([node], [])

        # Build a dataset with the expected column name
        col = node.feature_column()
        n = 50
        rng = pd.date_range("2022-01-01", periods=n, freq="15min", tz="UTC")
        X = pd.DataFrame({col: np.linspace(-1, 1, n)}, index=rng)
        y = pd.Series([0] * n, index=rng)

        predictor.fit(X, y)
        preds = predictor.predict(X)
        assert len(preds) == n
        # First half should be 1 (< 0.5), second half 0
        assert preds[0] == 1
        assert preds[-1] == 0
