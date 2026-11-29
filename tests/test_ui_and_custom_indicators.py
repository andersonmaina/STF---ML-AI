"""
Unit tests for Custom Indicator Creation and UI state coordination.
"""

import os
import shutil
import tempfile
import pytest
import pandas as pd

from core.data.generator import SyntheticGoldGenerator
from core.features.formula import SafeFormulaEngine
from core.features.leakage import LeakageGuard, LeakageViolationError
from core.features.registry import FeatureRegistry
from ui.state import AppState
from ui.theme import COLORS, FONTS


@pytest.fixture
def temp_plugins_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def df_sample():
    return SyntheticGoldGenerator(seed=42).fetch_bars(symbol="XAUUSD", timeframe="M15")


def test_create_custom_formula_indicator(temp_plugins_dir, df_sample):
    registry = FeatureRegistry(plugins_dir=temp_plugins_dir)

    formula = "(close - ema(50)) / atr(14)"
    code = (
        f"# Custom formula plugin\n"
        f"from core.features.formula import SafeFormulaEngine\n\n"
        f"def feature(df, **params):\n"
        f"    return SafeFormulaEngine(df).evaluate('{formula}')\n"
    )

    registry.plugin_loader.save_snippet_plugin("my_custom_indicator", code)
    registry.reload_plugins()

    spec = registry.get_spec("my_custom_indicator")
    assert spec is not None
    assert spec.name == "my_custom_indicator"

    res = registry.compute_feature(df_sample, "my_custom_indicator")
    assert isinstance(res, pd.DataFrame)
    assert len(res) == len(df_sample)
    assert "my_custom_indicator" in res.columns or len(res.columns) == 1


def test_create_custom_snippet_leakage_blocked(temp_plugins_dir):
    registry = FeatureRegistry(plugins_dir=temp_plugins_dir)

    bad_code = (
        "def feature(df):\n"
        "    return df['close'].shift(-3)\n"
    )

    with pytest.raises(LeakageViolationError):
        registry.plugin_loader.save_snippet_plugin("cheating_indicator", bad_code)


def test_app_state_listeners():
    state = AppState()
    received_events = []

    def on_event(ev_type, data):
        received_events.append(ev_type)

    state.add_listener(on_event)

    df = pd.DataFrame({"close": [10, 20]})
    state.set_raw_df(df)
    assert "data_changed" in received_events
    assert state.raw_df is not None


def test_cli_create_indicator_command(temp_plugins_dir):
    from core.cli import build_parser
    parser = build_parser()
    args = parser.parse_args([
        "create-indicator",
        "--name", "test_rsi_dev",
        "--formula", "rsi(14) - 50"
    ])
    assert args.command == "create-indicator"
    assert args.name == "test_rsi_dev"
    assert args.formula == "rsi(14) - 50"


def test_ui_app_tabs_instantiation():
    """Verify that StrategyFinderApp and all 11 tabs (including Live) instantiate without errors."""
    from ui.app import StrategyFinderApp
    app = StrategyFinderApp()
    try:
        assert len(app.tabs) == 11
        for tab_name in ("Data", "Features", "Rules", "Labels", "Dataset", "Model", "Test", "Live", "Experiments", "Logs", "Settings"):
            assert tab_name in app.tabs
            assert app.tabs[tab_name] is not None
        app.update_idletasks()
    finally:
        app.destroy()


def test_live_tab_inference():
    """Verify LiveTab features calculation, single tick micro-step, and model evaluation."""
    from ui.tabs.live_tab import LiveTab
    import customtkinter as ctk
    root = ctk.CTk()
    root.withdraw()
    try:
        live_tab = LiveTab(root)
        features = live_tab._compute_live_features()
        assert "rsi_14" in features
        assert "atr_14" in features
        assert "ema_spread" in features

        signal, conf, probas, reason = live_tab._evaluate_model(features)
        assert signal in (-1, 0, 1)
        assert 0.0 <= conf <= 1.0
        assert len(probas) == 3
        assert len(reason) > 0

        # Simulate micro step
        p0 = live_tab._current_price
        p1 = live_tab._simulate_micro_step()
        assert p1 > 0
    finally:
        root.destroy()
