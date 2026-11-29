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
    try:
        app = StrategyFinderApp()
    except Exception as e:
        import pytest
        pytest.skip(f"Tkinter / Tcl not available in headless environment: {e}")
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
    try:
        root = ctk.CTk()
    except Exception as e:
        import pytest
        pytest.skip(f"Tkinter / Tcl not available in headless environment: {e}")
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


def test_user_reported_bug_fixes():
    """Verify bug fixes for ValidationResult counts, labeler create_labels, BacktestMetrics drawdown, and AppState labeled_outcomes."""
    from core.data.base import ValidationResult, ValidationIssue
    from core.config import TripleBarrierConfig, FixedHorizonConfig, BarrierType, SameBarConflictRule
    from core.labels.triple_barrier import TripleBarrierLabeler
    from core.labels.fixed_horizon import FixedHorizonLabeler
    from core.backtest.metrics import BacktestMetrics
    from core.data.generator import SyntheticGoldGenerator
    from ui.state import app_state

    # 1. ValidationResult properties
    val = ValidationResult(
        is_valid=False,
        total_bars=100,
        issues=[
            ValidationIssue(issue_type="gap", message="Gap found", count=3),
            ValidationIssue(issue_type="bad_bar", message="Bad bar", count=2),
            ValidationIssue(issue_type="duplicate", message="Dupes", count=1),
            ValidationIssue(issue_type="nan_price", message="NaNs", count=4),
        ]
    )
    assert val.gaps_count == 3
    assert val.bad_bars_count == 2
    assert val.duplicates_count == 1
    assert val.nan_count == 4

    # 2. TripleBarrierLabeler.create_labels with aliased config arguments
    df = SyntheticGoldGenerator(seed=42).generate(n_bars=80)
    tb_cfg = TripleBarrierConfig(
        barrier_type=BarrierType.ATR_MULTIPLE,
        sl_multiplier=1.2,
        tp_multiplier=2.4,
        timeout_bars=20,
    )
    assert tb_cfg.sl_atr_mult == 1.2
    assert tb_cfg.tp_atr_mult == 2.4
    tb_labeler = TripleBarrierLabeler(tb_cfg)
    tb_df = tb_labeler.create_labels(df)
    assert "label" in tb_df.columns
    assert len(tb_df) == len(df)

    # 3. FixedHorizonLabeler.create_labels with aliased config arguments
    fh_cfg = FixedHorizonConfig(
        horizon_bars=5,
        task_type="multiclass",
        dead_zone_threshold=0.002,
    )
    assert fh_cfg.task == "multiclass"
    assert fh_cfg.threshold_pct == 0.002
    fh_labeler = FixedHorizonLabeler(fh_cfg)
    fh_df = fh_labeler.create_labels(df)
    assert "label" in fh_df.columns
    assert len(fh_df) == len(df)

    # 4. BacktestMetrics.max_drawdown_dollars
    bm = BacktestMetrics(max_drawdown_cash=450.75, max_drawdown_pct=4.5)
    assert bm.max_drawdown_dollars == 450.75

    # 5. AppState.labeled_outcomes and set_labeled_outcomes
    assert hasattr(app_state, "labeled_outcomes")
    app_state.set_labeled_outcomes(tb_df)
    assert app_state.labeled_outcomes is tb_df


def test_zero_sample_backtest_and_splitter_protections():
    """Verify that small datasets never produce empty X_test and models do not crash on 0 samples."""
    import numpy as np
    import pandas as pd
    from core.datasets.splitters import TimeSplitter
    from core.models.baseline import RandomForestModel, LogisticRegressionModel
    from core.backtest.engine import BacktestEngine
    from core.config import BacktestConfig

    # 1. TimeSplitter on small dataset with large embargo_bars
    X = pd.DataFrame({"feat1": range(100), "feat2": range(100)})
    y = pd.Series([1, -1] * 50)
    splits = TimeSplitter.split(X, y, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, embargo_bars=50)
    assert len(splits.X_test) > 0, "X_test must never be empty"
    assert len(splits.X_train) > 0, "X_train must never be empty"

    # 2. TimeSplitter on very small dataset (20 bars)
    X_small = pd.DataFrame({"feat1": range(20)})
    y_small = pd.Series([1] * 20)
    splits_small = TimeSplitter.split(X_small, y_small, embargo_bars=10)
    assert len(splits_small.X_test) > 0
    assert len(splits_small.X_train) > 0

    # 3. Model predict and predict_proba on 0 samples does not raise
    rf = RandomForestModel(n_estimators=10, max_depth=3)
    rf.fit(X, y)
    empty_X = X.iloc[0:0]
    preds = rf.predict(empty_X)
    assert len(preds) == 0
    probas = rf.predict_proba(empty_X)
    assert len(probas) == 0

    lr = LogisticRegressionModel()
    lr.fit(X, y)
    assert len(lr.predict(empty_X)) == 0

    # 4. BacktestEngine on 0 bars does not crash
    engine = BacktestEngine(BacktestConfig())
    res = engine.run_backtest(df_bars=pd.DataFrame(), signals=np.array([], dtype=int))
    assert res.metrics.total_trades == 0
    assert len(res.trades) == 0
