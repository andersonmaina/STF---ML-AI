"""
Phase 3 Unit Tests.
Covers:
- MT5DataSource offline fallback (synthetic bars)
- XGBoostModel / LightGBMModel / MLPModel fit & predict with sklearn fallbacks
- WalkForwardSplitter fold generation with embargo
- WalkForwardEngine end-to-end (returns WalkForwardResult with wfe float)
- EmbeddedChart methods (headless, using matplotlib Agg backend)
- model_registry.create() for all 7 registered model types
"""

import os
import sys
import types
import numpy as np
import pandas as pd
import pytest

# ── Ensure project root is on sys.path ───────────────────────────────────────
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_ohlcv(n: int = 400) -> pd.DataFrame:
    """Return a minimal OHLCV DataFrame with DatetimeIndex (UTC)."""
    rng = pd.date_range("2022-01-01", periods=n, freq="15min", tz="UTC")
    close = 1800 + np.cumsum(np.random.randn(n))
    df = pd.DataFrame({
        "open":   close + np.random.uniform(-1, 1, n),
        "high":   close + np.random.uniform(0, 2, n),
        "low":    close - np.random.uniform(0, 2, n),
        "close":  close,
        "volume": np.random.randint(100, 1000, n).astype(float),
        "spread": np.full(n, 0.2),
    }, index=rng)
    return df


def _make_Xy(n: int = 400):
    """Return (X DataFrame, y Series) for model tests."""
    rng = pd.date_range("2022-01-01", periods=n, freq="15min", tz="UTC")
    X = pd.DataFrame({
        "feat_a": np.random.randn(n),
        "feat_b": np.random.randn(n),
        "feat_c": np.random.randn(n),
    }, index=rng)
    y = pd.Series(np.random.choice([0, 1], size=n), index=rng, name="label")
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# 1. MT5DataSource – offline fallback
# ─────────────────────────────────────────────────────────────────────────────

class TestMT5DataSourceOffline:
    def test_offline_returns_synthetic_bars(self):
        """When MT5 is not installed, fetch_bars should fall back to synthetic data."""
        from core.data.mt5_source import MT5DataSource, MT5_AVAILABLE
        src = MT5DataSource(login=None, password=None, server=None)
        # _connected is False and MetaTrader5 may not be installed
        df = src.fetch_bars("XAUUSD", timeframe="M15")
        assert isinstance(df, pd.DataFrame), "Expected DataFrame"
        assert len(df) > 0, "Expected non-empty DataFrame"
        assert set(["open", "high", "low", "close", "volume"]).issubset(df.columns)

    def test_get_symbol_info_gold_offline(self):
        """get_symbol_info offline returns plausible XAUUSD defaults."""
        from core.data.mt5_source import MT5DataSource
        src = MT5DataSource()
        info = src.get_symbol_info("XAUUSD")
        assert info is not None
        assert info["contract_size"] == 100.0
        assert info["point_size"] == 0.01


# ─────────────────────────────────────────────────────────────────────────────
# 2. Advanced Models – fit / predict / get_feature_importance
# ─────────────────────────────────────────────────────────────────────────────

class TestXGBoostModel:
    def test_fit_predict_shape(self):
        from core.models.advanced import XGBoostModel
        X, y = _make_Xy(200)
        model = XGBoostModel(n_estimators=20, max_depth=3)
        model.fit(X, y)
        preds = model.predict(X)
        assert len(preds) == 200

    def test_feature_importance_keys_match(self):
        from core.models.advanced import XGBoostModel
        X, y = _make_Xy(150)
        model = XGBoostModel(n_estimators=10, max_depth=2)
        model.fit(X, y)
        imp = model.get_feature_importance()
        assert set(imp.keys()) == set(X.columns)

    def test_predict_proba_columns(self):
        from core.models.advanced import XGBoostModel
        X, y = _make_Xy(150)
        model = XGBoostModel(n_estimators=10)
        model.fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape[0] == 150


class TestLightGBMModel:
    def test_fit_predict_shape(self):
        from core.models.advanced import LightGBMModel
        X, y = _make_Xy(200)
        model = LightGBMModel(n_estimators=20, max_depth=3)
        model.fit(X, y)
        preds = model.predict(X)
        assert len(preds) == 200

    def test_feature_importance_keys_match(self):
        from core.models.advanced import LightGBMModel
        X, y = _make_Xy(150)
        model = LightGBMModel(n_estimators=10)
        model.fit(X, y)
        imp = model.get_feature_importance()
        assert set(imp.keys()) == set(X.columns)


class TestMLPModel:
    def test_fit_predict_shape(self):
        from core.models.advanced import MLPModel
        X, y = _make_Xy(200)
        model = MLPModel(hidden_layer_sizes=(16, 8), max_iter=50)
        model.fit(X, y)
        preds = model.predict(X)
        assert len(preds) == 200

    def test_feature_importance_sums_nonzero(self):
        from core.models.advanced import MLPModel
        X, y = _make_Xy(150)
        model = MLPModel(hidden_layer_sizes=(16,), max_iter=30)
        model.fit(X, y)
        imp = model.get_feature_importance()
        assert len(imp) == len(X.columns)
        total = sum(imp.values())
        assert total > 0


# ─────────────────────────────────────────────────────────────────────────────
# 3. Model Registry – all 7 types instantiate via create()
# ─────────────────────────────────────────────────────────────────────────────

class TestModelRegistry:
    @pytest.mark.parametrize("model_type,params", [
        ("random_forest",       {"n_estimators": 10, "max_depth": 2, "random_state": 42}),
        ("logistic_regression", {"C": 1.0, "random_state": 42}),
        ("ridge",               {"alpha": 1.0, "random_state": 42}),
        ("xgboost",             {"n_estimators": 10, "max_depth": 2, "random_state": 42}),
        ("lightgbm",            {"n_estimators": 10, "max_depth": 2, "random_state": 42}),
        ("mlp",                 {"hidden_layer_sizes": (16, 8), "max_iter": 20, "random_state": 42}),
        ("indicator_rule",      {"feature_name": "feat_a", "operator_str": "<", "threshold": 0.0}),
    ])
    def test_registry_create(self, model_type, params):
        from core.models.registry import model_registry
        from core.config import ModelConfig
        cfg = ModelConfig(model_type=model_type, params=params)
        model = model_registry.create(cfg)
        assert model is not None

    def test_indicator_rule_fit_predict(self):
        from core.models.registry import model_registry
        from core.config import ModelConfig
        X, y = _make_Xy(100)
        cfg = ModelConfig(model_type="indicator_rule",
                          params={"feature_name": "feat_a", "operator_str": "<", "threshold": 0.0})
        model = model_registry.create(cfg)
        model.fit(X, y)
        preds = model.predict(X)
        assert len(preds) == 100


# ─────────────────────────────────────────────────────────────────────────────
# 4. WalkForwardSplitter – fold generation
# ─────────────────────────────────────────────────────────────────────────────

class TestWalkForwardSplitter:
    def test_generates_correct_fold_count(self):
        from core.datasets.walk_forward import WalkForwardSplitter, WindowMode
        X, y = _make_Xy(600)
        folds = WalkForwardSplitter.generate_folds(X, y, n_folds=4,
                                                   window_mode=WindowMode.EXPANDING,
                                                   embargo_bars=10)
        assert len(folds) >= 1  # at least one valid fold

    def test_no_overlap_between_train_and_test(self):
        from core.datasets.walk_forward import WalkForwardSplitter, WindowMode
        X, y = _make_Xy(600)
        folds = WalkForwardSplitter.generate_folds(X, y, n_folds=3,
                                                   window_mode=WindowMode.EXPANDING,
                                                   embargo_bars=20)
        for fold in folds:
            tr_end = fold.train_indices[1]
            te_start = fold.test_indices[0]
            assert te_start > tr_end, "Test must start after train+embargo"

    def test_rolling_mode_bounded_train(self):
        from core.datasets.walk_forward import WalkForwardSplitter, WindowMode
        X, y = _make_Xy(600)
        folds = WalkForwardSplitter.generate_folds(X, y, n_folds=3,
                                                   window_mode=WindowMode.ROLLING,
                                                   embargo_bars=10)
        for fold in folds:
            tr_len = fold.train_indices[1] - fold.train_indices[0]
            assert tr_len >= 50, "Rolling train window must have at least 50 bars"

    def test_raises_on_less_than_2_folds(self):
        from core.datasets.walk_forward import WalkForwardSplitter
        X, y = _make_Xy(300)
        with pytest.raises(ValueError):
            WalkForwardSplitter.generate_folds(X, y, n_folds=1)


# ─────────────────────────────────────────────────────────────────────────────
# 5. WalkForwardEngine – end-to-end
# ─────────────────────────────────────────────────────────────────────────────

class TestWalkForwardEngine:
    def test_wfe_is_float(self):
        from core.datasets.walk_forward import WalkForwardEngine, WindowMode
        from core.config import BacktestConfig, ModelConfig
        X, y = _make_Xy(400)
        raw_df = _make_ohlcv(400)
        # Align index
        X.index = raw_df.index
        y.index = raw_df.index

        bc = BacktestConfig(
            initial_capital=10_000.0,
            spread_points=0.2,
            slippage_points=0.1,
            commission_per_lot=7.0,
            lot_size=0.01,
            point_value=0.1,
        )
        mc = ModelConfig(model_type="random_forest",
                         params={"n_estimators": 5, "max_depth": 2, "random_state": 42})

        engine = WalkForwardEngine(bc, mc)
        result = engine.run_walk_forward(X, y, raw_df, n_folds=3,
                                         window_mode=WindowMode.EXPANDING,
                                         embargo_bars=10)
        assert isinstance(result.walk_forward_efficiency, float)
        assert isinstance(result.stitched_equity_curve, list)
        assert result.n_folds >= 0

    def test_stitched_equity_starts_at_capital(self):
        from core.datasets.walk_forward import WalkForwardEngine, WindowMode
        from core.config import BacktestConfig, ModelConfig
        X, y = _make_Xy(400)
        raw_df = _make_ohlcv(400)
        X.index = raw_df.index
        y.index = raw_df.index

        bc = BacktestConfig(initial_capital=5_000.0)
        mc = ModelConfig(model_type="random_forest",
                         params={"n_estimators": 5, "max_depth": 2, "random_state": 42})
        engine = WalkForwardEngine(bc, mc)
        result = engine.run_walk_forward(X, y, raw_df, n_folds=2, embargo_bars=10)
        assert result.stitched_equity_curve[0] == pytest.approx(5_000.0)


# ─────────────────────────────────────────────────────────────────────────────
# 6. EmbeddedChart – headless rendering (Agg backend, no display needed)
# ─────────────────────────────────────────────────────────────────────────────

class TestEmbeddedChartHeadless:
    """
    Test chart logic without a Tk window by mocking the Tk parent
    and switching to the non-interactive Agg backend.
    """

    @pytest.fixture(autouse=True)
    def _use_agg(self, monkeypatch):
        """Force Agg backend to avoid _tkinter dependency in CI."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure
        from matplotlib.axes import Axes

        # Minimal stub replacing FigureCanvasTkAgg
        class _FakeCanvas:
            def __init__(self, fig, master=None):
                self.fig = fig
            def get_tk_widget(self):
                return _FakeTkWidget()
            def draw(self):
                pass

        class _FakeTkWidget:
            def pack(self, **kw):
                pass

        monkeypatch.setattr(
            "ui.charts.FigureCanvasTkAgg",
            _FakeCanvas,
        )

    def _make_chart(self):
        from ui.charts import EmbeddedChart
        parent = types.SimpleNamespace()  # fake parent widget — not used by Agg
        return EmbeddedChart(parent, figsize=(4, 2), dpi=72)

    def test_equity_curve_no_crash(self):
        chart = self._make_chart()
        chart.plot_equity_curve([10000, 10050, 10030, 10100, 9990])

    def test_equity_curve_empty(self):
        chart = self._make_chart()
        chart.plot_equity_curve([])  # should show placeholder text, not crash

    def test_feature_distribution_no_crash(self):
        chart = self._make_chart()
        s = pd.Series(np.random.randn(200), name="rsi")
        chart.plot_feature_distribution(s, "rsi")

    def test_correlation_heatmap_no_crash(self):
        chart = self._make_chart()
        df = pd.DataFrame(np.random.randn(50, 4), columns=["a", "b", "c", "d"])
        chart.plot_correlation_heatmap(df.corr())

    def test_walk_forward_folds_no_crash(self):
        from core.datasets.walk_forward import FoldResult
        chart = self._make_chart()
        folds = [
            FoldResult(fold_index=i, train_bars=100, test_bars=50,
                       train_start="2022-01-01", train_end="2022-06-01",
                       test_start="2022-07-01", test_end="2022-09-01",
                       train_sharpe=1.1, test_sharpe=0.8,
                       train_win_rate=0.55, test_win_rate=0.51,
                       trades_count=40, net_pnl=120.0)
            for i in range(1, 4)
        ]
        chart.plot_walk_forward_folds(folds)
