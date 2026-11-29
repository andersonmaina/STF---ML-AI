"""
Central Registry of Features.
Holds built-ins, plugins, and custom formulas.
"""

from typing import Any, Callable, Dict, List, Optional
import pandas as pd

from core.features.base import FeatureParam, FeatureSpec
from core.features.builtins import (
    calc_adx,
    calc_atr,
    calc_bollinger_bands,
    calc_candle_features,
    calc_ema,
    calc_ema_distance_norm,
    calc_lags,
    calc_macd,
    calc_returns,
    calc_rolling_stats,
    calc_rsi,
    calc_session_tags,
    calc_sma,
    calc_stochastic,
    calc_time_features,
    calc_vwap,
)
from core.features.formula import SafeFormulaEngine
from core.features.loader import PluginFeatureLoader
from core.logging import log_bus, LogLevel


class FeatureRegistry:
    """Registry managing available feature extractors."""

    def __init__(self, plugins_dir: str = "plugins/features"):
        self._specs: Dict[str, FeatureSpec] = {}
        self.plugin_loader = PluginFeatureLoader(plugins_dir)
        self._register_builtins()

    def _register_builtins(self) -> None:
        self.register(
            FeatureSpec(
                name="sma",
                category="trend",
                description="Simple Moving Average",
                params=[
                    FeatureParam("period", "int", 20, min_value=2, max_value=500),
                    FeatureParam("price_col", "str", "close"),
                ],
                func=calc_sma,
            )
        )
        self.register(
            FeatureSpec(
                name="ema",
                category="trend",
                description="Exponential Moving Average",
                params=[
                    FeatureParam("period", "int", 20, min_value=2, max_value=500),
                    FeatureParam("price_col", "str", "close"),
                ],
                func=calc_ema,
            )
        )
        self.register(
            FeatureSpec(
                name="rsi",
                category="momentum",
                description="Relative Strength Index",
                params=[
                    FeatureParam("period", "int", 14, min_value=2, max_value=100),
                    FeatureParam("price_col", "str", "close"),
                ],
                func=calc_rsi,
            )
        )
        self.register(
            FeatureSpec(
                name="atr",
                category="volatility",
                description="Average True Range",
                params=[FeatureParam("period", "int", 14, min_value=2, max_value=100)],
                func=calc_atr,
            )
        )
        self.register(
            FeatureSpec(
                name="macd",
                category="momentum",
                description="MACD Indicator",
                params=[
                    FeatureParam("fast_period", "int", 12),
                    FeatureParam("slow_period", "int", 26),
                    FeatureParam("signal_period", "int", 9),
                ],
                func=calc_macd,
            )
        )
        self.register(
            FeatureSpec(
                name="bollinger",
                category="volatility",
                description="Bollinger Bands and %B",
                params=[
                    FeatureParam("period", "int", 20),
                    FeatureParam("num_std", "float", 2.0),
                ],
                func=calc_bollinger_bands,
            )
        )
        self.register(
            FeatureSpec(
                name="stochastic",
                category="momentum",
                description="Stochastic Oscillator (%K, %D)",
                params=[
                    FeatureParam("k_period", "int", 14),
                    FeatureParam("d_period", "int", 3),
                ],
                func=calc_stochastic,
            )
        )
        self.register(
            FeatureSpec(
                name="adx",
                category="trend",
                description="Average Directional Index",
                params=[FeatureParam("period", "int", 14)],
                func=calc_adx,
            )
        )
        self.register(
            FeatureSpec(
                name="returns",
                category="momentum",
                description="Recent Lagged Returns",
                params=[FeatureParam("lags", "list", [1, 3, 5])],
                func=calc_returns,
            )
        )
        self.register(
            FeatureSpec(
                name="rolling_stats",
                category="statistical",
                description="Rolling Standard Deviation, Z-Score, Skew",
                params=[FeatureParam("period", "int", 20)],
                func=calc_rolling_stats,
            )
        )
        self.register(
            FeatureSpec(
                name="candle_features",
                category="candle",
                description="Candle body ratio, wick ratios, and range",
                params=[],
                func=calc_candle_features,
            )
        )
        self.register(
            FeatureSpec(
                name="hour_of_day",
                category="time",
                description="Hour of day (0-23)",
                params=[],
                func=calc_time_features,
            )
        )
        self.register(
            FeatureSpec(
                name="session_tag",
                category="time",
                description="Asian, London, and New York binary session tags",
                params=[],
                func=calc_session_tags,
            )
        )
        self.register(
            FeatureSpec(
                name="ema_distance_norm",
                category="trend",
                description="Normalized distance from Close to EMA by ATR",
                params=[
                    FeatureParam("period", "int", 50),
                    FeatureParam("atr_period", "int", 14),
                ],
                func=calc_ema_distance_norm,
            )
        )
        self.register(
            FeatureSpec(
                name="candle_body_ratio",
                category="candle",
                description="Candle body divided by range",
                params=[],
                func=calc_candle_features,
            )
        )
        self.register(
            FeatureSpec(
                name="vwap",
                category="volume",
                description="Volume Weighted Average Price and Distance",
                params=[
                    FeatureParam("anchor", "str", "D"),
                    FeatureParam("rolling_period", "int", 0, min_value=0, max_value=500),
                ],
                func=calc_vwap,
            )
        )

    def register(self, spec: FeatureSpec) -> None:
        self._specs[spec.name] = spec

    def get_spec(self, name: str) -> Optional[FeatureSpec]:
        return self._specs.get(name)

    def get(self, name: str, default: Optional[Callable] = None) -> Optional[Callable]:
        """Returns the callable calculation function for a feature spec."""
        spec = self.get_spec(name)
        if spec and spec.func:
            return spec.func
        # Check plugins
        plugins = self.plugin_loader.discover_and_load()
        if name in plugins:
            return plugins[name]
        return default

    def __getitem__(self, name: str) -> Callable:
        fn = self.get(name)
        if fn is None:
            raise KeyError(f"Feature '{name}' not found in registry")
        return fn

    def __contains__(self, name: str) -> bool:
        return name in self._specs

    def list_specs(self) -> List[FeatureSpec]:
        return list(self._specs.values())

    def reload_plugins(self) -> None:
        plugins = self.plugin_loader.discover_and_load()
        for name, func in plugins.items():
            self.register(
                FeatureSpec(
                    name=name,
                    category="custom_plugin",
                    description=f"Plugin feature from {name}.py",
                    func=func,
                )
            )

    def compute_feature(
        self,
        df: pd.DataFrame,
        name: str,
        params: Optional[Dict[str, Any]] = None,
        formula: Optional[str] = None,
    ) -> pd.DataFrame:
        """Compute a single feature by name or formula."""
        if formula:
            engine = SafeFormulaEngine(df)
            res_series = engine.evaluate(formula)
            col_name = name or "formula_feature"
            return pd.DataFrame({col_name: res_series}, index=df.index)

        spec = self.get_spec(name)
        if not spec:
            # Check if plugin is available
            plugins = self.plugin_loader.discover_and_load()
            if name in plugins:
                spec = FeatureSpec(name=name, category="plugin", description="Plugin", func=plugins[name])
                self.register(spec)
            else:
                raise ValueError(f"Feature '{name}' not found in registry")

        if not spec.func:
            raise ValueError(f"Feature '{name}' has no callable function")

        p = params or {}
        res = spec.func(df, **p)
        if isinstance(res, pd.Series):
            res = pd.DataFrame({res.name or name: res}, index=df.index)
        return res


# Global singleton registry instance
feature_registry = FeatureRegistry()
