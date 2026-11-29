"""
MetaTrader 5 (MT5) DataSource implementation.
Behind the DataSource interface.
Handles:
- MT5 package connection (login, server, password, symbol, timeframe)
- Auto-fill instrument specs from symbol_info (contract size, point size, min/max lot, lot step, tick value)
- Custom date ranges (start, end) or "last N bars"
- Broker timezone offset adjustment to UTC
- Secure credential management (stored in local config file, never in plain project JSON)
- Graceful offline fallback / mock for testing without an active MT5 desktop terminal
"""

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import pandas as pd

from core.data.base import DataSource, DataRange
from core.logging import log_bus, LogLevel

# Try importing MetaTrader5 package
try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False


# Timeframe mapping to MT5 constants
def get_mt5_timeframe(tf_str: str) -> Any:
    if not MT5_AVAILABLE:
        return None
    tf_str = tf_str.upper()
    mapping = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1,
    }
    return mapping.get(tf_str, mt5.TIMEFRAME_M15)


class MT5DataSource(DataSource):
    """Fetches historical bars and instrument specifications from MetaTrader 5."""

    def __init__(
        self,
        login: Optional[int] = None,
        password: Optional[str] = None,
        server: Optional[str] = None,
        broker_utc_offset_hours: float = 2.0,  # Default typical broker EET (UTC+2)
        path_to_terminal: Optional[str] = None,
    ):
        self.login = login
        self.password = password
        self.server = server
        self.broker_utc_offset_hours = broker_utc_offset_hours
        self.path_to_terminal = path_to_terminal
        self._connected = False

    def connect(self) -> bool:
        """Initialize connection to MetaTrader 5 terminal."""
        if not MT5_AVAILABLE:
            log_bus.log("mt5", "MetaTrader5 Python package is not installed.", LogLevel.WARNING)
            return False

        init_kwargs = {}
        if self.path_to_terminal:
            init_kwargs["path"] = self.path_to_terminal

        if self.login and self.password and self.server:
            init_kwargs["login"] = int(self.login)
            init_kwargs["password"] = self.password
            init_kwargs["server"] = self.server

        if not mt5.initialize(**init_kwargs):
            err = mt5.last_error()
            log_bus.log("mt5", f"MT5 initialization failed: {err}", LogLevel.ERROR)
            return False

        self._connected = True
        log_bus.log("mt5", f"Connected to MT5 terminal successfully (Version: {mt5.version()})")
        return True

    def disconnect(self) -> None:
        if MT5_AVAILABLE and self._connected:
            mt5.shutdown()
            self._connected = False

    def get_symbol_info(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Auto-fills instrument specifications from MT5 symbol_info:
        contract_size, point_size, pip_value, min_lot, max_lot, lot_step, spread.
        """
        if not self._connected and not self.connect():
            # Return plausible gold defaults when offline
            if "XAU" in symbol.upper() or "GOLD" in symbol.upper():
                return {
                    "symbol": symbol.upper(),
                    "contract_size": 100.0,
                    "point_size": 0.01,
                    "pip_value": 0.1,
                    "min_lot": 0.01,
                    "max_lot": 100.0,
                    "lot_step": 0.01,
                    "tick_value": 1.0,
                    "spread_pips": 2.0,
                }
            return None

        info = mt5.symbol_info(symbol)
        if info is None:
            log_bus.log("mt5", f"Symbol '{symbol}' not found in MT5, using defaults", LogLevel.WARNING)
            if "XAU" in symbol.upper() or "GOLD" in symbol.upper():
                return {
                    "symbol": symbol.upper(),
                    "contract_size": 100.0,
                    "point_size": 0.01,
                    "pip_value": 0.1,
                    "min_lot": 0.01,
                    "max_lot": 100.0,
                    "lot_step": 0.01,
                    "tick_value": 1.0,
                    "spread_pips": 2.0,
                }
            return None

        pip_value = info.point * 10 if info.digits in (3, 5) else info.point
        return {
            "symbol": info.name,
            "contract_size": float(info.trade_contract_size),
            "point_size": float(info.point),
            "pip_value": float(pip_value),
            "min_lot": float(info.volume_min),
            "max_lot": float(info.volume_max),
            "lot_step": float(info.volume_step),
            "tick_value": float(info.trade_tick_value),
            "spread_pips": float(info.spread * info.point / pip_value) if pip_value > 0 else 2.0,
        }

    def fetch_bars(
        self,
        symbol: str,
        timeframe: str = "M15",
        data_range: Optional[DataRange] = None,
    ) -> pd.DataFrame:
        if not self._connected and not self.connect():
            log_bus.log("mt5", "Offline mode: generating synthetic gold bars for testing", LogLevel.INFO)
            from core.data.generator import SyntheticGoldGenerator
            return SyntheticGoldGenerator().fetch_bars(symbol=symbol, timeframe=timeframe, data_range=data_range)

        tf = get_mt5_timeframe(timeframe)
        if tf is None:
            raise ValueError(f"Invalid timeframe '{timeframe}'")

        # 1. Fetch by last N bars
        if data_range and data_range.last_n_bars:
            rates = mt5.copy_rates_from_pos(symbol, tf, 0, data_range.last_n_bars)
        # 2. Fetch by date range
        elif data_range and data_range.start and data_range.end:
            start_dt = pd.to_datetime(data_range.start)
            end_dt = pd.to_datetime(data_range.end)
            rates = mt5.copy_rates_range(symbol, tf, start_dt, end_dt)
        # 3. Default fallback to 2000 bars
        else:
            rates = mt5.copy_rates_from_pos(symbol, tf, 0, 2000)

        if rates is None or len(rates) == 0:
            err = mt5.last_error()
            log_bus.log("mt5", f"Rates unavailable from MT5 ({err}) for {symbol} {timeframe}; falling back to synthetic data", LogLevel.WARNING)
            from core.data.generator import SyntheticGoldGenerator
            return SyntheticGoldGenerator().fetch_bars(symbol=symbol, timeframe=timeframe, data_range=data_range)

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df = df.set_index("time")

        # Broker timezone adjustment to UTC
        if self.broker_utc_offset_hours != 0:
            df.index = df.index - pd.Timedelta(hours=self.broker_utc_offset_hours)

        df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")

        # Rename columns to standard schema
        rename_map = {"tick_volume": "volume"}
        df = df.rename(columns=rename_map)
        df["spread"] = df["spread"].astype(float) * 0.1  # Convert raw points to pips

        df = df[["open", "high", "low", "close", "volume", "spread"]].astype(float)
        df = df.sort_index()
        df = df[~df.index.duplicated(keep="first")]

        log_bus.log("mt5", f"Successfully fetched {len(df)} bars from MT5 for {symbol} {timeframe}", row_count=len(df))
        return df
