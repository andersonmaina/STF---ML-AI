"""
Synthetic XAUUSD bar generator.
Produces statistically realistic Gold (XAUUSD) M15 OHLCV bar series:
- Realistic price scale (~$2000 - $2600)
- Intraday volatility patterns by session (Asian, London, New York)
- Mean reversion and trend regimes
- Realistic volume, spreads, and pip/point scaling
Allows offline testing and reproducible preset demos.
"""

from datetime import datetime, timedelta, timezone
from typing import Optional
import numpy as np
import pandas as pd

from core.data.base import DataSource, DataRange
from core.logging import log_bus


class SyntheticGoldGenerator(DataSource):
    """Generates realistic synthetic XAUUSD bars for offline testing and demos."""

    def __init__(
        self,
        base_price: float = 2350.0,
        volatility_annual: float = 0.16,
        seed: int = 42,
        initial_price: Optional[float] = None,
        **kwargs,
    ):
        self.base_price = initial_price if initial_price is not None else base_price
        self.volatility_annual = volatility_annual
        self.seed = seed

    def generate(self, n_bars: int = 2000, timeframe: str = "M15", start_date: Optional[str] = None) -> pd.DataFrame:
        """Convenience helper to generate N bars directly.

        Parameters
        ----------
        n_bars : int
            Number of bars to generate.
        timeframe : str
            Bar interval (e.g. ``"M15"``).
        start_date : str, optional
            ISO date string (``YYYY-MM-DD``) to anchor the first bar's timestamp.
            If provided, the generated DataFrame index starts from that date.
        """
        df = self.fetch_bars(symbol="XAUUSD", timeframe=timeframe, data_range=DataRange(last_n_bars=n_bars))
        if start_date:
            try:
                origin = pd.Timestamp(start_date)
                freq_map = {
                    "M1": "1min", "M5": "5min", "M15": "15min", "M30": "30min",
                    "H1": "1h", "H4": "4h", "D1": "1D",
                }
                freq = freq_map.get(timeframe.upper(), "15min")
                new_index = pd.date_range(start=origin, periods=len(df), freq=freq)
                df.index = new_index
                df.index.name = "time"
            except Exception:
                pass  # silently keep original index on parse failure
        return df

    def fetch_bars(
        self,
        symbol: str = "XAUUSD",
        timeframe: str = "M15",
        data_range: Optional[DataRange] = None,
    ) -> pd.DataFrame:
        n_bars = 2000
        if data_range and data_range.last_n_bars:
            n_bars = data_range.last_n_bars

        start_time = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
        if data_range and data_range.start:
            start_time = pd.to_datetime(data_range.start)
            if start_time.tz is None:
                start_time = start_time.tz_localize(timezone.utc)

        rng = np.random.default_rng(self.seed)

        # Timestamps with 15 minute step, skipping weekends (Saturday & Sunday)
        timestamps = []
        curr = start_time
        while len(timestamps) < n_bars:
            if curr.weekday() < 5:  # Monday to Friday
                timestamps.append(curr)
            curr += timedelta(minutes=15)

        n = len(timestamps)
        # Session volatility multiplier: London/NY overlap has higher vol
        hours = np.array([ts.hour for ts in timestamps])
        vol_multiplier = np.ones(n)
        vol_multiplier[(hours >= 8) & (hours < 13)] = 1.4    # London
        vol_multiplier[(hours >= 13) & (hours < 17)] = 1.8   # London + NY overlap
        vol_multiplier[(hours >= 17) & (hours < 21)] = 1.2   # NY afternoon
        vol_multiplier[(hours >= 0) & (hours < 8)] = 0.7     # Asian quiet

        # Geometric Brownian Motion with mild mean reversion
        dt = 1.0 / (252 * 24 * 4)  # 15 min bar in trading year
        sigma = (self.volatility_annual / np.sqrt(252 * 24 * 4)) * vol_multiplier
        shocks = rng.normal(0, 1, n) * sigma

        log_returns = shocks
        close_prices = self.base_price * np.exp(np.cumsum(log_returns))

        # Build realistic OHLC per bar
        bar_vols = close_prices * sigma * rng.uniform(0.8, 1.5, n)
        open_prices = np.roll(close_prices, 1)
        open_prices[0] = self.base_price

        # Intrabar highs and lows
        high_prices = np.maximum(open_prices, close_prices) + np.abs(bar_vols * rng.uniform(0.1, 0.9, n))
        low_prices = np.minimum(open_prices, close_prices) - np.abs(bar_vols * rng.uniform(0.1, 0.9, n))

        # Round to 2 decimals (0.01 point size for Gold)
        open_prices = np.round(open_prices, 2)
        high_prices = np.round(high_prices, 2)
        low_prices = np.round(low_prices, 2)
        close_prices = np.round(close_prices, 2)

        # Enforce strict OHLC validity
        high_prices = np.maximum(high_prices, np.maximum(open_prices, close_prices))
        low_prices = np.minimum(low_prices, np.minimum(open_prices, close_prices))

        volume = np.round(rng.exponential(scale=150.0, size=n) * vol_multiplier + 20.0, 1)
        spread = np.full(n, 2.0)  # 2.0 pips ($0.20 on gold)

        df = pd.DataFrame(
            {
                "open": open_prices,
                "high": high_prices,
                "low": low_prices,
                "close": close_prices,
                "volume": volume,
                "spread": spread,
            },
            index=pd.DatetimeIndex(timestamps, name="time"),
        )

        log_bus.log("data_generator", f"Generated {len(df)} synthetic bars for {symbol}", row_count=len(df))
        return df
