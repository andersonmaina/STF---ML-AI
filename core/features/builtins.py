"""
Built-in technical and statistical indicators.
Vectorized implementation using pure numpy & pandas:
- SMA / EMA
- RSI
- MACD
- ATR
- Bollinger Bands
- Stochastic Oscillator
- ADX
- Returns & Log Returns
- Rolling Stats (Std, Skew, Z-score)
- Candle Features (body ratio, wick ratios, candle range)
- Time & Session Features (hour, weekday, session indicator)
- Lags
- Distance to Rolling Min/Max & Levels
"""

import numpy as np
import pandas as pd
from typing import List, Optional


def calc_sma(df: pd.DataFrame, period: int = 20, price_col: str = "close") -> pd.DataFrame:
    col_name = f"sma_{period}"
    return pd.DataFrame({col_name: df[price_col].rolling(window=period).mean()}, index=df.index)


def calc_ema(df: pd.DataFrame, period: int = 20, price_col: str = "close") -> pd.DataFrame:
    col_name = f"ema_{period}"
    return pd.DataFrame({col_name: df[price_col].ewm(span=period, adjust=False).mean()}, index=df.index)


def calc_rsi(df: pd.DataFrame, period: int = 14, price_col: str = "close") -> pd.DataFrame:
    delta = df[price_col].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    col_name = f"rsi_{period}"
    return pd.DataFrame({col_name: rsi}, index=df.index)


def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    col_name = f"atr_{period}"
    return pd.DataFrame({col_name: atr}, index=df.index)


def calc_macd(
    df: pd.DataFrame,
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9,
    price_col: str = "close",
) -> pd.DataFrame:
    fast_ema = df[price_col].ewm(span=fast_period, adjust=False).mean()
    slow_ema = df[price_col].ewm(span=slow_period, adjust=False).mean()
    macd_line = fast_ema - slow_ema
    signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
    hist = macd_line - signal_line
    return pd.DataFrame(
        {
            f"macd_{fast_period}_{slow_period}": macd_line,
            f"macd_signal_{signal_period}": signal_line,
            f"macd_hist": hist,
        },
        index=df.index,
    )


def calc_bollinger_bands(
    df: pd.DataFrame,
    period: int = 20,
    num_std: float = 2.0,
    price_col: str = "close",
) -> pd.DataFrame:
    mid = df[price_col].rolling(window=period).mean()
    std = df[price_col].rolling(window=period).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    bandwidth = (upper - lower) / mid.replace(0, np.nan)
    pct_b = (df[price_col] - lower) / (upper - lower).replace(0, np.nan)
    return pd.DataFrame(
        {
            f"bb_upper_{period}": upper,
            f"bb_mid_{period}": mid,
            f"bb_lower_{period}": lower,
            f"bb_bandwidth_{period}": bandwidth,
            f"bb_pct_b_{period}": pct_b,
        },
        index=df.index,
    )


def calc_stochastic(
    df: pd.DataFrame,
    k_period: int = 14,
    d_period: int = 3,
) -> pd.DataFrame:
    low_min = df["low"].rolling(window=k_period).min()
    high_max = df["high"].rolling(window=k_period).max()
    denom = (high_max - low_min).replace(0, np.nan)
    stoch_k = 100 * ((df["close"] - low_min) / denom)
    stoch_d = stoch_k.rolling(window=d_period).mean()
    return pd.DataFrame(
        {
            f"stoch_k_{k_period}": stoch_k,
            f"stoch_d_{d_period}": stoch_d,
        },
        index=df.index,
    )


def calc_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    high = df["high"]
    low = df["low"]
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = df["close"].shift(1)

    up_move = high - prev_high
    down_move = prev_low - low
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    plus_di = 100 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0, np.nan))
    minus_di = 100 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0, np.nan))
    dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    adx = dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    return pd.DataFrame(
        {
            f"adx_{period}": adx,
            f"plus_di_{period}": plus_di,
            f"minus_di_{period}": minus_di,
        },
        index=df.index,
    )


def calc_returns(df: pd.DataFrame, lags: Optional[List[int]] = None, price_col: str = "close") -> pd.DataFrame:
    if lags is None:
        lags = [1, 3, 5]
    res = {}
    for lag in lags:
        res[f"return_lag_{lag}"] = df[price_col].pct_change(lag)
    return pd.DataFrame(res, index=df.index)


def calc_rolling_stats(df: pd.DataFrame, period: int = 20, price_col: str = "close") -> pd.DataFrame:
    series = df[price_col]
    mean = series.rolling(period).mean()
    std = series.rolling(period).std()
    zscore = (series - mean) / std.replace(0, np.nan)
    skew = series.rolling(period).skew()
    return pd.DataFrame(
        {
            f"rolling_std_{period}": std,
            f"rolling_zscore_{period}": zscore,
            f"rolling_skew_{period}": skew,
        },
        index=df.index,
    )


def calc_candle_features(df: pd.DataFrame) -> pd.DataFrame:
    body = (df["close"] - df["open"]).abs()
    total_range = (df["high"] - df["low"]).replace(0, np.nan)
    upper_wick = df["high"] - np.maximum(df["open"], df["close"])
    lower_wick = np.minimum(df["open"], df["close"]) - df["low"]
    body_ratio = body / total_range
    upper_wick_ratio = upper_wick / total_range
    lower_wick_ratio = lower_wick / total_range

    return pd.DataFrame(
        {
            "candle_body_ratio": body_ratio,
            "candle_upper_wick_ratio": upper_wick_ratio,
            "candle_lower_wick_ratio": lower_wick_ratio,
            "candle_range": total_range,
        },
        index=df.index,
    )


def calc_time_features(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        raise ValueError("DataFrame index must be DatetimeIndex for time features")
    hour = idx.hour
    weekday = idx.weekday
    res = {
        "hour_of_day": hour,
        "day_of_week": weekday,
    }
    return pd.DataFrame(res, index=df.index)


def calc_session_tags(
    df: pd.DataFrame,
    asian_utc: tuple = (0, 9),
    london_utc: tuple = (8, 16),
    ny_utc: tuple = (13, 22),
) -> pd.DataFrame:
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        raise ValueError("DataFrame index must be DatetimeIndex for session tags")
    h = idx.hour
    is_asian = ((h >= asian_utc[0]) & (h < asian_utc[1])).astype(int)
    is_london = ((h >= london_utc[0]) & (h < london_utc[1])).astype(int)
    is_ny = ((h >= ny_utc[0]) & (h < ny_utc[1])).astype(int)
    return pd.DataFrame(
        {
            "session_asian": is_asian,
            "session_london": is_london,
            "session_ny": is_ny,
        },
        index=df.index,
    )


def calc_ema_distance_norm(df: pd.DataFrame, period: int = 50, atr_period: int = 14) -> pd.DataFrame:
    ema = df["close"].ewm(span=period, adjust=False).mean()
    atr = calc_atr(df, period=atr_period)[f"atr_{atr_period}"]
    norm_dist = (df["close"] - ema) / atr.replace(0, np.nan)
    return pd.DataFrame({f"ema_dist_norm_{period}": norm_dist}, index=df.index)


def calc_lags(df: pd.DataFrame, columns: List[str], lags: List[int]) -> pd.DataFrame:
    res = {}
    for col in columns:
        if col in df.columns:
            for lag in lags:
                if lag <= 0:
                    raise ValueError(f"Lag must be positive to prevent leakage, got {lag}")
                res[f"{col}_lag_{lag}"] = df[col].shift(lag)
    return pd.DataFrame(res, index=df.index)


def calc_vwap(df: pd.DataFrame, anchor: str = "D", rolling_period: Optional[int] = None) -> pd.DataFrame:
    """
    Volume-Weighted Average Price (VWAP).
    - If anchor == 'D' (default), resets cumulatively at the start of each calendar date.
    - If rolling_period is provided, computes rolling VWAP over N bars.
    Returns:
      - vwap: Volume-weighted average price.
      - vwap_dist: Normalized percentage distance (Close - VWAP) / VWAP.
    """
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"] if "volume" in df.columns else pd.Series(1.0, index=df.index)
    pv = tp * vol

    if rolling_period is not None and rolling_period > 0:
        cum_pv = pv.rolling(window=int(rolling_period)).sum()
        cum_vol = vol.rolling(window=int(rolling_period)).sum()
    elif isinstance(df.index, pd.DatetimeIndex) and anchor == "D":
        dates = df.index.date
        cum_pv = pv.groupby(dates).cumsum()
        cum_vol = vol.groupby(dates).cumsum()
    else:
        cum_pv = pv.cumsum()
        cum_vol = vol.cumsum()

    vwap = cum_pv / np.maximum(cum_vol, 1e-9)
    dist_pct = (df["close"] - vwap) / np.maximum(vwap, 1e-9)

    col_prefix = f"vwap_r{rolling_period}" if rolling_period else "vwap"
    return pd.DataFrame(
        {
            col_prefix: vwap,
            f"{col_prefix}_dist": dist_pct,
        },
        index=df.index,
    )
