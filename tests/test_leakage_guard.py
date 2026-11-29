"""
Explicit Leakage Guard Unit Tests.
Verifies:
1. Negative shifts are caught and rejected
2. Temporal invariance: feature calculation at bar t is invariant to future bars t+1..t+k
3. Detection of future lookahead violations
"""

import numpy as np
import pandas as pd
import pytest

from core.data.generator import SyntheticGoldGenerator
from core.features.builtins import calc_ema, calc_rsi
from core.features.leakage import LeakageGuard, LeakageViolationError


@pytest.fixture
def sample_data():
    return SyntheticGoldGenerator(seed=999).fetch_bars(symbol="XAUUSD", timeframe="M15")


def test_leakage_guard_temporal_invariance_clean(sample_data):
    # Legitimate causal indicator: RSI
    def legitimate_rsi(df, period=14):
        return calc_rsi(df, period=period)

    # Must pass without error
    passed = LeakageGuard.verify_temporal_invariance(
        feature_func=legitimate_rsi,
        df=sample_data,
        params={"period": 14},
        test_bar_index=100,
    )
    assert passed is True


def test_leakage_guard_temporal_invariance_violation(sample_data):
    # Illegitimate forward-looking feature (uses future close)
    def leaking_feature(df):
        # Centers future moving average or negative shift
        return pd.DataFrame({"leaked": df["close"].shift(-2)}, index=df.index)

    with pytest.raises(LeakageViolationError):
        LeakageGuard.verify_temporal_invariance(
            feature_func=leaking_feature,
            df=sample_data,
            test_bar_index=100,
        )


def test_leakage_guard_code_audit():
    # Detect negative shift in snippet
    clean_code = "def feature(df):\n    return df['close'].shift(2)\n"
    LeakageGuard.check_negative_shifts_in_code(clean_code)  # Should not raise

    dirty_code = "def feature(df):\n    return df['close'].shift(-1)\n"
    with pytest.raises(LeakageViolationError):
        LeakageGuard.check_negative_shifts_in_code(dirty_code)
