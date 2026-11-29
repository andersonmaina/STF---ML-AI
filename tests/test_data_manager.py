"""
Unit tests for Data Manager: Storage, LRU Cache, and Validator.
"""

from datetime import datetime, timedelta, timezone
import os
import shutil
import tempfile
import numpy as np
import pandas as pd
import pytest

from core.data.cache import DataFrameCache
from core.data.generator import SyntheticGoldGenerator
from core.data.storage import DataStorage
from core.data.validator import DataValidator


@pytest.fixture
def sample_bars():
    gen = SyntheticGoldGenerator(seed=123)
    return gen.fetch_bars(symbol="XAUUSD", timeframe="M15")


def test_lru_cache():
    cache = DataFrameCache(max_items=2)
    df1 = pd.DataFrame({"close": [1, 2, 3]})
    df2 = pd.DataFrame({"close": [4, 5, 6]})
    df3 = pd.DataFrame({"close": [7, 8, 9]})

    cache.put("K1", df1)
    cache.put("K2", df2)
    assert cache.get("K1") is not None
    assert cache.get("K2") is not None

    # Adding 3rd item should evict oldest (K1 was accessed so K2 is oldest or K1 was accessed making K2 LRU)
    cache.put("K3", df3)
    stats = cache.get_stats()
    assert stats.current_size <= 2
    assert cache.get("K3") is not None


def test_data_storage_save_load(sample_bars):
    temp_dir = tempfile.mkdtemp()
    try:
        storage = DataStorage(base_dir=temp_dir)
        entry = storage.save_dataset(sample_bars, "XAUUSD", "M15")
        assert entry.symbol == "XAUUSD"
        assert entry.rows == len(sample_bars)
        assert os.path.exists(entry.file_path)

        # Load back
        loaded_df = storage.load_dataset("XAUUSD", "M15")
        assert loaded_df is not None
        assert len(loaded_df) == len(sample_bars)
        assert list(loaded_df.columns) == list(sample_bars.columns)

        # List catalog
        catalog = storage.list_datasets()
        assert len(catalog) == 1
        assert catalog[0].dataset_id == entry.dataset_id
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_data_validator_integrity(sample_bars):
    # Clean data should pass
    res_clean = DataValidator.validate(sample_bars, timeframe="M15")
    assert res_clean.is_valid is True

    # Bad bars: High < Low
    bad_df = sample_bars.copy()
    bad_df.iloc[10, bad_df.columns.get_loc("high")] = bad_df.iloc[10, bad_df.columns.get_loc("low")] - 5.0
    res_bad = DataValidator.validate(bad_df, timeframe="M15")
    assert res_bad.is_valid is False
    assert any(i.issue_type == "bad_bar" for i in res_bad.issues)
