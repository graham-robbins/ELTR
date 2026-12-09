"""
Shared pytest fixtures.
"""

import numpy as np
import pandas as pd
import pytest

from src.utils.config import ELTRConfig, load_config
from src.utils.types import ContractTimeseries, MarketDataset


@pytest.fixture
def config() -> ELTRConfig:
    """Configuration loaded from config/default.yaml."""
    return load_config()


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """100 one-minute bars of a seeded random walk with OHLC prices, volume and quotes."""
    np.random.seed(42)
    n_rows = 100
    prices = 50 + np.cumsum(np.random.normal(0, 1, n_rows))
    prices = np.clip(prices, 1, 99)

    return pd.DataFrame(
        {
            "price_c": prices,
            "price_o": prices - np.random.uniform(0, 1, n_rows),
            "price_h": prices + np.random.uniform(0, 2, n_rows),
            "price_l": prices - np.random.uniform(0, 2, n_rows),
            "volume": np.random.randint(10, 1000, n_rows),
            "trade_count": np.random.randint(1, 50, n_rows),
            "yes_bid_c": prices - np.random.uniform(0.5, 2, n_rows),
            "yes_ask_c": prices + np.random.uniform(0.5, 2, n_rows),
            "yes_bid_h": prices - np.random.uniform(0, 1, n_rows),
            "yes_bid_l": prices - np.random.uniform(1, 3, n_rows),
            "yes_ask_h": prices + np.random.uniform(1, 3, n_rows),
            "yes_ask_l": prices + np.random.uniform(0, 1, n_rows),
        },
        index=pd.date_range("2024-01-01", periods=n_rows, freq="min", tz="UTC"),
    )


@pytest.fixture
def sample_contract(sample_df) -> ContractTimeseries:
    """A Sports contract holding sample_df."""
    return ContractTimeseries(
        contract_id="TEST_CONTRACT",
        category="Sports",
        data=sample_df,
    )


@pytest.fixture
def sample_dataset(sample_df) -> MarketDataset:
    """Sports, Politics and Economics contracts built from sample_df with perturbed prices."""
    dataset = MarketDataset()

    for i, category in enumerate(["Sports", "Politics", "Economics"]):
        np.random.seed(42 + i)
        df = sample_df.copy()
        df["price_c"] = df["price_c"] + np.random.normal(0, 2, len(df))
        df["volume"] = (df["volume"] * (1 + 0.1 * i)).astype(int)

        contract = ContractTimeseries(
            contract_id=f"TEST_{category.upper()}_{i}",
            category=category,
            data=df,
        )
        dataset.add(contract)

    return dataset


@pytest.fixture
def empty_df() -> pd.DataFrame:
    """An empty frame with price, volume and quote columns and a UTC DatetimeIndex."""
    return pd.DataFrame(
        columns=["price_c", "volume", "yes_bid_c", "yes_ask_c"],
        index=pd.DatetimeIndex([], tz="UTC"),
    )


@pytest.fixture
def single_row_df() -> pd.DataFrame:
    """A single one-minute bar with price, volume and quotes."""
    return pd.DataFrame(
        {
            "price_c": [50.0],
            "volume": [100],
            "yes_bid_c": [49.0],
            "yes_ask_c": [51.0],
        },
        index=pd.date_range("2024-01-01", periods=1, freq="min", tz="UTC"),
    )


@pytest.fixture
def df_with_nans() -> pd.DataFrame:
    """50 one-minute bars with NaN runs in price_c and volume and one NaN bid."""
    np.random.seed(42)
    n_rows = 50
    prices = 50 + np.cumsum(np.random.normal(0, 1, n_rows))

    df = pd.DataFrame(
        {
            "price_c": prices,
            "volume": np.random.randint(10, 1000, n_rows).astype(float),
            "yes_bid_c": prices - 1,
            "yes_ask_c": prices + 1,
        },
        index=pd.date_range("2024-01-01", periods=n_rows, freq="min", tz="UTC"),
    )

    df.loc[df.index[10:15], "price_c"] = np.nan
    df.loc[df.index[20:25], "volume"] = np.nan
    df.loc[df.index[30], "yes_bid_c"] = np.nan

    return df


@pytest.fixture
def df_with_extreme_values() -> pd.DataFrame:
    """50 one-minute bars whose first rows hold prices of 0 and 100 and volumes of 0 and 1e6."""
    np.random.seed(42)
    n_rows = 50

    df = pd.DataFrame(
        {
            "price_c": [0.0, 100.0, 50.0] + [50.0] * (n_rows - 3),
            "volume": [0, 1000000, 100] + [100] * (n_rows - 3),
            "yes_bid_c": [0.0, 99.0, 49.0] + [49.0] * (n_rows - 3),
            "yes_ask_c": [1.0, 100.0, 51.0] + [51.0] * (n_rows - 3),
        },
        index=pd.date_range("2024-01-01", periods=n_rows, freq="min", tz="UTC"),
    )

    return df
