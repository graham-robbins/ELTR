"""
Unit tests for src.clean: imputation and DataCleaner.
"""

import numpy as np
import pandas as pd
import pytest

from src.clean.cleaner import (
    DataCleaner,
    ImputationMethod,
    Imputer,
)
from src.utils.config import load_config
from src.utils.types import ContractTimeseries, MarketDataset


class TestImputer:
    """Tests for Imputer class."""

    def test_forward_fill(self):
        """Test forward fill imputation."""
        imputer = Imputer(method=ImputationMethod.FORWARD_FILL)
        df = pd.DataFrame(
            {
                "price": [50.0, np.nan, np.nan, 55.0],
            }
        )

        result = imputer.impute(df, columns=["price"])

        assert result["price"].isna().sum() == 0
        assert result["price"].iloc[1] == 50.0
        assert result["price"].iloc[2] == 50.0

    def test_linear_interpolation(self):
        """Test linear interpolation."""
        imputer = Imputer(method=ImputationMethod.LINEAR)
        df = pd.DataFrame(
            {
                "price": [50.0, np.nan, 60.0],
            }
        )

        result = imputer.impute(df, columns=["price"])

        assert result["price"].iloc[1] == 55.0

    def test_bid_ask_imputation(self):
        """Test that impute_bid_ask forward-fills missing bids and asks."""
        imputer = Imputer()
        df = pd.DataFrame(
            {
                "yes_bid_c": [49.0, np.nan, 51.0],
                "yes_ask_c": [51.0, np.nan, 53.0],
            }
        )

        result = imputer.impute_bid_ask(df)

        assert result["yes_bid_c"].iloc[1] == 49.0
        assert result["yes_ask_c"].iloc[1] == 51.0


class TestDataCleaner:
    """Tests for DataCleaner class."""

    def test_clean_contract(self):
        """Test that clean_contract keeps the contract and records its original row count."""
        config = load_config()
        cleaner = DataCleaner(config)

        df = pd.DataFrame(
            {
                "price_c": [50.0, np.nan, 52.0, 53.0, 54.0],
                "volume": [100, 150, 200, 250, 300],
                "yes_bid_c": [49.0, 49.0, 51.0, 52.0, 53.0],
                "yes_ask_c": [51.0, 51.0, 53.0, 54.0, 55.0],
            },
            index=pd.date_range("2024-01-01", periods=5, freq="min", tz="UTC"),
        )

        contract = ContractTimeseries(
            contract_id="TEST",
            category="Sports",
            data=df,
        )

        cleaned, stats = cleaner.clean_contract(contract)

        assert cleaned.n_observations > 0
        assert stats.original_rows == 5
        assert stats.nulls_imputed >= 0

    def test_clean_removes_insufficient_obs(self):
        """Test that clean_dataset drops contracts with fewer than min_observations rows."""
        config = load_config()
        config.cleaning.min_observations = 100
        cleaner = DataCleaner(config)

        df = pd.DataFrame(
            {
                "price_c": [50.0, 51.0, 52.0],
            },
            index=pd.date_range("2024-01-01", periods=3, freq="min", tz="UTC"),
        )

        contract = ContractTimeseries(
            contract_id="TEST",
            category="Sports",
            data=df,
        )

        dataset = MarketDataset()
        dataset.add(contract)

        cleaned, stats = cleaner.clean_dataset(dataset)

        assert len(cleaned) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
