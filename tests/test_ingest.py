"""
Unit tests for src.ingest and the MarketDataset container.
"""

import pandas as pd
import pytest

from src.ingest.kalshi_loader import (
    ContractLoader,
    KalshiDataLoader,
    TimestampParser,
)
from src.utils.config import load_config
from src.utils.types import DataFrequency, MarketDataset


class TestTimestampParser:
    """Tests for TimestampParser class."""

    def test_parse_utc_timestamps(self):
        """Test that UTC timestamp strings parse to timezone-aware timestamps."""
        parser = TimestampParser()
        series = pd.Series(
            [
                "2024-01-01 12:00:00+00:00",
                "2024-01-02 12:00:00+00:00",
            ]
        )
        result = parser.parse(series)

        assert len(result) == 2
        assert result[0].tzinfo is not None

    def test_parse_handles_invalid(self):
        """Test that unparseable and missing timestamps become NaT."""
        parser = TimestampParser()
        series = pd.Series(["invalid", "2024-01-01 12:00:00+00:00", None])
        result = parser.parse(series)

        assert pd.isna(result[0])
        assert not pd.isna(result[1])
        assert pd.isna(result[2])


class TestContractLoader:
    """Tests for ContractLoader class."""

    def test_detect_frequency_minute(self):
        """Test that one-minute spacing is detected as MINUTE."""
        config = load_config()
        parser = TimestampParser()
        loader = ContractLoader(config, parser)

        df = pd.DataFrame(
            {
                "price_c": [50.0, 51.0, 52.0],
            },
            index=pd.date_range("2024-01-01", periods=3, freq="min", tz="UTC"),
        )

        freq = loader._detect_frequency(df)
        assert freq == DataFrequency.MINUTE

    def test_detect_frequency_daily(self):
        """Test that one-day spacing is detected as DAY."""
        config = load_config()
        parser = TimestampParser()
        loader = ContractLoader(config, parser)

        df = pd.DataFrame(
            {
                "price_c": [50.0, 51.0, 52.0],
            },
            index=pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC"),
        )

        freq = loader._detect_frequency(df)
        assert freq == DataFrequency.DAY


class TestKalshiDataLoader:
    """Tests for KalshiDataLoader."""

    def test_loader_initialization(self):
        """Test that the loader holds its config, schema validator and timestamp parser."""
        config = load_config()
        loader = KalshiDataLoader(config)

        assert loader.config is not None
        assert loader.validator is not None
        assert loader.timestamp_parser is not None


class TestMarketDataset:
    """Tests for MarketDataset container."""

    def test_empty_dataset(self):
        """Test that an empty dataset has no contracts, categories or IDs."""
        dataset = MarketDataset()

        assert len(dataset) == 0
        assert dataset.categories == []
        assert dataset.contract_ids == []

    def test_filter_by_category(self):
        """Test that filter_by_category keeps only the contracts in that category."""
        from src.utils.types import ContractTimeseries

        dataset = MarketDataset()

        ts1 = ContractTimeseries(
            contract_id="TEST1",
            category="Sports",
            data=pd.DataFrame({"price_c": [50.0]}),
        )
        ts2 = ContractTimeseries(
            contract_id="TEST2",
            category="Politics",
            data=pd.DataFrame({"price_c": [60.0]}),
        )

        dataset.add(ts1)
        dataset.add(ts2)

        sports = dataset.filter_by_category("Sports")
        assert len(sports) == 1
        assert "TEST1" in sports.contract_ids


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
