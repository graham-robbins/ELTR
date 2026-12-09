"""
Edge-case tests: empty, single-row, missing and extreme inputs, invalid
configuration, input sanitization and the Frozen and Resolution Drift rules.
"""

import numpy as np
import pandas as pd
import pytest

from src.clean.cleaner import DataCleaner, Imputer, PriceValidator, Winsorizer
from src.features.feature_engineering import (
    LifecycleFeatures,
    LiquidityFeatures,
    MicrostructureState,
    ReturnFeatures,
    SpreadFeatures,
    VolatilityFeatures,
)
from src.ingest.kalshi_loader import sanitize_contract_id, sanitize_filename
from src.microstructure.regimes import compute_microstructure_regime
from src.utils.config import CleaningConfig, RollingWindowConfig
from src.utils.time_binning import compute_lifecycle_features
from src.utils.types import ContractTimeseries, MarketDataset


class TestSecurityEdgeCases:
    """Tests for contract ID and filename sanitization."""

    def test_path_traversal_contract_id(self):
        """Test that a contract ID containing a relative path is rejected."""
        with pytest.raises(ValueError, match="Invalid contract ID"):
            sanitize_contract_id("../../../etc/passwd")

    def test_path_traversal_with_backslash(self):
        """Test that a contract ID containing a backslash path is rejected."""
        with pytest.raises(ValueError, match="Invalid contract ID"):
            sanitize_contract_id("..\\..\\etc\\passwd")

    def test_empty_contract_id(self):
        """Test that empty contract ID is rejected."""
        with pytest.raises(ValueError, match="cannot be empty"):
            sanitize_contract_id("")

    def test_valid_contract_id(self):
        """Test that IDs of letters, digits, underscores and hyphens are returned unchanged."""
        assert sanitize_contract_id("VALID_CONTRACT_123") == "VALID_CONTRACT_123"
        assert sanitize_contract_id("test-contract") == "test-contract"

    def test_path_traversal_filename(self):
        """Test that a filename containing a relative path is rejected."""
        with pytest.raises(ValueError):
            sanitize_filename("../../malicious.csv")

    def test_empty_filename(self):
        """Test that empty filename is rejected."""
        with pytest.raises(ValueError, match="cannot be empty"):
            sanitize_filename("")


class TestEmptyDataFrames:
    """Tests for empty DataFrame handling."""

    def test_return_features_empty_df(self, empty_df):
        """Test ReturnFeatures on empty DataFrame."""
        extractor = ReturnFeatures()
        result = extractor.extract(empty_df)
        assert len(result) == 0

    def test_volatility_features_empty_df(self, empty_df):
        """Test VolatilityFeatures on empty DataFrame."""
        extractor = VolatilityFeatures()
        result = extractor.extract(empty_df)
        assert len(result) == 0

    def test_spread_features_empty_df(self, empty_df):
        """Test SpreadFeatures on empty DataFrame."""
        extractor = SpreadFeatures()
        result = extractor.extract(empty_df)
        assert len(result) == 0

    def test_cleaner_empty_dataset(self, config):
        """Test that cleaning an empty dataset returns no contracts and no stats."""
        dataset = MarketDataset()
        cleaner = DataCleaner(config)
        cleaned, stats = cleaner.clean_dataset(dataset)
        assert len(cleaned) == 0
        assert len(stats) == 0


class TestSingleRowDataFrames:
    """Tests for single-row DataFrame handling."""

    def test_return_features_single_row(self, single_row_df):
        """Test that a single row is kept with a NaN return."""
        extractor = ReturnFeatures()
        result = extractor.extract(single_row_df)
        assert len(result) == 1
        assert pd.isna(result["pct_return"].iloc[0])

    def test_volatility_features_single_row(self, single_row_df):
        """Test VolatilityFeatures on single-row DataFrame."""
        single_row_df["pct_return"] = np.nan
        extractor = VolatilityFeatures()
        result = extractor.extract(single_row_df)
        assert len(result) == 1

    def test_spread_features_single_row(self, single_row_df):
        """Test SpreadFeatures on single-row DataFrame."""
        extractor = SpreadFeatures()
        result = extractor.extract(single_row_df)
        assert len(result) == 1
        assert "spread" in result.columns


class TestNaNHandling:
    """Tests for NaN value handling."""

    def test_imputer_all_nan_column(self):
        """Test that an all-NaN column stays NaN, having no value to carry forward."""
        df = pd.DataFrame(
            {
                "price": [np.nan, np.nan, np.nan],
            }
        )
        imputer = Imputer()
        result = imputer.impute(df, columns=["price"])
        assert result["price"].isna().all()

    def test_winsorizer_all_nan_column(self):
        """Test that winsorizing an all-NaN column modifies nothing."""
        df = pd.DataFrame(
            {
                "returns": [np.nan, np.nan, np.nan],
            }
        )
        winsorizer = Winsorizer()
        result, n_modified = winsorizer.winsorize(df, columns=["returns"])
        assert n_modified == 0

    def test_price_validator_all_nan(self):
        """Test that all-NaN prices pass validation, since NaNs are not range violations."""
        df = pd.DataFrame(
            {
                "price_c": [np.nan, np.nan, np.nan],
            }
        )
        validator = PriceValidator()
        result = validator.validate(df)
        assert result.is_valid


class TestExtremeValues:
    """Tests for extreme value handling."""

    def test_price_at_boundaries(self, config):
        """Test that prices of 0 and 100 are clipped to [min_price, max_price]."""
        df = pd.DataFrame(
            {
                "price_c": [0.0, 100.0, 50.0],
                "volume": [100, 100, 100],
                "yes_bid_c": [0.0, 99.0, 49.0],
                "yes_ask_c": [1.0, 100.0, 51.0],
            },
            index=pd.date_range("2024-01-01", periods=3, freq="min", tz="UTC"),
        )

        contract = ContractTimeseries(
            contract_id="BOUNDARY",
            category="Sports",
            data=df,
        )

        cleaner = DataCleaner(config)
        cleaned, stats = cleaner.clean_contract(contract)

        assert cleaned.data["price_c"].min() >= config.cleaning.min_price
        assert cleaned.data["price_c"].max() <= config.cleaning.max_price

    def test_zero_volume(self, config):
        """Test that volume_surge is never infinite when the rolling mean volume is zero."""
        df = pd.DataFrame(
            {
                "price_c": [50.0, 51.0, 52.0],
                "volume": [0, 0, 100],
                "yes_bid_c": [49.0, 50.0, 51.0],
                "yes_ask_c": [51.0, 52.0, 53.0],
            },
            index=pd.date_range("2024-01-01", periods=3, freq="min", tz="UTC"),
        )

        extractor = LiquidityFeatures()
        result = extractor.extract(df)

        assert "volume_surge" in result.columns
        assert not np.isinf(result["volume_surge"]).any()

    def test_very_large_values(self):
        """Test that a volume of 1e12 gives finite volume_ma and volume_zscore."""
        df = pd.DataFrame(
            {
                "price_c": [50.0, 50.0, 50.0],
                "volume": [1, 1e12, 1],
            },
            index=pd.date_range("2024-01-01", periods=3, freq="min", tz="UTC"),
        )

        extractor = LiquidityFeatures()
        result = extractor.extract(df)

        assert not np.isinf(result["volume_ma"]).any()
        assert not np.isinf(result["volume_zscore"]).any()


class TestConfigValidation:
    """Tests for configuration validation."""

    def test_negative_min_observations(self):
        """Test that negative min_observations is rejected."""
        with pytest.raises(ValueError, match="must be non-negative"):
            CleaningConfig(min_observations=-1)

    def test_invalid_winsorize_limits(self):
        """Test that invalid winsorize limits are rejected."""
        with pytest.raises(ValueError, match="must be between 0 and 0.5"):
            CleaningConfig(winsorize_limits=(0.6, 0.1))

    def test_invalid_price_range(self):
        """Test that min_price > max_price is rejected."""
        with pytest.raises(ValueError, match="must be greater than"):
            CleaningConfig(min_price=100, max_price=0)

    def test_invalid_window_order(self):
        """Test that windows violating short <= medium <= long are rejected."""
        with pytest.raises(ValueError, match="must satisfy short <= medium <= long"):
            RollingWindowConfig(short=20, medium=10, long=60)

    def test_negative_window(self):
        """Test that negative window sizes are rejected."""
        with pytest.raises(ValueError, match="must be positive"):
            RollingWindowConfig(short=-5)


class TestMissingColumns:
    """Tests for handling DataFrames with missing expected columns."""

    def test_return_features_missing_price(self):
        """Test that no returns are computed without the bid and ask that define the midprice."""
        df = pd.DataFrame(
            {
                "volume": [100, 200, 300],
            },
            index=pd.date_range("2024-01-01", periods=3, freq="min", tz="UTC"),
        )

        extractor = ReturnFeatures()
        result = extractor.extract(df)
        assert "pct_return" not in result.columns or result["pct_return"].isna().all()

    def test_spread_features_missing_bid_ask(self):
        """Test that SpreadFeatures keeps every row when bid and ask columns are missing."""
        df = pd.DataFrame(
            {
                "price_c": [50.0, 51.0, 52.0],
            },
            index=pd.date_range("2024-01-01", periods=3, freq="min", tz="UTC"),
        )

        extractor = SpreadFeatures()
        result = extractor.extract(df)
        assert len(result) == 3


class TestDataTypeEdgeCases:
    """Tests for data type edge cases."""

    def test_integer_prices(self):
        """Test that SpreadFeatures computes a spread from integer prices."""
        df = pd.DataFrame(
            {
                "price_c": [50, 51, 52],
                "yes_bid_c": [49, 50, 51],
                "yes_ask_c": [51, 52, 53],
            },
            index=pd.date_range("2024-01-01", periods=3, freq="min", tz="UTC"),
        )

        extractor = SpreadFeatures()
        result = extractor.extract(df)

        assert "spread" in result.columns
        assert not result["spread"].isna().all()

    def test_non_datetime_index(self, config):
        """Test that DataCleaner.validate reports an integer index as not a DatetimeIndex."""
        df = pd.DataFrame(
            {
                "price_c": [50.0, 51.0, 52.0],
            }
        )

        ContractTimeseries(
            contract_id="BAD_INDEX",
            category="Sports",
            data=df,
        )

        cleaner = DataCleaner(config)
        result = cleaner.validate(df)

        assert not result.is_valid
        assert any("DatetimeIndex" in e for e in result.errors)


class TestMarketDatasetEdgeCases:
    """Tests for MarketDataset edge cases."""

    def test_filter_nonexistent_category(self, sample_dataset):
        """Test that filtering by an absent category returns an empty dataset."""
        filtered = sample_dataset.filter_by_category("NonExistent")
        assert len(filtered) == 0

    def test_remove_nonexistent_contract(self, sample_dataset):
        """Test that removing an unknown contract ID neither raises nor empties the dataset."""
        sample_dataset.remove("NONEXISTENT_ID")
        assert len(sample_dataset) > 0

    def test_to_panel_empty_dataset(self):
        """Test that an empty dataset gives an empty panel."""
        dataset = MarketDataset()
        panel = dataset.to_panel()
        assert len(panel) == 0


class TestPostResolutionFiltering:
    """Tests for dropping observations after an explicit settlement_time."""

    def test_exclude_post_resolution_enabled(self):
        """Test that rows after settlement_time are dropped when exclusion is on."""
        df = pd.DataFrame(
            {
                "price_c": [50.0] * 10,
                "volume": [100] * 10,
            },
            index=pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC"),
        )

        # Settlement at hour 5, so hours 6 to 9 are post-resolution.
        settlement_time = df.index[5]

        result = compute_lifecycle_features(
            df,
            settlement_time=settlement_time,
            exclude_post_resolution=True,
        )

        assert len(result) <= 6
        assert (result["tts_hours"] >= 0).all()

    def test_exclude_post_resolution_disabled(self):
        """Test that rows after settlement_time are kept when exclusion is off."""
        df = pd.DataFrame(
            {
                "price_c": [50.0] * 10,
                "volume": [100] * 10,
            },
            index=pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC"),
        )

        settlement_time = df.index[5]

        result = compute_lifecycle_features(
            df,
            settlement_time=settlement_time,
            exclude_post_resolution=False,
        )

        assert len(result) == 10
        assert (result["tts_hours"] < 0).any()

    def test_no_filtering_when_all_pre_resolution(self):
        """Test that no rows are dropped when settlement defaults to the last observation."""
        df = pd.DataFrame(
            {
                "price_c": [50.0] * 10,
                "volume": [100] * 10,
            },
            index=pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC"),
        )

        result = compute_lifecycle_features(df)

        assert len(result) == 10
        assert (result["tts_hours"] >= 0).all()

    def test_lifecycle_features_empty_after_filtering(self):
        """Test that a settlement_time before every observation leaves no rows."""
        df = pd.DataFrame(
            {
                "price_c": [50.0] * 5,
                "volume": [100] * 5,
            },
            index=pd.date_range("2024-01-01 10:00", periods=5, freq="h", tz="UTC"),
        )

        settlement_time = pd.Timestamp("2024-01-01 05:00", tz="UTC")

        result = compute_lifecycle_features(
            df,
            settlement_time=settlement_time,
            exclude_post_resolution=True,
        )

        assert len(result) == 0


class TestFrozenAndResolutionDrift:
    """
    Frozen depends on volume alone (Eq. 8); Resolution Drift (Eq. 13) uses
    per-contract quantiles over traded minutes.
    """

    @pytest.mark.parametrize(
        "volume,expected",
        [
            (0, MicrostructureState.FROZEN),
            (100, MicrostructureState.BASELINE),
        ],
    )
    def test_frozen_depends_on_volume_not_returns(self, volume, expected):
        """With zero returns, a minute is Frozen if its volume is zero and Baseline otherwise."""
        df = pd.DataFrame(
            {
                "volume": [volume] * 5,
                "pct_return": [0.0] * 5,
                "spread_pct": [0.02] * 5,
            },
            index=pd.date_range("2024-01-01", periods=5, freq="min", tz="UTC"),
        )

        result = compute_microstructure_regime(df)

        assert (result["microstructure_state"] == expected.value).all()

    def test_quiet_late_trading_is_resolution_drift(self):
        """Quiet traded minutes are Resolution Drift above lifecycle_ratio 0.90, Baseline below."""
        n = 100
        df = pd.DataFrame(
            {
                "volume": [10] * n,
                "pct_return": [0.0] * n,
                "spread_pct": [0.02] * n,
                "lifecycle_ratio": np.linspace(0, 1, n),
            },
            index=pd.date_range("2024-01-01", periods=n, freq="min", tz="UTC"),
        )

        result = compute_microstructure_regime(df)

        late = df["lifecycle_ratio"] > 0.90
        states = result["microstructure_state"]
        assert (states[late] == MicrostructureState.RESOLUTION_DRIFT.value).all()
        assert (states[~late] == MicrostructureState.BASELINE.value).all()


class TestMicrostructureRegimeEdgeCases:
    """Edge case tests for microstructure regime classification."""

    def test_regime_empty_dataframe(self, empty_df):
        """Test regime classification on empty DataFrame."""
        result = compute_microstructure_regime(empty_df)
        assert len(result) == 0

    def test_regime_single_row(self, single_row_df):
        """Test regime classification on single-row DataFrame."""
        single_row_df["pct_return"] = np.nan
        single_row_df["spread_pct"] = 0.02

        result = compute_microstructure_regime(single_row_df)

        assert len(result) == 1
        assert "microstructure_state" in result.columns

    def test_regime_all_nan_returns(self):
        """Test regime classification when all returns are NaN."""
        df = pd.DataFrame(
            {
                "price_c": [50.0] * 5,
                "volume": [100] * 5,
                "pct_return": [np.nan] * 5,
                "spread_pct": [0.02] * 5,
            },
            index=pd.date_range("2024-01-01", periods=5, freq="min", tz="UTC"),
        )

        result = compute_microstructure_regime(df)

        assert len(result) == 5
        assert "microstructure_state" in result.columns


class TestLifecycleEdgeCases:
    """Edge case tests for lifecycle feature computation."""

    def test_lifecycle_empty_dataframe(self, empty_df):
        """Test lifecycle computation on empty DataFrame."""
        result = compute_lifecycle_features(empty_df)
        assert len(result) == 0

    def test_lifecycle_single_row(self, single_row_df):
        """Test lifecycle computation on single-row DataFrame."""
        result = compute_lifecycle_features(single_row_df)

        assert len(result) == 1
        assert "lifecycle_ratio" in result.columns

    def test_lifecycle_features_extractor_empty_df(self, empty_df):
        """Test LifecycleFeatures extractor on empty DataFrame."""
        extractor = LifecycleFeatures()
        result = extractor.extract(empty_df)
        assert len(result) == 0

    def test_lifecycle_features_extractor_single_row(self, single_row_df):
        """Test LifecycleFeatures extractor on single-row DataFrame."""
        extractor = LifecycleFeatures()
        result = extractor.extract(single_row_df)
        assert len(result) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
