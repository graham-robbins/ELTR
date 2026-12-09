"""
Integration tests: cleaning, feature engineering and microstructure analysis
run in sequence on synthetic contracts.
"""

import numpy as np
import pandas as pd
import pytest

from src.clean.cleaner import DataCleaner
from src.features.feature_engineering import FeatureEngineer
from src.microstructure.analysis import MicrostructureAnalyzer
from src.utils.types import ContractTimeseries


class TestFullPipeline:
    """Integration tests for the complete pipeline."""

    def test_pipeline_single_contract(self, sample_contract, config):
        """Test that one contract yields features and finite spread and volume metrics."""
        cleaner = DataCleaner(config)
        cleaned_contract, clean_stats = cleaner.clean_contract(sample_contract)

        assert cleaned_contract.n_observations > 0
        assert clean_stats.original_rows == sample_contract.n_observations

        engineer = FeatureEngineer(config)
        featured_contract = engineer.engineer_features(cleaned_contract)

        assert "pct_return" in featured_contract.data.columns
        assert "volatility_short" in featured_contract.data.columns
        assert "spread" in featured_contract.data.columns

        analyzer = MicrostructureAnalyzer(config, n_jobs=1)
        metrics = analyzer.analyze_contract(featured_contract)

        assert metrics.contract_id == sample_contract.contract_id
        assert not np.isnan(metrics.avg_spread)
        assert not np.isnan(metrics.avg_volume)

    def test_pipeline_dataset(self, sample_dataset, config):
        """Test that a three-contract dataset yields one summary row per contract."""
        cleaner = DataCleaner(config)
        cleaned_dataset, clean_stats = cleaner.clean_dataset(sample_dataset)

        assert len(cleaned_dataset) > 0
        assert len(clean_stats) > 0

        engineer = FeatureEngineer(config)
        featured_dataset = engineer.engineer_dataset(cleaned_dataset)

        assert len(featured_dataset) == len(cleaned_dataset)
        for contract in featured_dataset:
            assert "pct_return" in contract.data.columns

        analyzer = MicrostructureAnalyzer(config, n_jobs=1)
        all_metrics, summary_df = analyzer.analyze_dataset(featured_dataset)

        assert len(all_metrics) == len(featured_dataset)
        assert len(summary_df) == len(featured_dataset)
        assert "contract_id" in summary_df.columns

    def test_pipeline_preserves_contract_id_and_category(self, sample_contract, config):
        """Test that contract_id and category survive cleaning and feature engineering."""
        cleaner = DataCleaner(config)
        cleaned_contract, _ = cleaner.clean_contract(sample_contract)

        assert cleaned_contract.contract_id == sample_contract.contract_id
        assert cleaned_contract.category == sample_contract.category

        engineer = FeatureEngineer(config)
        featured_contract = engineer.engineer_features(cleaned_contract)

        assert featured_contract.contract_id == sample_contract.contract_id
        assert featured_contract.category == sample_contract.category


class TestCleaningIntegration:
    """Integration tests for the cleaning module."""

    def test_cleaning_handles_missing_values(self, df_with_nans, config):
        """Test that cleaning imputes missing values and leaves fewer NaN prices."""
        contract = ContractTimeseries(
            contract_id="NAN_CONTRACT",
            category="Sports",
            data=df_with_nans,
        )

        cleaner = DataCleaner(config)
        cleaned_contract, stats = cleaner.clean_contract(contract)

        assert stats.nulls_imputed > 0
        assert cleaned_contract.data["price_c"].isna().sum() < df_with_nans["price_c"].isna().sum()


class TestFeatureEngineeringIntegration:
    """Integration tests for feature engineering."""

    def test_all_features_computed(self, sample_contract, config):
        """Test that return, volatility, volume and spread columns are all present."""
        engineer = FeatureEngineer(config)
        featured_contract = engineer.engineer_features(sample_contract)

        expected_features = [
            "pct_return",
            "log_return",
            "volatility_short",
            "volume_ma",
            "spread",
            "midpoint",
        ]

        for feature in expected_features:
            assert feature in featured_contract.data.columns, f"Missing feature: {feature}"

    def test_feature_values_valid(self, sample_contract, config):
        """Test a NaN first return, non-negative spreads and bid <= midpoint <= ask."""
        engineer = FeatureEngineer(config)
        featured_contract = engineer.engineer_features(sample_contract)

        assert pd.isna(featured_contract.data["pct_return"].iloc[0])

        spread_valid = featured_contract.data["spread"].dropna()
        assert (spread_valid >= 0).all()

        df = featured_contract.data
        valid_mask = df["midpoint"].notna() & df["yes_bid_c"].notna() & df["yes_ask_c"].notna()
        if valid_mask.any():
            assert (df.loc[valid_mask, "midpoint"] >= df.loc[valid_mask, "yes_bid_c"]).all()
            assert (df.loc[valid_mask, "midpoint"] <= df.loc[valid_mask, "yes_ask_c"]).all()


class TestMicrostructureIntegration:
    """Integration tests for microstructure analysis."""

    def test_analysis_produces_metrics(self, sample_contract, config):
        """Test that analyze_contract returns float spread and volume and a surge count."""
        engineer = FeatureEngineer(config)
        featured_contract = engineer.engineer_features(sample_contract)

        analyzer = MicrostructureAnalyzer(config, n_jobs=1)
        metrics = analyzer.analyze_contract(featured_contract)

        assert metrics.contract_id == sample_contract.contract_id
        assert isinstance(metrics.avg_spread, float)
        assert isinstance(metrics.avg_volume, float)
        assert isinstance(metrics.surge_count, int)
        assert metrics.surge_count >= 0

    def test_category_aggregates(self, sample_dataset, config):
        """Test that category aggregates include n_contracts and avg_spread per category."""
        cleaner = DataCleaner(config)
        cleaned_dataset, _ = cleaner.clean_dataset(sample_dataset)

        engineer = FeatureEngineer(config)
        featured_dataset = engineer.engineer_dataset(cleaned_dataset)

        analyzer = MicrostructureAnalyzer(config, n_jobs=1)
        category_df = analyzer.compute_category_aggregates(featured_dataset)

        assert len(category_df) > 0
        assert "category" in category_df.columns
        assert "n_contracts" in category_df.columns
        assert "avg_spread" in category_df.columns


class TestLifecycleIntegration:
    """Integration tests for lifecycle and microstructure state columns."""

    def test_lifecycle_features_in_pipeline(self, sample_contract, config):
        """Test that lifecycle features are computed in the pipeline."""
        engineer = FeatureEngineer(config)
        featured_contract = engineer.engineer_features(sample_contract)

        assert "tsl_hours" in featured_contract.data.columns
        assert "tts_hours" in featured_contract.data.columns
        assert "lifecycle_ratio" in featured_contract.data.columns

    def test_microstructure_state_in_pipeline(self, sample_contract, config):
        """Test that microstructure state is computed in the pipeline."""
        engineer = FeatureEngineer(config)
        featured_contract = engineer.engineer_features(sample_contract)

        assert "microstructure_state" in featured_contract.data.columns
        assert "microstructure_state_name" in featured_contract.data.columns


class TestParallelProcessing:
    """Tests for parallel processing functionality."""

    def test_parallel_vs_sequential_same_results(self, sample_dataset, config):
        """Test that n_jobs=1 and n_jobs=2 give the same per-contract average spread."""
        cleaner = DataCleaner(config)
        cleaned_dataset, _ = cleaner.clean_dataset(sample_dataset)

        engineer = FeatureEngineer(config)
        featured_dataset = engineer.engineer_dataset(cleaned_dataset)

        analyzer_seq = MicrostructureAnalyzer(config, n_jobs=1)
        metrics_seq, df_seq = analyzer_seq.analyze_dataset(featured_dataset)

        pytest.importorskip("joblib")
        analyzer_par = MicrostructureAnalyzer(config, n_jobs=2)
        metrics_par, df_par = analyzer_par.analyze_dataset(featured_dataset)

        assert len(metrics_seq) == len(metrics_par)
        for m_seq, m_par in zip(metrics_seq, metrics_par, strict=True):
            assert m_seq.contract_id == m_par.contract_id
            np.testing.assert_almost_equal(m_seq.avg_spread, m_par.avg_spread, decimal=10)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
