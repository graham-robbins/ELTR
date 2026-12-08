"""
Utility modules for ELTR platform.

Provides configuration, types, logging, normalization,
time binning, and export infrastructure.
"""

from src.utils.config import (
    ELTRConfig,
    get_config,
    load_config,
    set_config,
)
from src.utils.export import (
    CategorySummaryMetrics,
    ContractSummaryMetrics,
    MetricsExporter,
    export_metrics,
)
from src.utils.logging import get_logger, setup_logging
from src.utils.normalization import (
    normalize_cross_contract,
    normalize_dataframe,
    normalize_series,
)
from src.utils.time_binning import (
    aggregate_by_bins,
    compute_binned_trajectory,
    compute_lifecycle_features,
    make_event_aligned_bins,
    make_lifecycle_bins,
    make_time_bins,
    make_tts_bins,
)
from src.utils.types import (
    OHLCV,
    AnalyticsResult,
    BidAsk,
    Category,
    ContractID,
    ContractMetadata,
    ContractTimeseries,
    DataFrequency,
    EventRegime,
    MarketDataset,
    MarketStatus,
    Price,
    Timestamp,
    Volume,
)

__all__ = [
    # Config
    "ELTRConfig",
    "load_config",
    "get_config",
    "set_config",
    # Types
    "ContractID",
    "Category",
    "Price",
    "Volume",
    "Timestamp",
    "MarketStatus",
    "EventRegime",
    "DataFrequency",
    "OHLCV",
    "BidAsk",
    "ContractMetadata",
    "ContractTimeseries",
    "MarketDataset",
    "AnalyticsResult",
    # Logging
    "setup_logging",
    "get_logger",
    # Normalization
    "normalize_series",
    "normalize_dataframe",
    "normalize_cross_contract",
    # Time binning
    "compute_lifecycle_features",
    "make_lifecycle_bins",
    "make_tts_bins",
    "make_event_aligned_bins",
    "make_time_bins",
    "aggregate_by_bins",
    "compute_binned_trajectory",
    # Export
    "MetricsExporter",
    "ContractSummaryMetrics",
    "CategorySummaryMetrics",
    "export_metrics",
]
