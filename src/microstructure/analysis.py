"""
Per-contract microstructure summary.

Combines spread (spread.py), liquidity (liquidity.py) and surge (bursts.py)
metrics into one record per contract for microstructure_summary.csv.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

try:
    from joblib import Parallel, delayed

    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False

from src.microstructure.bursts import (
    detect_volatility_surges,
    detect_volume_surges,
)
from src.microstructure.liquidity import (
    compute_depth_resilience,
    compute_liquidity_resilience,
)
from src.microstructure.spread import (
    compute_spread_collapse_slope,
    compute_spread_percentiles,
)
from src.utils.config import ELTRConfig, get_config
from src.utils.logging import get_logger
from src.utils.types import (
    Category,
    ContractID,
    ContractTimeseries,
    MarketDataset,
)

logger = get_logger("microstructure.analysis")


@dataclass
class MicrostructureMetrics:
    """
    Summary metrics for one contract.

    Averages are taken over all observations of the contract; ``metrics``
    holds the spread percentiles, spread collapse slope, liquidity
    resilience and surge counts.
    """

    contract_id: ContractID
    category: Category
    avg_spread: float
    avg_spread_pct: float
    avg_volume: float
    volatility: float
    liquidity_score: float
    depth_resilience: float
    surge_count: int
    metrics: dict[str, float] = field(default_factory=dict)


class MicrostructureAnalyzer:
    """
    Computes MicrostructureMetrics for every contract in a dataset.

    Parameters
    ----------
    config : ELTRConfig | None
        Platform configuration. Uses global if None.
    n_jobs : int
        Number of parallel workers for dataset analysis.
        Use -1 for all available cores, 1 for sequential processing.
        Default uses config.pipeline.parallel_workers.
    """

    def __init__(self, config: ELTRConfig | None = None, n_jobs: int | None = None):
        """Initialize microstructure analyzer."""
        self.config = config or get_config()
        micro_config = self.config.microstructure

        # Set parallel workers: parameter > config > default
        if n_jobs is not None:
            self.n_jobs = n_jobs
        else:
            self.n_jobs = self.config.pipeline.parallel_workers

        self.surge_config = micro_config.surge_detection

    def analyze_contract(self, contract: ContractTimeseries) -> MicrostructureMetrics:
        """Analyze single contract microstructure."""
        df = contract.data
        surge = self.surge_config

        volume_surges = detect_volume_surges(
            df, contract.contract_id, surge.volume_threshold, surge.lookback_window
        )
        volatility_surges = detect_volatility_surges(
            df, contract.contract_id, surge.volatility_threshold, surge.lookback_window
        )

        spread_stats = compute_spread_percentiles(df)
        spread_collapse = compute_spread_collapse_slope(df)
        liquidity_resilience = compute_liquidity_resilience(df)

        avg_spread = df["spread"].mean() if "spread" in df.columns else np.nan
        avg_spread_pct = df["spread_pct"].mean() if "spread_pct" in df.columns else np.nan
        avg_volume = df["volume"].mean() if "volume" in df.columns else np.nan
        volatility = (
            df["rolling_volatility"].mean() if "rolling_volatility" in df.columns else np.nan
        )

        depth_resilience = compute_depth_resilience(df)
        avg_resilience = depth_resilience.mean() if not depth_resilience.empty else np.nan

        liquidity_score = self._compute_liquidity_score(df)

        metrics = {
            **spread_stats,
            **spread_collapse,
            **liquidity_resilience,
            "volume_surge_count": len(volume_surges),
            "volatility_surge_count": len(volatility_surges),
        }

        return MicrostructureMetrics(
            contract_id=contract.contract_id,
            category=contract.category,
            avg_spread=avg_spread,
            avg_spread_pct=avg_spread_pct,
            avg_volume=avg_volume,
            volatility=volatility,
            liquidity_score=liquidity_score,
            depth_resilience=avg_resilience,
            surge_count=len(volume_surges) + len(volatility_surges),
            metrics=metrics,
        )

    def analyze_dataset(
        self, dataset: MarketDataset
    ) -> tuple[list[MicrostructureMetrics], pd.DataFrame]:
        """
        Analyze entire dataset microstructure.

        Uses parallel processing when joblib is available and n_jobs != 1.
        Falls back to sequential processing otherwise. Individual contract
        failures are logged and skipped rather than failing the entire batch.
        """
        logger.info(f"Analyzing microstructure for {len(dataset)} contracts")

        contracts = list(dataset)

        # Use parallel processing if available and configured
        if JOBLIB_AVAILABLE and self.n_jobs != 1 and len(contracts) > 1:
            logger.info(f"Using parallel processing with {self.n_jobs} workers")
            all_metrics = Parallel(n_jobs=self.n_jobs)(
                delayed(self._safe_analyze_contract)(contract) for contract in contracts
            )
            # Filter out None values from failed analyses
            all_metrics = [m for m in all_metrics if m is not None]
        else:
            # Sequential fallback with error handling
            all_metrics = []
            for contract in contracts:
                metrics = self._safe_analyze_contract(contract)
                if metrics is not None:
                    all_metrics.append(metrics)

        summary_df = self._metrics_to_dataframe(all_metrics)

        logger.info(
            f"Microstructure analysis complete ({len(all_metrics)}/{len(contracts)} contracts)"
        )
        return all_metrics, summary_df

    def _safe_analyze_contract(self, contract: ContractTimeseries) -> MicrostructureMetrics | None:
        """
        Safely analyze a single contract, catching and logging errors.

        Parameters
        ----------
        contract : ContractTimeseries
            Contract to analyze.

        Returns
        -------
        MicrostructureMetrics | None
            Metrics if successful, None if analysis failed.
        """
        try:
            return self.analyze_contract(contract)
        except Exception as e:
            logger.warning(f"Failed to analyze contract {contract.contract_id}: {e}")
            return None

    def compute_category_aggregates(self, dataset: MarketDataset) -> pd.DataFrame:
        """Compute aggregate microstructure stats by category."""
        records = []

        for category in dataset.categories:
            cat_contracts = dataset.filter_by_category(category)

            spreads = []
            volumes = []
            volatilities = []

            for contract in cat_contracts:
                df = contract.data
                if "spread" in df.columns:
                    spreads.extend(df["spread"].dropna().tolist())
                if "volume" in df.columns:
                    volumes.extend(df["volume"].dropna().tolist())
                if "rolling_volatility" in df.columns:
                    volatilities.extend(df["rolling_volatility"].dropna().tolist())

            records.append(
                {
                    "category": category,
                    "n_contracts": len(cat_contracts),
                    "avg_spread": np.mean(spreads) if spreads else np.nan,
                    "median_spread": np.median(spreads) if spreads else np.nan,
                    "avg_volume": np.mean(volumes) if volumes else np.nan,
                    "total_volume": np.sum(volumes) if volumes else 0,
                    "avg_volatility": np.mean(volatilities) if volatilities else np.nan,
                }
            )

        return pd.DataFrame(records)

    def _compute_liquidity_score(self, df: pd.DataFrame) -> float:
        """Compute composite liquidity score."""
        components = []

        if "volume" in df.columns:
            vol_zscore = (df["volume"] - df["volume"].mean()) / df["volume"].std()
            components.append(vol_zscore.mean())

        if "spread" in df.columns:
            spread_inv = 1 / df["spread"].replace(0, np.nan)
            spread_zscore = (spread_inv - spread_inv.mean()) / spread_inv.std()
            components.append(spread_zscore.mean())

        if not components:
            return np.nan

        return np.mean(components)

    def _metrics_to_dataframe(self, metrics: list[MicrostructureMetrics]) -> pd.DataFrame:
        """Convert metrics list to DataFrame."""
        records = []
        for m in metrics:
            record = {
                "contract_id": m.contract_id,
                "category": m.category,
                "avg_spread": m.avg_spread,
                "avg_spread_pct": m.avg_spread_pct,
                "avg_volume": m.avg_volume,
                "volatility": m.volatility,
                "liquidity_score": m.liquidity_score,
                "depth_resilience": m.depth_resilience,
                "surge_count": m.surge_count,
                **m.metrics,
            }
            records.append(record)

        return pd.DataFrame(records)


def analyze_microstructure(
    dataset: MarketDataset, config: ELTRConfig | None = None
) -> tuple[list[MicrostructureMetrics], pd.DataFrame]:
    """Convenience function for microstructure analysis."""
    analyzer = MicrostructureAnalyzer(config)
    return analyzer.analyze_dataset(dataset)
