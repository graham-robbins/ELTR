"""
Command-line entry point for the ELTR analysis pipeline.

ELTR is "Episodic Liquidity and Trading Regimes in Prediction Markets"
(paper.tex). The pipeline runs ingestion, cleaning, feature engineering,
microstructure analysis, figures and CSV export, writing ``figures/`` and
``tables/`` under ``--output-dir``.

Usage:
    python ELTR.py
    python ELTR.py --categories Sports,Politics --output-dir results
    python ELTR.py --event-type economics --no-figures
"""

from __future__ import annotations

import argparse
import gc
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.clean.cleaner import CleaningStats, DataCleaner
from src.features.feature_engineering import FeatureEngineer
from src.ingest.kalshi_loader import KalshiDataLoader
from src.microstructure.analysis import MicrostructureAnalyzer
from src.plots.plotting import PlotManager
from src.utils.config import ELTRConfig, get_config, load_config, set_config
from src.utils.export import MetricsExporter
from src.utils.logging import get_logger, setup_logging
from src.utils.types import Category, MarketDataset


class PipelineStage:
    """Base class for pipeline stages."""

    def __init__(self, name: str, config: ELTRConfig):
        self.name = name
        self.config = config
        self.logger = get_logger(f"pipeline.{name}")

    def run(self, data: Any) -> Any:
        """Run the stage on ``data`` and return its output."""
        raise NotImplementedError


class IngestionStage(PipelineStage):
    """Data ingestion stage."""

    def __init__(self, config: ELTRConfig, categories: list[Category] | None = None):
        super().__init__("ingestion", config)
        self.categories = categories
        self.loader = KalshiDataLoader(config)

    def run(self, data: Any = None) -> MarketDataset:
        """Load the configured categories from CSV; ``data`` is ignored."""
        dataset = self.loader.load_all(
            categories=self.categories,
            min_observations=self.config.cleaning.min_observations,
        )
        self.logger.info(f"Ingested {len(dataset)} contracts")
        return dataset


class CleaningStage(PipelineStage):
    """Data cleaning stage."""

    def __init__(self, config: ELTRConfig):
        super().__init__("cleaning", config)
        self.cleaner = DataCleaner(config)

    def run(self, data: MarketDataset) -> tuple[MarketDataset, dict[str, CleaningStats]]:
        """Return the cleaned dataset and per-contract cleaning statistics."""
        return self.cleaner.clean_dataset(data)


class FeatureStage(PipelineStage):
    """Feature engineering stage."""

    def __init__(self, config: ELTRConfig):
        super().__init__("features", config)
        self.engineer = FeatureEngineer(config)

    def run(self, data: MarketDataset) -> MarketDataset:
        """Engineer features for all contracts."""
        return self.engineer.engineer_dataset(data)


class MicrostructureStage(PipelineStage):
    """Microstructure analysis stage."""

    def __init__(self, config: ELTRConfig):
        super().__init__("microstructure", config)
        self.analyzer = MicrostructureAnalyzer(config)

    def run(self, data: MarketDataset) -> pd.DataFrame:
        """Return the per-contract microstructure summary."""
        _, summary_df = self.analyzer.analyze_dataset(data)
        return summary_df


class VisualizationStage(PipelineStage):
    """Figure generation stage."""

    def __init__(self, config: ELTRConfig, output_dir: Path | None = None):
        super().__init__("visualization", config)
        self.output_dir = output_dir or config.output.figures_path
        self.plot_manager = PlotManager(config)

    def run(self, data: MarketDataset) -> list[Path]:
        """Generate the dataset figures and return their paths."""
        return self.plot_manager.generate_dataset_report(data, self.output_dir)


class BatchedResearchPipeline:
    """
    Analysis pipeline that processes contracts in fixed-size batches.

    Ingestion and cleaning run once on the full dataset. Feature engineering
    and microstructure analysis run one batch at a time to bound peak memory;
    figures and tables are then built from the combined results.
    """

    def __init__(
        self,
        config: ELTRConfig | None = None,
        categories: list[Category] | None = None,
        output_dir: Path | None = None,
        batch_size: int = 30,
        max_contracts: int | None = None,
    ):
        """
        Initialize the pipeline.

        Parameters
        ----------
        config : ELTRConfig | None
            Configuration; ``get_config()`` if None.
        categories : list[Category] | None
            Categories to analyze; ``config.categories`` if None.
        output_dir : Path | None
            Directory for ``figures/`` and ``tables/``; ``config.output.base_path``
            if None.
        batch_size : int
            Number of contracts per batch.
        max_contracts : int | None
            If set, process only the first ``max_contracts`` cleaned contracts.
        """
        self.config = config or get_config()
        self.output_dir = output_dir or Path(self.config.output.base_path)
        self.batch_size = batch_size
        self.max_contracts = max_contracts
        self.logger = get_logger("pipeline.batched")

        self.ingestion_stage = IngestionStage(self.config, categories)
        self.cleaning_stage = CleaningStage(self.config)
        self.feature_stage = FeatureStage(self.config)
        self.microstructure_stage = MicrostructureStage(self.config)
        self.visualization_stage = VisualizationStage(self.config, self.output_dir / "figures")

        self.results: dict[str, Any] = {}

    def run(self, save_figures: bool = True) -> dict[str, Any]:
        """
        Run every stage and return the results.

        Parameters
        ----------
        save_figures : bool
            Generate and save the diagnostic figures.

        Returns
        -------
        dict[str, Any]
            ``self.results``, with keys ``cleaning_stats``, ``dataset``,
            ``contract_summary``, ``microstructure_summary`` and ``tables``,
            and ``figures`` when figures are saved.
        """
        start_time = datetime.now()
        tables_dir = self.output_dir / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)

        self.logger.info("[INGESTION] Starting")
        dataset = self.ingestion_stage.run()

        self.logger.info("[CLEANING] Starting")
        cleaned_dataset, cleaning_stats = self.cleaning_stage.run(dataset)
        self.results["cleaning_stats"] = cleaning_stats

        del dataset
        gc.collect()

        contract_ids = list(cleaned_dataset.contracts.keys())
        if self.max_contracts is not None:
            contract_ids = contract_ids[: self.max_contracts]
            self.logger.info(f"Limited to {len(contract_ids)} contracts (--max-contracts)")

        batches = [
            contract_ids[i : i + self.batch_size]
            for i in range(0, len(contract_ids), self.batch_size)
        ]
        n_batches = len(batches)
        self.logger.info(
            f"Processing {len(contract_ids)} contracts in {n_batches} batches "
            f"(size={self.batch_size})"
        )

        microstructure_summaries = []
        contract_rows = []
        exporter = MetricsExporter()
        processed_dataset = MarketDataset(metadata=cleaned_dataset.metadata.copy())

        for batch_num, batch_contract_ids in enumerate(batches, start=1):
            self.logger.info(
                f"[BATCH {batch_num}/{n_batches}] Processing {len(batch_contract_ids)} contracts"
            )

            batch_dataset = MarketDataset(metadata=cleaned_dataset.metadata.copy())
            for contract_id in batch_contract_ids:
                batch_dataset.add(cleaned_dataset.contracts[contract_id])

            featured_batch = self.feature_stage.run(batch_dataset)
            microstructure_summaries.append(self.microstructure_stage.run(featured_batch))
            contract_rows.extend(exporter.contract_row(c) for c in featured_batch)

            for contract in featured_batch:
                processed_dataset.add(contract)

            del batch_dataset, featured_batch
            gc.collect()

        self.results["dataset"] = processed_dataset
        self.results["contract_summary"] = pd.DataFrame(contract_rows)
        if microstructure_summaries:
            self.results["microstructure_summary"] = pd.concat(
                microstructure_summaries, ignore_index=True
            )

        del cleaned_dataset
        gc.collect()

        if save_figures:
            self.logger.info("[VISUALIZATION] Starting")
            self.results["figures"] = self.visualization_stage.run(processed_dataset)

        self.logger.info("[EXPORT] Writing tables")
        self.results["tables"] = self._write_tables(tables_dir)

        elapsed = datetime.now() - start_time
        self.logger.info(
            f"Processed {len(processed_dataset)} contracts and wrote "
            f"{len(self.results['tables'])} tables to {tables_dir} in "
            f"{elapsed.total_seconds():.0f}s"
        )

        return self.results

    def _write_tables(self, tables_dir: Path) -> list[Path]:
        """Write the summary tables to ``tables_dir`` as CSV and return their paths."""
        exporter = MetricsExporter()
        dataset = self.results["dataset"]
        n_bins = self.config.time_binning.n_bins
        paths = []

        def path(name: str) -> Path:
            paths.append(tables_dir / name)
            return paths[-1]

        contract_summary = self.results["contract_summary"]
        contract_summary.to_csv(path("contract_summary_extended.csv"), index=False)
        exporter.category_summary(contract_summary, path("category_summary_extended.csv"))

        if len(dataset):
            exporter.export_lifecycle_binned(
                dataset, path("lifecycle_binned_metrics.csv"), n_bins=n_bins
            )
            exporter.export_lifecycle_states(
                dataset, path("lifecycle_state_counts.csv"), n_bins=n_bins
            )
            exporter.export_regime_transitions(dataset, path("regime_transitions.csv"))

        if "microstructure_summary" in self.results:
            self.results["microstructure_summary"].to_csv(
                path("microstructure_summary.csv"), index=False
            )

        stats_records = [
            {
                "contract_id": contract_id,
                "original_rows": stats.original_rows,
                "final_rows": stats.final_rows,
                "rows_removed": stats.rows_removed,
                "removal_pct": stats.removal_pct,
                "nulls_imputed": stats.nulls_imputed,
            }
            for contract_id, stats in self.results["cleaning_stats"].items()
        ]
        if stats_records:
            pd.DataFrame(stats_records).to_csv(path("cleaning_stats.csv"), index=False)

        return paths


def create_argument_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="ELTR: Episodic Liquidity and Trading Regimes in Prediction Markets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python ELTR.py
    python ELTR.py --categories Sports,Politics --output-dir results
    python ELTR.py --event-type economics --no-figures
        """,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a configuration YAML file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--categories",
        type=str,
        default=None,
        help="Comma-separated categories to analyze (default: the categories in the config)",
    )
    parser.add_argument(
        "--event-type",
        type=str,
        default=None,
        help="Single category to analyze, case-insensitive; ignored if --categories is given",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Directory for figures/ and tables/ (default: output)",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip the diagnostic figures",
    )
    parser.add_argument(
        "--min-observations",
        type=int,
        default=None,
        help="Minimum observations per contract (default: cleaning.min_observations in the config)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Log at DEBUG level",
    )
    parser.add_argument(
        "--max-contracts",
        type=int,
        default=None,
        help="Process only the first N cleaned contracts",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=30,
        help="Number of contracts per batch (default: 30)",
    )
    return parser


def main() -> int:
    """
    Run the pipeline from command-line arguments.

    Returns
    -------
    int
        0 if at least one contract was processed, otherwise 1.
    """
    args = create_argument_parser().parse_args()

    config = load_config(args.config)
    if args.verbose:
        config.logging.level = "DEBUG"
    if args.min_observations is not None:
        config.cleaning.min_observations = args.min_observations
    set_config(config)

    setup_logging(config)
    logger = get_logger("main")

    categories = None
    if args.categories:
        categories = [c.strip().title() for c in args.categories.split(",")]
    elif args.event_type:
        categories = [args.event_type.strip().title()]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline = BatchedResearchPipeline(
        config=config,
        categories=categories,
        output_dir=output_dir,
        batch_size=args.batch_size,
        max_contracts=args.max_contracts,
    )

    try:
        results = pipeline.run(save_figures=not args.no_figures)
    except Exception:
        logger.exception("Pipeline failed")
        raise

    if len(results["dataset"]) == 0:
        logger.warning("No contracts were processed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
