"""
Loading of Kalshi one-minute contract CSVs and contract metadata.

Each CSV under ``csv_output/<Category>/`` holds one contract and
``metadata.csv`` holds one row per contract; ``schema_mapping.json`` describes
the columns of both. Timestamps are stored in UTC and prices stay in cents, as
in the source files.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from src.utils.config import ELTRConfig, get_config
from src.utils.logging import get_logger
from src.utils.types import (
    Category,
    ContractID,
    ContractMetadata,
    ContractTimeseries,
    DataFrequency,
    MarketDataset,
)

logger = get_logger("ingest")


class SchemaValidator:
    """
    Check DataFrame columns against ``schema_mapping.json``.

    If the schema file is missing, every check passes.
    """

    def __init__(self, schema_path: Path):
        """
        Initialize the validator.

        Parameters
        ----------
        schema_path : Path
            Path to ``schema_mapping.json``.
        """
        self.schema_path = schema_path
        self.schema = self._load_schema()

    def _load_schema(self) -> dict:
        """Read the schema file, or return an empty dict with a warning if it is missing."""
        if not self.schema_path.exists():
            logger.warning(f"Schema file not found: {self.schema_path}")
            return {}

        with open(self.schema_path) as f:
            return json.load(f)

    @property
    def metadata_fields(self) -> list[str]:
        """Column names listed under ``metadata_csv``."""
        return list(self.schema.get("metadata_csv", {}).keys())

    def validate_metadata(self, df: pd.DataFrame) -> tuple[bool, list[str]]:
        """
        Check that ``df`` has every metadata column in the schema.

        Parameters
        ----------
        df : pd.DataFrame
            Metadata as read from CSV.

        Returns
        -------
        tuple[bool, list[str]]
            Whether no column is missing, and the missing column names.
        """
        expected = set(self.metadata_fields)
        actual = set(df.columns)
        missing = expected - actual
        return len(missing) == 0, list(missing)


class TimestampParser:
    """
    Parse timestamp strings to a UTC ``DatetimeIndex``.

    Naive timestamps are read as UTC; timezone-aware ones are converted to UTC.
    """

    def parse(self, series: pd.Series) -> pd.DatetimeIndex:
        """
        Parse timestamp strings to a UTC ``DatetimeIndex``.

        Parameters
        ----------
        series : pd.Series
            Timestamp strings.

        Returns
        -------
        pd.DatetimeIndex
            Timestamps in UTC; values that fail to parse are NaT.
        """
        parsed = pd.to_datetime(series, errors="coerce")
        dt_index = pd.DatetimeIndex(parsed)
        return self._normalize_to_utc(dt_index)

    def _normalize_to_utc(self, dt_index: pd.DatetimeIndex) -> pd.DatetimeIndex:
        """Localize a naive index to UTC, or convert an aware index to UTC."""
        if dt_index.tz is None:
            return dt_index.tz_localize("UTC")
        else:
            return dt_index.tz_convert("UTC")


class ContractLoader:
    """Load one contract CSV into a `ContractTimeseries`."""

    def __init__(self, config: ELTRConfig, timestamp_parser: TimestampParser):
        """
        Initialize the loader.

        Parameters
        ----------
        config : ELTRConfig
            Configuration.
        timestamp_parser : TimestampParser
            Parser for the ``datetime`` column.
        """
        self.config = config
        self.timestamp_parser = timestamp_parser

    def load(self, filepath: Path, category: Category) -> ContractTimeseries | None:
        """
        Load one contract CSV.

        Parameters
        ----------
        filepath : Path
            Path to the CSV file.
        category : Category
            Category of the contract, stored in the ``category`` column.

        Returns
        -------
        ContractTimeseries | None
            The contract indexed by UTC timestamp, or None if the file is
            empty or fails to load (the error is logged).
        """
        try:
            df = pd.read_csv(filepath)

            if df.empty:
                logger.warning(f"Empty CSV file: {filepath}")
                return None

            contract_id = self._extract_contract_id(df, filepath)
            df = self._standardize_columns(df)
            df = self._parse_timestamps(df)
            df = self._set_index(df)
            df = self._add_identifiers(df, contract_id, category)
            frequency = self._detect_frequency(df)

            return ContractTimeseries(
                contract_id=contract_id,
                category=category,
                data=df,
                frequency=frequency,
            )

        except Exception as e:
            logger.error(f"Failed to load {filepath}: {e}")
            return None

    def _extract_contract_id(self, df: pd.DataFrame, filepath: Path) -> ContractID:
        """Return the first non-null ``contract_id`` value, else the file stem."""
        if "contract_id" in df.columns and df["contract_id"].notna().any():
            return str(df["contract_id"].dropna().iloc[0])
        return filepath.stem

    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rename ``datetime`` to ``timestamp``."""
        column_mapping = {
            "datetime": "timestamp",
        }
        df = df.rename(columns=column_mapping)
        return df

    def _parse_timestamps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse ``timestamp`` to UTC and drop rows that fail to parse."""
        if "timestamp" not in df.columns:
            raise ValueError("No timestamp column found")

        df["timestamp"] = self.timestamp_parser.parse(df["timestamp"])

        n_before = len(df)
        df = df.dropna(subset=["timestamp"])
        n_dropped = n_before - len(df)
        if n_dropped > 0:
            logger.debug(f"Dropped {n_dropped} rows with invalid timestamps")

        return df

    def _set_index(self, df: pd.DataFrame) -> pd.DataFrame:
        """Index by ``timestamp``, sorted ascending."""
        df = df.set_index("timestamp")
        df = df.sort_index()
        return df

    def _add_identifiers(
        self, df: pd.DataFrame, contract_id: ContractID, category: Category
    ) -> pd.DataFrame:
        """Set the ``contract_id`` and ``category`` columns."""
        df["contract_id"] = contract_id
        df["category"] = category
        return df

    def _detect_frequency(self, df: pd.DataFrame) -> DataFrequency:
        """Classify the median sampling interval; fewer than two rows give MINUTE."""
        if len(df) < 2:
            return DataFrequency.MINUTE

        time_diffs = df.index.to_series().diff().dropna()
        if time_diffs.empty:
            return DataFrequency.MINUTE

        median_diff = time_diffs.median()
        seconds = median_diff.total_seconds()

        if seconds <= 1.5:
            return DataFrequency.SECOND
        elif seconds <= 90:
            return DataFrequency.MINUTE
        elif seconds <= 5400:
            return DataFrequency.HOUR
        else:
            return DataFrequency.DAY


class MetadataLoader:
    """Load ``metadata.csv``, one row per contract."""

    def __init__(self, config: ELTRConfig, validator: SchemaValidator | None = None):
        """
        Initialize the loader.

        Parameters
        ----------
        config : ELTRConfig
            Configuration.
        validator : SchemaValidator | None
            If given, missing schema columns are logged as a warning.
        """
        self.config = config
        self.validator = validator

    def load(self, filepath: Path | None = None) -> pd.DataFrame:
        """
        Load the metadata file.

        Parameters
        ----------
        filepath : Path | None
            Path to the file; ``config.data.metadata_path`` if None.

        Returns
        -------
        pd.DataFrame
            Metadata indexed by ``contract_id``, with ``start_date`` and
            ``end_date`` parsed to UTC; empty if the file does not exist.
        """
        if filepath is None:
            filepath = self.config.data.metadata_path

        if not filepath.exists():
            logger.warning(f"Metadata file not found: {filepath}")
            return pd.DataFrame()

        df = pd.read_csv(filepath)

        if self.validator:
            is_valid, missing = self.validator.validate_metadata(df)
            if not is_valid:
                logger.warning(f"Metadata schema mismatch. Missing: {missing}")

        df = self._parse_dates(df)
        df = self._standardize_categories(df)

        if "contract_id" in df.columns:
            df = df.set_index("contract_id")

        return df

    def _parse_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse ``start_date`` and ``end_date`` to UTC; unparseable values become NaT."""
        date_cols = ["start_date", "end_date"]
        for col in date_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
        return df

    def _standardize_categories(self, df: pd.DataFrame) -> pd.DataFrame:
        """Overwrite Kalshi's ``category`` with the project's ``pm_category``, if present."""
        if "pm_category" in df.columns:
            df["category"] = df["pm_category"]
        return df


class KalshiDataLoader:
    """Load the contracts and metadata under ``config.data`` into a `MarketDataset`."""

    def __init__(self, config: ELTRConfig | None = None):
        """
        Initialize the loader.

        Parameters
        ----------
        config : ELTRConfig | None
            Configuration; ``get_config()`` if None.
        """
        self.config = config or get_config()
        self.validator = SchemaValidator(self.config.data.schema_path)
        self.timestamp_parser = TimestampParser()
        self.contract_loader = ContractLoader(self.config, self.timestamp_parser)
        self.metadata_loader = MetadataLoader(self.config, self.validator)

    def load_all(
        self,
        categories: list[Category] | None = None,
        min_observations: int | None = None,
    ) -> MarketDataset:
        """
        Load every contract in the given categories.

        Contracts with fewer than ``min_observations`` rows are skipped. Each
        kept contract gets its metadata row, if any.

        Parameters
        ----------
        categories : list[Category] | None
            Category directory names; ``config.categories`` if None.
        min_observations : int | None
            Minimum rows per contract; ``config.cleaning.min_observations`` if None.

        Returns
        -------
        MarketDataset
            The loaded contracts and the metadata table.
        """
        if categories is None:
            categories = self.config.categories

        if min_observations is None:
            min_observations = self.config.cleaning.min_observations

        logger.info(f"Loading contracts from {self.config.data.csv_path}")
        logger.info(f"Categories: {categories}")

        metadata = self.metadata_loader.load()
        dataset = MarketDataset(metadata=metadata)

        for category in categories:
            category_contracts = self._load_category(category)
            for contract in category_contracts:
                if contract.n_observations >= min_observations:
                    if contract.contract_id in metadata.index:
                        contract.metadata = ContractMetadata.from_series(
                            metadata.loc[contract.contract_id].copy().to_frame().T.iloc[0]
                        )
                        contract.metadata.contract_id = contract.contract_id

                    dataset.add(contract)
                else:
                    logger.debug(
                        f"Skipping {contract.contract_id}: "
                        f"{contract.n_observations} < {min_observations} obs"
                    )

        logger.info(f"Loaded {len(dataset)} contracts")
        return dataset

    def _load_category(self, category: Category) -> Iterator[ContractTimeseries]:
        """
        Load the contracts in one category directory.

        Parameters
        ----------
        category : Category
            Category directory name under ``config.data.csv_path``.

        Yields
        ------
        ContractTimeseries
            Each contract that loads successfully.
        """
        category_path = self.config.data.csv_path / category

        if not category_path.exists():
            logger.warning(f"Category directory not found: {category_path}")
            return

        csv_files = list(category_path.glob("*.csv"))
        logger.info(f"Found {len(csv_files)} CSV files in {category}")

        for filepath in csv_files:
            contract = self.contract_loader.load(filepath, category)
            if contract is not None:
                yield contract
