"""
Cleaning and imputation of contract timeseries.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

import numpy as np
import pandas as pd

from src.utils.config import ELTRConfig, get_config
from src.utils.logging import get_logger
from src.utils.types import (
    ContractTimeseries,
    MarketDataset,
)

logger = get_logger("clean")


class ImputationMethod(Enum):
    """Imputation strategies for `Imputer`."""

    FORWARD_FILL = auto()
    BACKWARD_FILL = auto()
    LINEAR = auto()


@dataclass
class CleaningStats:
    """
    Per-contract counts from `DataCleaner.clean_contract`.

    ``nulls_imputed`` and ``invalid_prices_fixed`` count cells, not rows.
    """

    original_rows: int
    final_rows: int
    rows_removed: int
    nulls_imputed: int
    invalid_prices_fixed: int

    @property
    def removal_pct(self) -> float:
        """Rows removed as a percentage of ``original_rows``."""
        if self.original_rows == 0:
            return 0.0
        return 100 * self.rows_removed / self.original_rows


class Imputer:
    """Fill missing values column by column with an `ImputationMethod`."""

    def __init__(self, method: ImputationMethod = ImputationMethod.FORWARD_FILL):
        self.method = method

    def impute(self, df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
        """
        Impute missing values in the given columns.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with missing values.
        columns : list[str] | None
            Columns to impute; all numeric columns if None. Names not in
            ``df`` are skipped.

        Returns
        -------
        pd.DataFrame
            A copy of ``df`` with the columns imputed.
        """
        df = df.copy()

        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        for col in columns:
            if col in df.columns:
                df[col] = self._impute_column(df[col])

        return df

    def _impute_column(self, series: pd.Series) -> pd.Series:
        """Impute one column."""
        if self.method == ImputationMethod.BACKWARD_FILL:
            return series.bfill()
        if self.method == ImputationMethod.LINEAR:
            return series.interpolate(method="linear")
        return series.ffill()

    def impute_bid_ask(self, df: pd.DataFrame) -> pd.DataFrame:
        """Forward-fill columns whose name contains ``bid`` or ``ask``, whatever the method."""
        df = df.copy()
        for col in [c for c in df.columns if "bid" in c.lower() or "ask" in c.lower()]:
            df[col] = df[col].ffill()
        return df


class DataCleaner:
    """
    Clean contract timeseries according to ``config.cleaning``.

    `clean_contract` drops rows with a null timestamp, imputes price columns
    with the configured method, forward-fills bid and ask columns and clips
    prices to [min_price, max_price].
    """

    def __init__(self, config: ELTRConfig | None = None):
        """
        Initialize the cleaner.

        Parameters
        ----------
        config : ELTRConfig | None
            Configuration; ``get_config()`` if None.
        """
        self.config = config or get_config()
        self.cleaning_config = self.config.cleaning

        imputation_method = ImputationMethod[self.cleaning_config.imputation_method.upper()]
        self.imputer = Imputer(method=imputation_method)

    def clean_contract(
        self, contract: ContractTimeseries
    ) -> tuple[ContractTimeseries, CleaningStats]:
        """
        Clean one contract.

        Parameters
        ----------
        contract : ContractTimeseries
            Contract to clean; its data are not modified.

        Returns
        -------
        tuple[ContractTimeseries, CleaningStats]
            The cleaned contract and its cleaning statistics.
        """
        df = contract.data.copy()
        original_rows = len(df)

        if isinstance(df.index, pd.DatetimeIndex):
            df = df[~df.index.isna()]

        null_count_before = df.isna().sum().sum()
        df = self._impute_missing(df)
        nulls_imputed = null_count_before - df.isna().sum().sum()

        df, n_fixed = self._fix_invalid_prices(df)

        stats = CleaningStats(
            original_rows=original_rows,
            final_rows=len(df),
            rows_removed=original_rows - len(df),
            nulls_imputed=nulls_imputed,
            invalid_prices_fixed=n_fixed,
        )

        cleaned_contract = ContractTimeseries(
            contract_id=contract.contract_id,
            category=contract.category,
            data=df,
            metadata=contract.metadata,
            frequency=contract.frequency,
        )

        return cleaned_contract, stats

    def clean_dataset(
        self, dataset: MarketDataset
    ) -> tuple[MarketDataset, dict[str, CleaningStats]]:
        """
        Clean every contract in a dataset.

        Contracts left with fewer than ``cleaning.min_observations`` rows are
        dropped and get no statistics entry.

        Parameters
        ----------
        dataset : MarketDataset
            Dataset to clean.

        Returns
        -------
        tuple[MarketDataset, dict[str, CleaningStats]]
            The cleaned dataset and cleaning statistics keyed by contract ID.
        """
        logger.info(f"Cleaning {len(dataset)} contracts")

        cleaned_dataset = MarketDataset(metadata=dataset.metadata)
        all_stats = {}

        for contract in dataset:
            cleaned_contract, stats = self.clean_contract(contract)

            if cleaned_contract.n_observations >= self.cleaning_config.min_observations:
                cleaned_dataset.add(cleaned_contract)
                all_stats[contract.contract_id] = stats
            else:
                logger.debug(
                    f"Dropping {contract.contract_id}: "
                    f"{cleaned_contract.n_observations} obs after cleaning"
                )

        logger.info(
            f"Cleaned dataset: {len(cleaned_dataset)} contracts "
            f"(dropped {len(dataset) - len(cleaned_dataset)})"
        )

        return cleaned_dataset, all_stats

    def _impute_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute price columns, then forward-fill bid and ask columns."""
        price_cols = [c for c in df.columns if "price" in c.lower()]
        df = self.imputer.impute(df, columns=price_cols)
        return self.imputer.impute_bid_ask(df)

    def _fix_invalid_prices(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """Clip price columns to [min_price, max_price] in place and count the cells changed."""
        n_fixed = 0
        min_price = self.cleaning_config.min_price
        max_price = self.cleaning_config.max_price

        for col in [c for c in df.columns if "price" in c.lower()]:
            below = df[col] < min_price
            above = df[col] > max_price
            n_fixed += below.sum() + above.sum()
            df.loc[below, col] = min_price
            df.loc[above, col] = max_price

        return df, n_fixed
