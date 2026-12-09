"""
Cleaning, imputation and validation of contract timeseries.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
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
    """Imputation strategies for `Imputer`; MIDPOINT falls back to forward fill."""

    FORWARD_FILL = auto()
    BACKWARD_FILL = auto()
    LINEAR = auto()
    MIDPOINT = auto()
    DROP = auto()


class ValidationResult:
    """Outcome of a validation check; truthy when valid."""

    def __init__(self, is_valid: bool, errors: list[str] | None = None):
        self.is_valid = is_valid
        self.errors = errors or []

    def __bool__(self) -> bool:
        return self.is_valid

    def __repr__(self) -> str:
        if self.is_valid:
            return "ValidationResult(valid=True)"
        return f"ValidationResult(valid=False, errors={self.errors})"


@dataclass
class CleaningStats:
    """
    Per-contract counts from `DataCleaner.clean_contract`.

    ``nulls_imputed``, ``outliers_winsorized`` and ``invalid_prices_fixed``
    count cells, not rows.
    """

    original_rows: int
    final_rows: int
    rows_removed: int
    nulls_imputed: int
    outliers_winsorized: int
    invalid_prices_fixed: int

    @property
    def removal_pct(self) -> float:
        """Rows removed as a percentage of ``original_rows``."""
        if self.original_rows == 0:
            return 0.0
        return 100 * self.rows_removed / self.original_rows


class DataValidator(ABC):
    """Abstract base class for data validators."""

    @abstractmethod
    def validate(self, df: pd.DataFrame) -> ValidationResult:
        """Check ``df`` and return the result."""
        pass


class PriceValidator(DataValidator):
    """Check that columns whose name contains ``price`` lie in [min_price, max_price]."""

    def __init__(self, min_price: float = 0, max_price: float = 100):
        self.min_price = min_price
        self.max_price = max_price

    def validate(self, df: pd.DataFrame) -> ValidationResult:
        price_cols = [c for c in df.columns if "price" in c.lower()]
        errors = []

        for col in price_cols:
            if col not in df.columns:
                continue

            series = df[col].dropna()
            if series.empty:
                continue

            below_min = (series < self.min_price).sum()
            above_max = (series > self.max_price).sum()

            if below_min > 0:
                errors.append(f"{col}: {below_min} values below {self.min_price}")
            if above_max > 0:
                errors.append(f"{col}: {above_max} values above {self.max_price}")

        return ValidationResult(len(errors) == 0, errors)


class SpreadValidator(DataValidator):
    """
    Flag rows where (ask - bid) / bid exceeds ``max_spread_pct``.

    The spread is relative to the bid, not to the midprice as in the paper's
    relative spread s̃_t.
    """

    def __init__(self, max_spread_pct: float = 0.5):
        self.max_spread_pct = max_spread_pct

    def validate(self, df: pd.DataFrame) -> ValidationResult:
        errors = []

        if "yes_bid_c" not in df.columns or "yes_ask_c" not in df.columns:
            return ValidationResult(True)

        bid = df["yes_bid_c"]
        ask = df["yes_ask_c"]

        valid_mask = bid.notna() & ask.notna() & (bid > 0)
        if not valid_mask.any():
            return ValidationResult(True)

        spread_pct = (ask - bid) / bid
        wide_spreads = (spread_pct > self.max_spread_pct).sum()

        if wide_spreads > 0:
            errors.append(f"Spread exceeds {self.max_spread_pct:.0%} in {wide_spreads} rows")

        return ValidationResult(len(errors) == 0, errors)


class TimestampValidator(DataValidator):
    """
    Check that the index is a sorted ``DatetimeIndex`` without nulls.

    ``max_gap_minutes`` is stored but not checked.
    """

    def __init__(self, max_gap_minutes: int = 60):
        self.max_gap_minutes = max_gap_minutes

    def validate(self, df: pd.DataFrame) -> ValidationResult:
        errors = []

        if not isinstance(df.index, pd.DatetimeIndex):
            errors.append("Index is not DatetimeIndex")
            return ValidationResult(False, errors)

        if df.index.isna().any():
            na_count = df.index.isna().sum()
            errors.append(f"Found {na_count} null timestamps")

        if not df.index.is_monotonic_increasing:
            errors.append("Timestamps not monotonically increasing")

        return ValidationResult(len(errors) == 0, errors)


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
            if col not in df.columns:
                continue
            df[col] = self._impute_column(df[col])

        return df

    def _impute_column(self, series: pd.Series) -> pd.Series:
        """Impute one column; DROP leaves it unchanged."""
        if self.method == ImputationMethod.FORWARD_FILL:
            return series.ffill()
        elif self.method == ImputationMethod.BACKWARD_FILL:
            return series.bfill()
        elif self.method == ImputationMethod.LINEAR:
            return series.interpolate(method="linear")
        elif self.method == ImputationMethod.DROP:
            return series
        else:
            return series.ffill()

    def impute_bid_ask(self, df: pd.DataFrame) -> pd.DataFrame:
        """Forward-fill columns whose name contains ``bid`` or ``ask``, whatever the method."""
        df = df.copy()

        bid_cols = [c for c in df.columns if "bid" in c.lower()]
        ask_cols = [c for c in df.columns if "ask" in c.lower()]

        for col in bid_cols + ask_cols:
            if col in df.columns:
                df[col] = df[col].ffill()

        return df


class Winsorizer:
    """
    Clip columns to quantile bounds.

    ``limits`` are the lower and upper tail fractions: (0.01, 0.01) clips each
    column to its 1st and 99th percentiles.
    """

    def __init__(self, limits: tuple[float, float] = (0.01, 0.01)):
        self.lower_limit = limits[0]
        self.upper_limit = limits[1]

    def winsorize(
        self, df: pd.DataFrame, columns: list[str] | None = None
    ) -> tuple[pd.DataFrame, int]:
        """
        Winsorize the given columns.

        Parameters
        ----------
        df : pd.DataFrame
            Input DataFrame.
        columns : list[str] | None
            Columns to winsorize; all numeric columns if None.

        Returns
        -------
        tuple[pd.DataFrame, int]
            A copy of ``df`` with the columns clipped, and the number of values
            clipped.
        """
        df = df.copy()
        total_modified = 0

        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        for col in columns:
            if col not in df.columns:
                continue

            df[col], n_modified = self._winsorize_column(df[col])
            total_modified += n_modified

        return df, total_modified

    def _winsorize_column(self, series: pd.Series) -> tuple[pd.Series, int]:
        """Clip one column to quantiles of its non-null values."""
        valid_mask = series.notna()
        if not valid_mask.any():
            return series, 0

        valid_values = series[valid_mask]
        lower_bound = valid_values.quantile(self.lower_limit)
        upper_bound = valid_values.quantile(1 - self.upper_limit)

        below_lower = (series < lower_bound).sum()
        above_upper = (series > upper_bound).sum()
        n_modified = below_lower + above_upper

        result = series.clip(lower=lower_bound, upper=upper_bound)
        return result, n_modified


class DataCleaner:
    """
    Clean contract timeseries according to ``config.cleaning``.

    `clean_contract` drops rows with a null timestamp, imputes price columns
    with the configured method, forward-fills bid and ask columns, winsorizes
    return columns, clips prices to [min_price, max_price] and, if
    ``drop_zero_volume_only`` is set, drops zero-volume rows. `validate` runs
    the validators separately; cleaning does not call it.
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
        self.winsorizer = Winsorizer(limits=self.cleaning_config.winsorize_limits)

        self.validators = [
            PriceValidator(
                min_price=self.cleaning_config.min_price,
                max_price=self.cleaning_config.max_price,
            ),
            SpreadValidator(max_spread_pct=self.cleaning_config.max_spread_pct),
            TimestampValidator(max_gap_minutes=self.cleaning_config.max_gap_minutes),
        ]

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

        stats = CleaningStats(
            original_rows=original_rows,
            final_rows=0,
            rows_removed=0,
            nulls_imputed=0,
            outliers_winsorized=0,
            invalid_prices_fixed=0,
        )

        df = self._remove_invalid_rows(df)

        null_count_before = df.isna().sum().sum()
        df = self._impute_missing(df)
        null_count_after = df.isna().sum().sum()
        stats.nulls_imputed = null_count_before - null_count_after

        df, n_winsorized = self._winsorize_returns(df)
        stats.outliers_winsorized = n_winsorized

        df, n_fixed = self._fix_invalid_prices(df)
        stats.invalid_prices_fixed = n_fixed

        df = self._remove_sparse_rows(df)

        stats.final_rows = len(df)
        stats.rows_removed = original_rows - stats.final_rows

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

    def validate(self, df: pd.DataFrame) -> ValidationResult:
        """
        Run every validator on ``df``.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame to validate.

        Returns
        -------
        ValidationResult
            Valid only if every validator passes, with all their errors.
        """
        all_errors = []

        for validator in self.validators:
            result = validator.validate(df)
            if not result.is_valid:
                all_errors.extend(result.errors)

        return ValidationResult(len(all_errors) == 0, all_errors)

    def _remove_invalid_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop rows whose timestamp is null."""
        if not isinstance(df.index, pd.DatetimeIndex):
            return df

        valid_index = ~df.index.isna()
        df = df[valid_index]

        return df

    def _impute_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute price columns, then forward-fill bid and ask columns."""
        price_cols = [c for c in df.columns if "price" in c.lower()]

        df = self.imputer.impute(df, columns=price_cols)
        df = self.imputer.impute_bid_ask(df)

        return df

    def _winsorize_returns(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """Winsorize columns whose name contains ``return``."""
        return_cols = [c for c in df.columns if "return" in c.lower()]

        if not return_cols:
            return df, 0

        return self.winsorizer.winsorize(df, columns=return_cols)

    def _fix_invalid_prices(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """Clip price columns to [min_price, max_price] in place and count the cells changed."""
        n_fixed = 0

        price_cols = [c for c in df.columns if "price" in c.lower()]
        min_price = self.cleaning_config.min_price
        max_price = self.cleaning_config.max_price

        for col in price_cols:
            if col not in df.columns:
                continue

            below = df[col] < min_price
            above = df[col] > max_price
            n_fixed += below.sum() + above.sum()

            df.loc[below, col] = min_price
            df.loc[above, col] = max_price

        return df, n_fixed

    def _remove_sparse_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop zero-volume rows if ``drop_zero_volume_only`` is set."""
        if self.cleaning_config.drop_zero_volume_only:
            if "volume" in df.columns:
                df = df[df["volume"] > 0]

        return df


def clean_market_data(
    dataset: MarketDataset, config: ELTRConfig | None = None
) -> tuple[MarketDataset, dict[str, CleaningStats]]:
    """
    Clean a dataset with a new `DataCleaner`.

    Parameters
    ----------
    dataset : MarketDataset
        Dataset to clean.
    config : ELTRConfig | None
        Configuration; ``get_config()`` if None.

    Returns
    -------
    tuple[MarketDataset, dict[str, CleaningStats]]
        The cleaned dataset and cleaning statistics keyed by contract ID.
    """
    cleaner = DataCleaner(config)
    return cleaner.clean_dataset(dataset)
