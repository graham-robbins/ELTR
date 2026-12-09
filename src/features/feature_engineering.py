"""
Per-minute features for contract timeseries: returns, volatility, volume,
spread, bid and ask ranges, lifecycle position and microstructure state.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict
from datetime import datetime

import numpy as np
import pandas as pd

from src.microstructure.liquidity import compute_depth_resilience
from src.microstructure.regimes import (
    MicrostructureState,
)
from src.microstructure.regimes import (
    compute_microstructure_regime as _compute_microstructure_regime,
)
from src.utils.config import ELTRConfig, get_config
from src.utils.logging import get_logger
from src.utils.time_binning import (
    compute_lifecycle_features as _compute_lifecycle_features,
)
from src.utils.time_binning import (
    resample_to_1min,
)
from src.utils.types import (
    ContractTimeseries,
    MarketDataset,
)

logger = get_logger("features")


__all__ = ["MicrostructureState", "FeatureExtractor", "FeatureEngineer"]


class FeatureExtractor(ABC):
    """Abstract base class for feature extractors."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Feature extractor name."""
        pass

    @abstractmethod
    def extract(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of `df` with the extractor's columns added."""
        pass


class ReturnFeatures(FeatureExtractor):
    """
    Midprice returns.

    Adds pct_return, the return r_t = (m_t - m_{t-1}) / m_{t-1} of Eq. 4
    with m_t = (a_t + b_t) / 2 (Eq. 2), and log_return, logit_return and
    abs_return = |r_t|.
    """

    @property
    def name(self) -> str:
        return "returns"

    def extract(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract return features.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with yes_bid_c and yes_ask_c columns (closing best bid
            and ask, in cents).

        Returns
        -------
        pd.DataFrame
            Copy of `df` with return features added.
        """
        df = df.copy()

        if "yes_bid_c" not in df.columns or "yes_ask_c" not in df.columns:
            return df

        midprice = (df["yes_bid_c"] + df["yes_ask_c"]) / 2

        df["pct_return"] = midprice.pct_change()
        df["log_return"] = np.log(midprice / midprice.shift(1))
        df["logit_return"] = self._compute_logit_return(midprice)
        df["abs_return"] = df["pct_return"].abs()

        return df

    def _compute_logit_return(self, prices: pd.Series) -> pd.Series:
        """
        Compute logit(p_t) - logit(p_{t-1}), with p the price in cents / 100.
        """
        p = prices / 100
        p = p.clip(0.001, 0.999)  # Keeps the logit finite at 0 and 100 cents.
        logit = np.log(p / (1 - p))
        return logit.diff()


class VolatilityFeatures(FeatureExtractor):
    """
    Rolling volatility of returns.

    Adds, for each named window, volatility_{name} (rolling standard
    deviation of the first of pct_return, log_return and return present) and
    its annualized value volatility_{name}_ann; also realized_variance (the
    squared return) and, when high and low trade prices exist, parkinson_vol
    and price_range. None of these is σ̂_t of Eq. 5, which
    compute_microstructure_regime computes.

    Parameters
    ----------
    windows : dict[str, int] | None
        Window lengths in rows, by name. Defaults to
        {"short": 5, "medium": 15, "long": 60}.
    min_periods : int, default 3
        Minimum observations in each rolling window.
    annualization_factor : int, default 525600
        Periods per year, here minutes per year.
    """

    def __init__(
        self,
        windows: dict[str, int] | None = None,
        min_periods: int = 3,
        annualization_factor: int = 525600,
    ):
        self.windows = windows or {"short": 5, "medium": 15, "long": 60}
        self.min_periods = min_periods
        self.annualization_factor = annualization_factor

    @property
    def name(self) -> str:
        return "volatility"

    def extract(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract volatility features.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with a return column.

        Returns
        -------
        pd.DataFrame
            Copy of `df` with volatility features added.
        """
        df = df.copy()

        return_col = self._get_return_column(df)
        if return_col is None:
            return df

        for name, window in self.windows.items():
            col_name = f"volatility_{name}"
            df[col_name] = df[return_col].rolling(window=window, min_periods=self.min_periods).std()

            df[f"{col_name}_ann"] = df[col_name] * np.sqrt(self.annualization_factor)

        df["realized_variance"] = df[return_col] ** 2

        high_col = self._find_column(df, ["price_h", "high"])
        low_col = self._find_column(df, ["price_l", "low"])
        if high_col and low_col:
            df["parkinson_vol"] = self._parkinson_volatility(df[high_col], df[low_col])
            df["price_range"] = df[high_col] - df[low_col]

        return df

    def _get_return_column(self, df: pd.DataFrame) -> str | None:
        """Return the first of pct_return, log_return and return present, or None."""
        candidates = ["pct_return", "log_return", "return"]
        for col in candidates:
            if col in df.columns:
                return col
        return None

    def _find_column(self, df: pd.DataFrame, candidates: list[str]) -> str | None:
        """Find first matching column."""
        for col in candidates:
            if col in df.columns:
                return col
        return None

    def _parkinson_volatility(self, high: pd.Series, low: pd.Series, window: int = 20) -> pd.Series:
        """
        Compute the Parkinson high-low volatility over `window` rows.

        sqrt(mean(ln(H / L)^2) / (4 ln 2)). A zero low price or a
        non-positive high/low ratio gives NaN.
        """
        safe_low = low.replace(0, np.nan)
        ratio = high / safe_low
        ratio = ratio.where(ratio > 0, np.nan)

        log_hl = np.log(ratio) ** 2
        factor = 1 / (4 * np.log(2))
        return np.sqrt(factor * log_hl.rolling(window=window).mean())


class LiquidityFeatures(FeatureExtractor):
    """
    Trading volume features.

    Adds volume_ma (v̄_t), volume_std and volume_zscore (z^v_t of Eq. 6, set
    to 0 where volume_std is 0 or undefined) over `volume_ma_window` rows,
    and cumulative_volume, volume_surge (v_t / v̄_t), avg_trade_size (when
    trade_count exists) and log_volume (log(1 + v_t)).

    Parameters
    ----------
    volume_ma_window : int, default 20
        Rolling window in rows.
    """

    def __init__(self, volume_ma_window: int = 20):
        self.volume_ma_window = volume_ma_window

    @property
    def name(self) -> str:
        return "liquidity"

    def extract(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract liquidity features.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with a volume column.

        Returns
        -------
        pd.DataFrame
            Copy of `df` with volume features added.
        """
        df = df.copy()

        if "volume" not in df.columns:
            return df

        df["volume_ma"] = df["volume"].rolling(window=self.volume_ma_window, min_periods=1).mean()

        df["volume_std"] = df["volume"].rolling(window=self.volume_ma_window, min_periods=1).std()

        df["volume_zscore"] = np.where(
            df["volume_std"] > 0,
            (df["volume"] - df["volume_ma"]) / df["volume_std"],
            0,
        )

        df["cumulative_volume"] = df["volume"].cumsum()

        df["volume_surge"] = df["volume"] / df["volume_ma"].replace(0, np.nan)

        if "trade_count" in df.columns:
            df["avg_trade_size"] = np.where(
                df["trade_count"] > 0,
                df["volume"] / df["trade_count"],
                np.nan,
            )

        df["log_volume"] = np.log1p(df["volume"])

        return df


class SpreadFeatures(FeatureExtractor):
    """
    Bid-ask spread features.

    Adds spread (s_t of Eq. 3), midpoint (m_t of Eq. 2), spread_pct (s̃_t of
    Eq. 3, NaN where the midpoint is not positive), spread_bps when
    `basis_points` is True, spread_ma (20-row rolling mean of spread),
    spread_tightening (first difference of spread, negative when the spread
    narrows) and effective_spread.

    Parameters
    ----------
    basis_points : bool, default True
        Also add spread_pct in basis points as spread_bps.
    """

    def __init__(self, basis_points: bool = True):
        self.basis_points = basis_points

    @property
    def name(self) -> str:
        return "spread"

    def extract(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract spread features.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with best bid and ask columns.

        Returns
        -------
        pd.DataFrame
            Copy of `df` with spread features added.
        """
        df = df.copy()

        bid_col = self._find_column(df, ["yes_bid_c", "bid", "bid_price"])
        ask_col = self._find_column(df, ["yes_ask_c", "ask", "ask_price"])

        if bid_col is None or ask_col is None:
            return df

        bid = df[bid_col]
        ask = df[ask_col]

        df["spread"] = ask - bid
        df["midpoint"] = (bid + ask) / 2

        df["spread_pct"] = np.where(
            df["midpoint"] > 0,
            df["spread"] / df["midpoint"],
            np.nan,
        )

        if self.basis_points:
            df["spread_bps"] = df["spread_pct"] * 10000

        df["spread_ma"] = df["spread"].rolling(window=20, min_periods=1).mean()

        df["spread_tightening"] = df["spread"].diff()

        df["effective_spread"] = self._compute_effective_spread(df, bid_col, ask_col)

        return df

    def _find_column(self, df: pd.DataFrame, candidates: list[str]) -> str | None:
        """Find first matching column."""
        for col in candidates:
            if col in df.columns:
                return col
        return None

    def _compute_effective_spread(self, df: pd.DataFrame, bid_col: str, ask_col: str) -> pd.Series:
        """
        Compute 2 |p_t - m_t|, with p_t the last trade price; NaN if absent.
        """
        price_col = self._find_column(df, ["price_c", "price", "close"])
        if price_col is None:
            return pd.Series(np.nan, index=df.index)

        midpoint = (df[bid_col] + df[ask_col]) / 2
        return 2 * (df[price_col] - midpoint).abs()


class DepthFeatures(FeatureExtractor):
    """
    Bid and ask range features.

    Adds bid_range and ask_range (within-minute high minus low of the best
    bid and ask), book_thinning (their mean) and depth_resilience (see
    compute_depth_resilience). The data report only the best quotes, so
    these are top-of-book proxies, not measures of order book depth.
    """

    @property
    def name(self) -> str:
        return "depth"

    def extract(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract depth features.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with best bid and ask high and low columns, and spread.

        Returns
        -------
        pd.DataFrame
            Copy of `df` with range features added.
        """
        df = df.copy()

        bid_h = self._find_column(df, ["yes_bid_h", "bid_high"])
        bid_l = self._find_column(df, ["yes_bid_l", "bid_low"])
        ask_h = self._find_column(df, ["yes_ask_h", "ask_high"])
        ask_l = self._find_column(df, ["yes_ask_l", "ask_low"])

        if bid_h and bid_l:
            df["bid_range"] = df[bid_h] - df[bid_l]

        if ask_h and ask_l:
            df["ask_range"] = df[ask_h] - df[ask_l]

        if bid_h and bid_l and ask_h and ask_l:
            df["book_thinning"] = (df["bid_range"] + df["ask_range"]) / 2

        if "spread" in df.columns:
            df["depth_resilience"] = compute_depth_resilience(df)

        return df

    def _find_column(self, df: pd.DataFrame, candidates: list[str]) -> str | None:
        """Find first matching column."""
        for col in candidates:
            if col in df.columns:
                return col
        return None


class LifecycleFeatures(FeatureExtractor):
    """
    Lifecycle position (Section 2.3).

    Wraps src.utils.time_binning.compute_lifecycle_features. Times left as
    None are taken from the data, so by default listing and resolution are
    the first and last rows, as in Section 2.3.

    Parameters
    ----------
    listing_time, settlement_time : datetime | None
        t_list and t_res, passed to compute_lifecycle_features.
    """

    def __init__(
        self,
        listing_time: datetime | None = None,
        settlement_time: datetime | None = None,
    ):
        self.listing_time = listing_time
        self.settlement_time = settlement_time

    @property
    def name(self) -> str:
        return "lifecycle"

    def extract(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract lifecycle features.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with a DatetimeIndex.

        Returns
        -------
        pd.DataFrame
            Copy of `df` without rows after settlement, with tsl_hours
            (hours since listing), tts_hours (hours to settlement),
            lifecycle_ratio (ℓ_t of Eq. 1, from 0 at listing to 1 at
            settlement) and lifecycle_phase (early, ramp_up, middle, late
            and resolution, split at 0.05, 0.20, 0.80 and 0.95).
        """
        listing = self.listing_time
        settlement = self.settlement_time
        if isinstance(listing, datetime):
            listing = pd.Timestamp(listing)
        if isinstance(settlement, datetime):
            settlement = pd.Timestamp(settlement)

        return _compute_lifecycle_features(df, listing_time=listing, settlement_time=settlement)


class MicrostructureRegimeFeatures(FeatureExtractor):
    """
    Microstructure state of each observation (Section 3.2).

    Keyword arguments are passed to
    src.microstructure.regimes.compute_microstructure_regime, which documents
    them; omitted thresholds take its defaults, the paper's baseline values.
    """

    def __init__(self, **thresholds: float):
        self.thresholds = thresholds

    @property
    def name(self) -> str:
        return "microstructure_regime"

    def extract(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Classify each observation into a microstructure state.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with pct_return, volume, spread_pct and lifecycle_ratio.

        Returns
        -------
        pd.DataFrame
            Output of compute_microstructure_regime.
        """
        return _compute_microstructure_regime(df, **self.thresholds)


class FeatureEngineer:
    """
    Runs the feature extractors, in order, on each contract.

    The order matters: the microstructure state uses columns added by the
    return, spread and lifecycle extractors.

    Parameters
    ----------
    config : ELTRConfig | None
        Platform configuration. Uses the global configuration if None.
    """

    def __init__(self, config: ELTRConfig | None = None):
        self.config = config or get_config()
        self.feature_config = self.config.features

        self.extractors: list[FeatureExtractor] = [
            ReturnFeatures(),
            VolatilityFeatures(
                windows={
                    "short": self.feature_config.rolling_windows.short,
                    "medium": self.feature_config.rolling_windows.medium,
                    "long": self.feature_config.rolling_windows.long,
                },
                min_periods=self.feature_config.volatility.min_periods,
                annualization_factor=self.feature_config.volatility.annualization_factor,
            ),
            LiquidityFeatures(
                volume_ma_window=self.feature_config.liquidity.volume_ma_window,
            ),
            SpreadFeatures(
                basis_points=self.feature_config.spread.basis_points,
            ),
            DepthFeatures(),
            LifecycleFeatures(),
            MicrostructureRegimeFeatures(
                **asdict(self.config.microstructure.regime_classification)
            ),
        ]

    def engineer_features(self, contract: ContractTimeseries) -> ContractTimeseries:
        """
        Compute features for one contract.

        The data are first resampled to one-minute intervals, so that each
        rolling window spans a fixed time and irregular sampling cannot
        produce spurious Volatility Bursts. If resampling or an extractor
        raises, a warning is logged and that step is skipped.

        Parameters
        ----------
        contract : ContractTimeseries
            Contract to process.

        Returns
        -------
        ContractTimeseries
            Contract with engineered features.
        """
        df = contract.data.copy()

        try:
            df = resample_to_1min(df)
        except Exception as e:
            logger.warning(
                f"Resampling failed for {contract.contract_id}: {e}. Proceeding with original data."
            )

        for extractor in self.extractors:
            try:
                df = extractor.extract(df)
            except Exception as e:
                logger.warning(
                    f"Feature extraction failed for {contract.contract_id} ({extractor.name}): {e}"
                )

        return ContractTimeseries(
            contract_id=contract.contract_id,
            category=contract.category,
            data=df,
            metadata=contract.metadata,
            frequency=contract.frequency,
        )

    def engineer_dataset(self, dataset: MarketDataset) -> MarketDataset:
        """
        Compute features for every contract in a dataset.

        Parameters
        ----------
        dataset : MarketDataset
            Dataset to process.

        Returns
        -------
        MarketDataset
            Dataset with engineered features.
        """
        logger.info(f"Engineering features for {len(dataset)} contracts")

        featured_dataset = MarketDataset(metadata=dataset.metadata)

        for contract in dataset:
            featured_contract = self.engineer_features(contract)
            featured_dataset.add(featured_contract)

        logger.info("Feature engineering complete")
        return featured_dataset
