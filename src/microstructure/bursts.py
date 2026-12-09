"""
Volume and volatility surge detection.

Definitions:
    Volume Surge:
        z_score = (volume - rolling_mean) / rolling_std
        surge = z_score > threshold (default 2.0)

        Uses 30-period rolling window with min_periods=5. Threshold of 2.0
        corresponds to approximately 2 standard deviations, capturing
        statistically unusual volume events (~2.3% of observations under
        normality assumption).

    Volatility Surge:
        z_score = (|return| - rolling_mean_volatility) / rolling_std
        surge = z_score > threshold

        Uses absolute returns (abs_return, pct_return, or log_return in
        priority order). Same z-score framework as volume surges.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SurgeEvent:
    """
    Container for detected surge events.

    A surge is detected when a metric's z-score exceeds the threshold.
    Magnitude is the z-score value. Baseline is the rolling mean at
    the time of detection.
    """

    contract_id: str
    timestamp: pd.Timestamp
    surge_type: str  # "volume" or "volatility"
    magnitude: float  # z-score magnitude
    baseline: float  # rolling mean at surge time
    duration_minutes: int | None = None


def detect_volume_surges(
    df: pd.DataFrame,
    contract_id: str,
    threshold: float = 2.0,
    lookback_window: int = 30,
) -> list[SurgeEvent]:
    """
    Detect volume surge events.

    Definition:
        Volume Surge = observations where volume z-score > threshold
        z_score = (volume - rolling_mean) / rolling_std

        Uses 30-period rolling window with min_periods=5. Zero volume
        periods are included in rolling calculations. Default threshold
        of 2.0 captures approximately 2-sigma events.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with volume data.
    contract_id : str
        Contract identifier.
    threshold : float
        Z-score threshold for surge detection (default 2.0).
    lookback_window : int
        Rolling window size (default 30).

    Returns
    -------
    list[SurgeEvent]
        Detected surge events.
    """
    if "volume" not in df.columns:
        return []

    volume = df["volume"]
    rolling_mean = volume.rolling(window=lookback_window, min_periods=5).mean()
    rolling_std = volume.rolling(window=lookback_window, min_periods=5).std()

    zscore = (volume - rolling_mean) / rolling_std.replace(0, np.nan)

    surge_mask = zscore > threshold
    surges = []

    for idx in df.index[surge_mask]:
        surges.append(
            SurgeEvent(
                contract_id=contract_id,
                timestamp=idx,
                surge_type="volume",
                magnitude=float(zscore.loc[idx]),
                baseline=float(rolling_mean.loc[idx]),
            )
        )

    return surges


def detect_volatility_surges(
    df: pd.DataFrame,
    contract_id: str,
    threshold: float = 2.0,
    lookback_window: int = 30,
) -> list[SurgeEvent]:
    """
    Detect volatility surge events.

    Definition:
        Volatility Surge = observations where |return| z-score > threshold

        Uses absolute returns, checking for abs_return, pct_return, or
        log_return columns in priority order. Same z-score framework as
        volume surges with default 2.0 threshold for ~2-sigma events.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with return data.
    contract_id : str
        Contract identifier.
    threshold : float
        Z-score threshold for surge detection.
    lookback_window : int
        Rolling window size.

    Returns
    -------
    list[SurgeEvent]
        Detected surge events.
    """
    return_col = None
    for col in ["abs_return", "pct_return", "log_return"]:
        if col in df.columns:
            return_col = col
            break

    if return_col is None:
        return []

    returns = df[return_col].abs() if return_col != "abs_return" else df[return_col]
    rolling_mean = returns.rolling(window=lookback_window, min_periods=5).mean()
    rolling_std = returns.rolling(window=lookback_window, min_periods=5).std()

    zscore = (returns - rolling_mean) / rolling_std.replace(0, np.nan)

    surge_mask = zscore > threshold
    surges = []

    for idx in df.index[surge_mask]:
        if pd.isna(zscore.loc[idx]):
            continue
        surges.append(
            SurgeEvent(
                contract_id=contract_id,
                timestamp=idx,
                surge_type="volatility",
                magnitude=float(zscore.loc[idx]),
                baseline=float(rolling_mean.loc[idx]),
            )
        )

    return surges
