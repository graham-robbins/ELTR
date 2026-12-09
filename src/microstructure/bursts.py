"""
Volume and volatility surge detection.

Definitions:
    Volume Surge: (v_t - mean_W(v)) / std_W(v) > threshold
    Volatility Surge: (|r_t| - mean_W(|r|)) / std_W(|r|) > threshold

    mean_W and std_W are trailing rolling statistics over W rows (default 30)
    that include row t and need at least 5 values; the default threshold is
    2.0. A zero rolling standard deviation gives no surge.

Surge counts enter the per-contract summary (analysis.py). They are not the
Active Information and Volatility Burst states of regimes.py, which use
W = 20 and the thresholds of Eqs. 11 and 12.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SurgeEvent:
    """
    One observation whose z-score exceeds the surge threshold.

    Attributes
    ----------
    contract_id : str
    timestamp : pd.Timestamp
    surge_type : str
        "volume" or "volatility".
    magnitude : float
        The z-score.
    baseline : float
        The rolling mean at `timestamp`.
    duration_minutes : int | None
        Not set by the detectors in this module.
    """

    contract_id: str
    timestamp: pd.Timestamp
    surge_type: str
    magnitude: float
    baseline: float
    duration_minutes: int | None = None


def detect_volume_surges(
    df: pd.DataFrame,
    contract_id: str,
    threshold: float = 2.0,
    lookback_window: int = 30,
) -> list[SurgeEvent]:
    """
    Detect volume surges.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a volume column. Zero-volume minutes count in the
        rolling statistics.
    contract_id : str
        Contract identifier stored on each event.
    threshold : float, default 2.0
        Z-score threshold.
    lookback_window : int, default 30
        Rolling window in rows.

    Returns
    -------
    list[SurgeEvent]
        One event per surge observation; empty without a volume column.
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
    Detect volatility surges.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with abs_return, pct_return or log_return; the first
        present, in that order, is used.
    contract_id : str
        Contract identifier stored on each event.
    threshold : float, default 2.0
        Z-score threshold.
    lookback_window : int, default 30
        Rolling window in rows.

    Returns
    -------
    list[SurgeEvent]
        One event per surge observation; empty without a return column.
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
