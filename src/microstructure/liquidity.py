"""
Depth and liquidity resilience measures.

Definitions:
    Depth Resilience:
        R_t = N_neg / (N_pos + N_neg) over the last W spread changes
        Δs_t = s_t - s_{t-1} (default W = 10), where N_neg and N_pos count
        decreases and increases. R_t lies in [0, 1]; 1 means every nonzero
        change in the window was a decrease.

    Liquidity Resilience:
        A shock starts at t when s_t > τ and s_{t-1} is not above τ, where
        τ = Q_0.95(s) over the whole series by default. The shock recovers at
        the first t' in [t, t + 30 min] (default window) with
        s_{t'} <= median(s); its recovery time is t' - t in minutes.
        recovery_rate is the share of shocks that recover.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_depth_resilience(
    df: pd.DataFrame,
    window: int = 10,
) -> pd.Series:
    """
    Compute the rolling share of spread changes that are decreases.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a spread column.
    window : int, default 10
        Number of spread changes in each window.

    Returns
    -------
    pd.Series
        R_t in [0, 1]. NaN where the window has a missing spread change or
        no nonzero change, and everywhere if there is no spread column.

    Notes
    -----
    High values mean the spread narrows more often than it widens. This is
    a statistical proxy for resilience, not a measure of order book depth.
    """
    if "spread" not in df.columns:
        return pd.Series(np.nan, index=df.index)

    spread_change = df["spread"].diff()
    complete = spread_change.notna().astype(float).rolling(window=window).sum() == window
    negative = (spread_change < 0).astype(float).rolling(window=window).sum()
    total = (spread_change != 0).astype(float).rolling(window=window).sum()
    return (negative / total).where(complete & (total > 0))


def compute_liquidity_resilience(
    df: pd.DataFrame,
    shock_threshold_quantile: float = 0.95,
    recovery_window_minutes: int = 30,
) -> dict[str, float]:
    """
    Compute how quickly the spread returns to its median after a shock.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a spread column and a DatetimeIndex.
    shock_threshold_quantile : float, default 0.95
        Quantile of the spread that sets the shock threshold τ.
    recovery_window_minutes : int, default 30
        Time allowed for recovery after each shock onset.

    Returns
    -------
    dict[str, float]
        shock_count, the number of shock onsets; median_recovery_minutes and
        mean_recovery_minutes over the shocks that recovered; recovery_rate,
        the share of shocks that recovered.

    Notes
    -----
    With fewer than 20 rows or no spread column, shock_count is 0 and the
    other values are NaN. With no shocks, recovery_rate is 1.0 by
    convention. A shock with fewer than 2 observations in its window counts
    as unrecovered.
    """
    if "spread" not in df.columns or len(df) < 20:
        return {
            "shock_count": 0,
            "median_recovery_minutes": np.nan,
            "mean_recovery_minutes": np.nan,
            "recovery_rate": np.nan,
        }

    spread = df["spread"]
    median_spread = spread.median()
    shock_threshold = spread.quantile(shock_threshold_quantile)

    shock_mask = spread > shock_threshold
    shock_starts = shock_mask & ~shock_mask.shift(1, fill_value=False)
    shock_indices = df.index[shock_starts]

    if len(shock_indices) == 0:
        return {
            "shock_count": 0,
            "median_recovery_minutes": np.nan,
            "mean_recovery_minutes": np.nan,
            "recovery_rate": 1.0,
        }

    recovery_times = []

    for shock_time in shock_indices:
        window_end = shock_time + pd.Timedelta(minutes=recovery_window_minutes)
        window_data = spread.loc[shock_time:window_end]

        if len(window_data) < 2:
            continue

        recovered_mask = window_data <= median_spread
        if recovered_mask.any():
            recovery_idx = window_data.index[recovered_mask][0]
            recovery_minutes = (recovery_idx - shock_time).total_seconds() / 60
            recovery_times.append(recovery_minutes)

    shock_count = len(shock_indices)
    recovery_rate = len(recovery_times) / shock_count if shock_count > 0 else np.nan

    return {
        "shock_count": shock_count,
        "median_recovery_minutes": np.median(recovery_times) if recovery_times else np.nan,
        "mean_recovery_minutes": np.mean(recovery_times) if recovery_times else np.nan,
        "recovery_rate": recovery_rate,
    }
