"""
Depth and liquidity resilience measures.

Definitions:
    Depth Resilience:
        R_t = N_negative / (N_positive + N_negative)  over window W (default W=10)
        where:
            Δspread_t = spread_t - spread_{t-1}
            N_negative = count(Δspread < 0) in window
            N_positive = count(Δspread > 0) in window
        Returns NaN if window has fewer than 2 observations or all changes are zero.
        Range: [0, 1] where 1 = all spread changes were decreases (high resilience).

    Liquidity Resilience (Shock-Recovery):
        Shock event: spread_t > Q_{0.95}(spread) AND spread_{t-1} <= Q_{0.95}(spread)
        where Q_p denotes the p-th quantile computed over the full spread series.
        Median baseline: M = median(spread) computed over full series.
        Recovery: first timestamp t' in [t, t + 30 min] where spread_{t'} <= M.
        Recovery time: (t' - t) in minutes.
        Shocks without recovery within window are excluded from recovery time statistics.

    Recovery Rate:
        recovery_rate = |{shocks with recovery}| / |{all shocks}|
        A shock is considered recovered if any observation within recovery_window_minutes
        satisfies spread <= median_spread. If shock_count = 0, recovery_rate = 1.0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_depth_resilience(
    df: pd.DataFrame,
    window: int = 10,
) -> pd.Series:
    """
    Compute depth resilience metric.

    Definition:
        Δspread_t = spread_t - spread_{t-1}
        For each rolling window of size W (default 10):
            N_positive = |{i : Δspread_i > 0}|  (spread increases)
            N_negative = |{i : Δspread_i < 0}|  (spread decreases)
            R_t = N_negative / (N_positive + N_negative)

        Edge cases:
            - If window contains fewer than 2 observations: R_t = NaN
            - If N_positive + N_negative = 0 (all changes are exactly zero): R_t = NaN
            - If spread column missing: returns Series of NaN

        Range: [0, 1]
        Interpretation: proportion of spread changes that were decreases (tightening).
        Higher values indicate the spread tends to decrease more often than increase,
        suggesting faster recovery from widening. This is a statistical proxy for
        resilience, not a direct measure of order book depth recovery.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with spread data.
    window : int
        Analysis window.

    Returns
    -------
    pd.Series
        Depth resilience scores (0 to 1).
    """
    if "spread" not in df.columns:
        return pd.Series(np.nan, index=df.index)

    spread_change = df["spread"].diff()

    def recovery_rate(x):
        if len(x) < 2:
            return np.nan
        positive = (x > 0).sum()
        negative = (x < 0).sum()
        total = positive + negative
        if total == 0:
            return np.nan
        return negative / total

    return spread_change.rolling(window=window).apply(recovery_rate, raw=False)


def compute_liquidity_resilience(
    df: pd.DataFrame,
    shock_threshold_quantile: float = 0.95,
    recovery_window_minutes: int = 30,
) -> dict[str, float]:
    """
    Compute liquidity resilience via spread-shock recovery time.

    Definition:
        Let S = {spread_t} be the spread time series.
        Q_p = p-th quantile of S (computed over full series)
        M = median(S) (computed over full series)

        Shock threshold: τ = Q_{shock_threshold_quantile} (default Q_{0.95})

        Shock onset detection:
            shock_t = True if (spread_t > τ) AND (spread_{t-1} <= τ)
            This identifies transitions into the shocked state, not all shocked observations.

        Recovery detection:
            For each shock onset at time t, examine window [t, t + recovery_window_minutes].
            Recovery occurs at first t' in window where spread_{t'} <= M.
            Recovery time = (t' - t) converted to minutes.
            If no such t' exists within window, shock is considered unrecovered.

        Output metrics:
            shock_count = total number of shock onset events
            median_recovery_minutes = median of recovery times (excluding unrecovered)
            mean_recovery_minutes = mean of recovery times (excluding unrecovered)
            recovery_rate = (# recovered shocks) / shock_count

        Edge cases:
            - If len(df) < 20 or spread column missing: returns zeros/NaN
            - If shock_count = 0: recovery_rate = 1.0 (perfect resilience by convention)
            - Shocks with < 2 observations in window are skipped

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with spread and DatetimeIndex.
    shock_threshold_quantile : float
        Quantile threshold for shock detection (default 0.95).
    recovery_window_minutes : int
        Maximum window to measure recovery (default 30).

    Returns
    -------
    dict[str, float]
        Recovery metrics:
        - shock_count: Number of detected shock events
        - median_recovery_minutes: Median time to recover
        - mean_recovery_minutes: Mean recovery time
        - recovery_rate: Proportion of shocks that recovered (0-1)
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

    # Identify shock events
    shock_mask = spread > shock_threshold
    shock_starts = shock_mask & ~shock_mask.shift(1, fill_value=False)
    shock_indices = df.index[shock_starts]

    if len(shock_indices) == 0:
        return {
            "shock_count": 0,
            "median_recovery_minutes": np.nan,
            "mean_recovery_minutes": np.nan,
            "recovery_rate": 1.0,  # No shocks = perfect resilience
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
