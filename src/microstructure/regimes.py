"""
Microstructure state classification.

Definitions:
    Inputs (Section 3.1): midprice returns r_t (Eq. 4), rolling volume mean
    v̄_t and rolling volatility σ̂_t = mean(|r|) over W = 20 minutes (Eq. 5),
    volume surprise z^v_t (Eq. 6), relative spread s̃_t (Eq. 3) and lifecycle
    position ℓ_t (Eq. 1).

    Microstructure States (Section 3.2):
        FROZEN: v_t = 0 OR v_t < θ_F * v̄_t, θ_F = 0.10 (Eq. 8)
            No meaningful trading activity; price discovery stalled.
        VOLATILITY_BURST: |r_t| > κσ̂_t AND v_t > λv̄_t, κ = 2.5, λ = 1.5 (Eq. 12)
            Sharp price movement with elevated volume; information shock.
        RESOLUTION_DRIFT: ℓ_t > 0.90 AND s̃_t <= max(q_0.05(s̃), 0.05)
                          AND v_t <= q_0.25(v) AND σ̂_t <= q_0.25(σ̂) (Eq. 13)
            Quantiles are taken per contract over minutes with v_t > 0, the
            only minutes that can reach this state.
            Late-stage quiet trading as uncertainty collapses near resolution.
        ACTIVE_INFORMATION: z^v_t > θ_A, θ_A = 1.5 (Eq. 11)
            Elevated trading activity consistent with information arrival.
        THIN: s̃_t > θ_T, θ_T = 0.15 (Eq. 9)
            Wide spreads; liquidity scarce, execution costly.
        BASELINE: residual state when no other conditions apply (Eq. 10)

    Priority Ordering (Section 3.3, Eq. 14):
        FROZEN > VOLATILITY_BURST > RESOLUTION_DRIFT > ACTIVE_INFORMATION > THIN > BASELINE

    Transition matrices and regime entropy are computed from the classified
    states in src/utils/export.py.
"""

from __future__ import annotations

from enum import Enum, auto

import numpy as np
import pandas as pd


class MicrostructureState(Enum):
    """
    Microstructure regime state classification (Section 3.2).

    States are assigned with the following priority (Section 3.3, Eq. 14):
    FROZEN > VOLATILITY_BURST > RESOLUTION_DRIFT > ACTIVE_INFORMATION > THIN > BASELINE

    See module docstring for threshold definitions and equation references.
    """

    FROZEN = auto()
    THIN = auto()
    BASELINE = auto()
    ACTIVE_INFORMATION = auto()
    VOLATILITY_BURST = auto()
    RESOLUTION_DRIFT = auto()
    UNKNOWN = auto()


def compute_microstructure_regime(
    df: pd.DataFrame,
    frozen_volume_threshold: float = 0.1,
    thin_spread_threshold: float = 0.15,
    active_volume_zscore: float = 1.5,
    burst_volatility_k: float = 2.5,
    burst_volume_multiplier: float = 1.5,
    resolution_lifecycle_threshold: float = 0.90,
    resolution_spread_threshold: float = 0.05,
    resolution_volume_quantile: float = 0.25,
    resolution_volatility_quantile: float = 0.25,
    rolling_window: int = 20,
) -> pd.DataFrame:
    """
    Classify microstructure state for each observation (Section 3.2).

    Definition:
        Rule-based classification using RAW (non-normalized) values.
        Priority ordering per Section 3.3, Eq. 14:
            FROZEN > VOLATILITY_BURST > RESOLUTION_DRIFT > ACTIVE_INFORMATION > THIN > BASELINE

        FROZEN is evaluated last but has highest priority (overwrites all).
        See module docstring for threshold definitions and equation references.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with volume, spread, and volatility features.
    frozen_volume_threshold : float
        Volume threshold for FROZEN state (default 0.1).
    thin_spread_threshold : float
        Spread percentage threshold for THIN state (default 0.15).
    active_volume_zscore : float
        Volume z-score threshold for ACTIVE_INFORMATION (default 1.5).
    burst_volatility_k : float
        Volatility multiplier for VOLATILITY_BURST (default 2.5).
    burst_volume_multiplier : float
        Volume multiplier for VOLATILITY_BURST (default 1.5).
    resolution_lifecycle_threshold : float
        Lifecycle ratio threshold for RESOLUTION_DRIFT (default 0.90).
    resolution_spread_threshold : float
        Spread threshold for RESOLUTION_DRIFT (default 0.05).
    resolution_volume_quantile : float
        Volume quantile for RESOLUTION_DRIFT (default 0.25).
    resolution_volatility_quantile : float
        Volatility quantile for RESOLUTION_DRIFT (default 0.25).
    rolling_window : int
        Rolling window for baseline computation (default 20).

    Returns
    -------
    pd.DataFrame
        DataFrame with microstructure_state, microstructure_state_name,
        regime_transition and rolling_volatility (σ̂_t) columns.
    """
    df = df.copy()
    states = pd.Series(MicrostructureState.BASELINE.value, index=df.index)

    # Compute raw rolling metrics
    raw_rolling_volatility = None
    raw_rolling_volume = None

    if "pct_return" in df.columns:
        raw_rolling_volatility = (
            df["pct_return"].abs().rolling(window=rolling_window, min_periods=3).mean()
        )
        df["rolling_volatility"] = raw_rolling_volatility

    if "volume" in df.columns:
        raw_rolling_volume = df["volume"].rolling(window=rolling_window, min_periods=1).mean()

    # Volatility burst detection (Section 3.2, Eq. 12)
    if raw_rolling_volatility is not None and "pct_return" in df.columns:
        abs_return = df["pct_return"].abs()
        volatility_condition = abs_return > (burst_volatility_k * raw_rolling_volatility)

        if raw_rolling_volume is not None:
            volume_condition = df["volume"] > (raw_rolling_volume * burst_volume_multiplier)
            burst_mask = volatility_condition & volume_condition
        else:
            burst_mask = volatility_condition

        states[burst_mask] = MicrostructureState.VOLATILITY_BURST.value

    # Active information arrival (Section 3.2, Eq. 11)
    if raw_rolling_volume is not None and "volume" in df.columns:
        vol_std = df["volume"].rolling(window=rolling_window, min_periods=1).std()
        vol_zscore = np.where(
            vol_std > 0,
            (df["volume"] - raw_rolling_volume) / vol_std,
            0,
        )
        active_volume_mask = vol_zscore > active_volume_zscore
        active_info_mask = active_volume_mask & (states == MicrostructureState.BASELINE.value)
        states[active_info_mask] = MicrostructureState.ACTIVE_INFORMATION.value

    # Resolution drift (Section 3.2, Eq. 13). Zero-volume minutes are FROZEN,
    # so the quantiles are taken over the minutes with positive volume.
    if "lifecycle_ratio" in df.columns:
        traded = df["volume"] > 0 if "volume" in df.columns else pd.Series(True, index=df.index)
        resolution_mask = df["lifecycle_ratio"] > resolution_lifecycle_threshold

        if "spread_pct" in df.columns:
            spread_threshold = df.loc[traded, "spread_pct"].quantile(resolution_spread_threshold)
            resolution_mask &= df["spread_pct"] <= max(spread_threshold, 0.05)

        if "volume" in df.columns:
            volume_threshold = df.loc[traded, "volume"].quantile(resolution_volume_quantile)
            resolution_mask &= df["volume"] <= volume_threshold

        if raw_rolling_volatility is not None:
            vol_threshold = raw_rolling_volatility[traded].quantile(resolution_volatility_quantile)
            resolution_mask &= raw_rolling_volatility <= vol_threshold

        # Priority: only assign if not already VOLATILITY_BURST (Section 3.3)
        resolution_mask &= states != MicrostructureState.VOLATILITY_BURST.value
        states[resolution_mask] = MicrostructureState.RESOLUTION_DRIFT.value

    # Thin market (Section 3.2, Eq. 9)
    if "spread_pct" in df.columns:
        thin_mask = df["spread_pct"] > thin_spread_threshold
        thin_mask = thin_mask & (states == MicrostructureState.BASELINE.value)
        states[thin_mask] = MicrostructureState.THIN.value

    # Frozen market: v_t = 0 OR v_t < θ_F * v̄_t (Eq. 8)
    if raw_rolling_volume is not None:
        frozen_mask = (df["volume"] == 0) | (
            df["volume"] < raw_rolling_volume * frozen_volume_threshold
        )
        states[frozen_mask] = MicrostructureState.FROZEN.value

    df["microstructure_state"] = states
    df["microstructure_state_name"] = df["microstructure_state"].map(
        {
            MicrostructureState.FROZEN.value: "frozen",
            MicrostructureState.THIN.value: "thin",
            MicrostructureState.BASELINE.value: "baseline",
            MicrostructureState.ACTIVE_INFORMATION.value: "active_info",
            MicrostructureState.VOLATILITY_BURST.value: "volatility_burst",
            MicrostructureState.RESOLUTION_DRIFT.value: "resolution_drift",
            MicrostructureState.UNKNOWN.value: "unknown",
        }
    )
    df["regime_transition"] = (
        df["microstructure_state"] != df["microstructure_state"].shift(1)
    ).astype(int)

    return df
