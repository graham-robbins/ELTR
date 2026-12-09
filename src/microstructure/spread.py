"""
Spread statistics for the per-contract microstructure summary.

Definitions:
    Spread Collapse Slope: OLS slope of log(s_t) on ℓ_t, so a negative value
        means the spread narrows proportionally over the lifecycle.

    Spread Percentiles: the 10th, 25th, 50th, 75th and 90th percentiles of
        s_t by default.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_spread_collapse_slope(
    df: pd.DataFrame,
    lifecycle_col: str = "lifecycle_ratio",
) -> dict[str, float]:
    """
    Compute the OLS slope of log(spread) on the lifecycle ratio.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with spread and lifecycle columns.
    lifecycle_col : str, default "lifecycle_ratio"
        Lifecycle column name.

    Returns
    -------
    dict[str, float]
        {"spread_collapse_slope": slope}. The slope is NaN if either column
        is missing, fewer than 10 rows are valid (finite lifecycle value,
        finite positive spread) or the lifecycle values are constant.

    Notes
    -----
    With more than 200 valid rows, the fit uses 200 of them evenly spaced
    by position.
    """
    if "spread" not in df.columns or lifecycle_col not in df.columns:
        return {"spread_collapse_slope": np.nan}

    spread = df["spread"].to_numpy()
    lifecycle = df[lifecycle_col].to_numpy()

    valid = np.isfinite(spread) & np.isfinite(lifecycle) & (spread > 0)
    spread = spread[valid]
    lifecycle = lifecycle[valid]

    if len(spread) < 10:
        return {"spread_collapse_slope": np.nan}

    N = 200
    if len(spread) > N:
        idx = np.linspace(0, len(spread) - 1, N).astype(int)
        spread = spread[idx]
        lifecycle = lifecycle[idx]

    log_spread = np.log(spread)

    den = np.var(lifecycle)
    if den == 0:
        return {"spread_collapse_slope": np.nan}

    num = np.cov(lifecycle, log_spread, bias=True)[0, 1]
    return {"spread_collapse_slope": num / den}


def compute_spread_percentiles(
    df: pd.DataFrame,
    percentiles: list[float] | None = None,
) -> dict[str, float]:
    """
    Compute percentiles of the spread, ignoring missing values.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a spread column.
    percentiles : list[float] | None
        Quantile levels in [0, 1]. Defaults to [0.1, 0.25, 0.5, 0.75, 0.9].

    Returns
    -------
    dict[str, float]
        spread_p{100 * level} for each level; empty without a spread column.
    """
    if "spread" not in df.columns:
        return {}

    if percentiles is None:
        percentiles = [0.1, 0.25, 0.5, 0.75, 0.9]

    spread = df["spread"].dropna()
    result = {}

    for p in percentiles:
        result[f"spread_p{int(p * 100)}"] = spread.quantile(p)

    return result
