"""
Spread summary statistics used in the per-contract microstructure summary.

Definitions:
    Spread Collapse Slope = OLS coefficient of log(spread) on lifecycle_ratio
        Log transform captures proportional spread tightening. Requires at
        least 10 observations with spread > 0; longer series are sampled at
        200 evenly spaced points.

    Spread Percentiles = quantiles of the spread series (default 10, 25, 50,
        75 and 90).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_spread_collapse_slope(
    df: pd.DataFrame,
    lifecycle_col: str = "lifecycle_ratio",
) -> dict[str, float]:
    """
    OLS slope of log(spread) over the contract lifecycle.

    Definition:
        Spread Collapse Slope = OLS coefficient of log(spread) ~ lifecycle_ratio

        Uses simple OLS regression. Log transform captures proportional changes
        in spread. Sampled at N=200 evenly spaced points. Requires minimum 10
        valid observations with spread > 0.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with spread and lifecycle_ratio columns.
    lifecycle_col : str
        Lifecycle column name.

    Returns
    -------
    dict[str, float]
        Slope estimate.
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

    # Sample at most 200 evenly spaced points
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
    Compute spread percentile statistics.

    Definition:
        Spread percentiles = distribution quantiles of spread

        Default percentiles [10, 25, 50, 75, 90] capture the full
        distribution shape for statistical summary.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with spread data.
    percentiles : list[float] | None
        Percentiles to compute.

    Returns
    -------
    dict[str, float]
        Percentile values.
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
