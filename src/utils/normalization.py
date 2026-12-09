"""
Rescaling of series so that metrics on different scales can be compared.

The diagnostic figures in src.plots use these functions; the state
classifier (src.microstructure.regimes) works on unscaled values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import ELTRConfig, get_config
from src.utils.logging import get_logger

logger = get_logger("normalization")


def zscore_normalize(
    series: pd.Series,
    window: int | None = None,
) -> pd.Series:
    """
    Subtract the mean and divide by the sample standard deviation.

    Parameters
    ----------
    series : pd.Series
        Series to scale.
    window : int, optional
        Rolling window length for a local z-score; the whole series if None.

    Returns
    -------
    pd.Series
        Z-scores. With a window, rows where the rolling standard deviation is
        zero or undefined are NaN; without one, a constant series gives zeros.
    """
    if window is not None:
        rolling_mean = series.rolling(window=window, min_periods=1).mean()
        rolling_std = series.rolling(window=window, min_periods=1).std()
        return (series - rolling_mean) / rolling_std.replace(0, np.nan)
    else:
        mean = series.mean()
        std = series.std()
        if std == 0 or pd.isna(std):
            return pd.Series(0.0, index=series.index)
        return (series - mean) / std


def percentile_normalize(
    series: pd.Series,
    lower: float = 0.0,
    upper: float = 100.0,
) -> pd.Series:
    """
    Replace each value by its percentile rank.

    Parameters
    ----------
    series : pd.Series
        Series to rank.
    lower, upper : float, optional
        Percentiles (0 to 100) at which the series is clipped before
        ranking, so values beyond them tie. The defaults, 0 and 100, clip
        nothing.

    Returns
    -------
    pd.Series
        Ranks in (0, 1]; NaN where the input is NaN.
    """
    valid = series.dropna()
    if len(valid) == 0:
        return pd.Series(np.nan, index=series.index)

    ranks = series.rank(pct=True, na_option="keep")

    if lower > 0 or upper < 100:
        lower_val = series.quantile(lower / 100)
        upper_val = series.quantile(upper / 100)
        series_clipped = series.clip(lower=lower_val, upper=upper_val)
        ranks = series_clipped.rank(pct=True, na_option="keep")

    return ranks


def minmax_normalize(
    series: pd.Series,
    feature_range: tuple[float, float] = (0.0, 1.0),
    clip_percentiles: tuple[float, float] | None = None,
) -> pd.Series:
    """
    Scale linearly so the minimum and maximum map to the ends of a range.

    Parameters
    ----------
    series : pd.Series
        Series to scale.
    feature_range : tuple of float, default (0.0, 1.0)
        Target (min, max).
    clip_percentiles : tuple of float, optional
        Percentiles (0 to 100) at which to clip before scaling.

    Returns
    -------
    pd.Series
        Scaled series; a constant series maps to the midpoint of
        ``feature_range``.
    """
    if clip_percentiles is not None:
        lower = series.quantile(clip_percentiles[0] / 100)
        upper = series.quantile(clip_percentiles[1] / 100)
        series = series.clip(lower=lower, upper=upper)

    min_val = series.min()
    max_val = series.max()

    if min_val == max_val:
        return pd.Series((feature_range[0] + feature_range[1]) / 2, index=series.index)

    scaled = (series - min_val) / (max_val - min_val)
    return scaled * (feature_range[1] - feature_range[0]) + feature_range[0]


def robust_normalize(
    series: pd.Series,
    quantile_range: tuple[float, float] = (25.0, 75.0),
) -> pd.Series:
    """
    Subtract the median and divide by an interquantile range.

    Parameters
    ----------
    series : pd.Series
        Series to scale.
    quantile_range : tuple of float, default (25.0, 75.0)
        Percentiles (0 to 100) whose difference is the scale.

    Returns
    -------
    pd.Series
        Scaled series; zeros if the range is zero.
    """
    median = series.median()
    q_low = series.quantile(quantile_range[0] / 100)
    q_high = series.quantile(quantile_range[1] / 100)
    iqr = q_high - q_low

    if iqr == 0:
        return pd.Series(0.0, index=series.index)

    return (series - median) / iqr


def normalize_series(
    series: pd.Series,
    method: str = "zscore",
    **kwargs,
) -> pd.Series:
    """
    Scale a series with the named method.

    Parameters
    ----------
    series : pd.Series
        Series to scale.
    method : {"zscore", "percentile", "minmax", "robust", "none"}, default "zscore"
        Case-insensitive. An unrecognized name logs a warning and falls back
        to "zscore" without ``kwargs``.
    **kwargs
        Passed to the selected function.

    Returns
    -------
    pd.Series
        Scaled series; a copy of the input for "none".
    """
    method = method.lower()

    if method == "zscore":
        return zscore_normalize(series, **kwargs)
    elif method == "percentile":
        return percentile_normalize(series, **kwargs)
    elif method == "minmax":
        return minmax_normalize(series, **kwargs)
    elif method == "robust":
        return robust_normalize(series, **kwargs)
    elif method == "none":
        return series.copy()
    else:
        logger.warning(f"Unknown normalization method: {method}, using zscore")
        return zscore_normalize(series)


def normalize_dataframe(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    method: str | dict[str, str] = "zscore",
    config: ELTRConfig | None = None,
    suffix: str = "_norm",
) -> pd.DataFrame:
    """
    Add a scaled copy of each selected column.

    Parameters
    ----------
    df : pd.DataFrame
        Input frame; not modified.
    columns : list of str, optional
        Columns to scale; all numeric columns if None. Names missing from
        ``df`` are skipped.
    method : str or dict, default "zscore"
        A normalize_series method for every column, or a mapping from column
        to method in which unlisted columns use
        ``config.normalization.default``. Any other value (such as None)
        picks each column's method from ``config.normalization`` by column
        name.
    config : ELTRConfig, optional
        Source of the configured methods; defaults to get_config().
    suffix : str, default "_norm"
        Appended to a column's name to name its scaled copy.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with the scaled columns added.
    """
    df = df.copy()

    if config is None:
        config = get_config()

    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()

    for col in columns:
        if col not in df.columns:
            continue

        if isinstance(method, dict):
            col_method = method.get(col, config.normalization.default)
        elif isinstance(method, str):
            col_method = method
        else:
            col_method = _get_config_method(col, config)

        norm_col = f"{col}{suffix}"
        df[norm_col] = normalize_series(df[col], method=col_method)

    return df


def _get_config_method(column: str, config: ELTRConfig) -> str:
    """Pick a column's method from config.normalization by substrings of its name."""
    col_lower = column.lower()

    if "spread" in col_lower:
        return config.normalization.spread
    elif "volume" in col_lower:
        return config.normalization.volume
    elif "depth" in col_lower or "book" in col_lower:
        return config.normalization.depth
    elif "volatility" in col_lower or "vol_" in col_lower:
        return config.normalization.volatility
    elif "price" in col_lower:
        return config.normalization.price
    else:
        return config.normalization.default


def normalize_cross_contract(
    dfs: dict[str, pd.DataFrame],
    column: str,
    method: str = "zscore",
    global_stats: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Scale one column in each of several contracts' frames.

    Parameters
    ----------
    dfs : dict of str to pd.DataFrame
        Frames keyed by contract ID; not modified.
    column : str
        Column to scale.
    method : str, default "zscore"
        With ``global_stats``, one of "zscore", "minmax" or "percentile"
        (the share of pooled values strictly below each value); otherwise
        any normalize_series method.
    global_stats : bool, default True
        Use statistics of the values pooled over all frames instead of each
        frame's own.

    Returns
    -------
    dict of str to pd.DataFrame
        Copies of the frames with ``<column>_norm`` added; frames without
        ``column`` are returned unchanged.
    """
    if global_stats:
        all_values = pd.concat([df[column] for df in dfs.values() if column in df.columns])

        if method == "zscore":
            global_mean = all_values.mean()
            global_std = all_values.std()
        elif method == "minmax":
            global_min = all_values.min()
            global_max = all_values.max()
        elif method == "percentile":
            pass

    result = {}
    for contract_id, df in dfs.items():
        df = df.copy()
        if column not in df.columns:
            result[contract_id] = df
            continue

        norm_col = f"{column}_norm"

        if global_stats:
            if method == "zscore":
                df[norm_col] = (df[column] - global_mean) / global_std
            elif method == "minmax":
                if global_max != global_min:
                    df[norm_col] = (df[column] - global_min) / (global_max - global_min)
                else:
                    df[norm_col] = 0.5
            elif method == "percentile":
                df[norm_col] = df[column].apply(lambda x: (all_values < x).sum() / len(all_values))
        else:
            df[norm_col] = normalize_series(df[column], method=method)

        result[contract_id] = df

    return result
