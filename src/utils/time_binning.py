"""
Lifecycle position, time bins and the one-minute grid.

compute_lifecycle_features defines the lifecycle ratio ℓ_t (Section 2.3,
Eq. 1) and make_lifecycle_bins the 50 equal-width lifecycle bins used
throughout the paper. resample_to_1min puts each contract on the regular
one-minute grid of Section 2.2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger("time_binning")


NONLINEAR_BIN_EDGES = [0.0, 0.05, 0.20, 0.80, 0.95, 1.0]
NONLINEAR_BIN_LABELS = [0, 1, 2, 3, 4]


def compute_lifecycle_features(
    df: pd.DataFrame,
    listing_time: pd.Timestamp | None = None,
    settlement_time: pd.Timestamp | None = None,
    exclude_post_resolution: bool = True,
) -> pd.DataFrame:
    """
    Add the lifecycle ratio ℓ_t (Section 2.3, Eq. 1) and related columns.

    Parameters
    ----------
    df : pd.DataFrame
        Frame with a DatetimeIndex; not modified.
    listing_time : pd.Timestamp, optional
        t_list; defaults to the first timestamp.
    settlement_time : pd.Timestamp, optional
        t_res; defaults to the last timestamp.
    exclude_post_resolution : bool, default True
        Drop rows after t_res (tts_hours < 0). With the default t_res, the
        last timestamp, no row is dropped.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with columns:

        - tsl_hours: hours since t_list.
        - tts_hours: hours to t_res.
        - lifecycle_ratio: ℓ_t, clipped to [0, 1]; 0 when t_res <= t_list.
        - lifecycle_phase: "early", "ramp_up", "middle", "late" or
          "resolution", split at ℓ = 0.05, 0.20, 0.80 and 0.95.
    """
    df = df.copy()

    if listing_time is None:
        listing_time = df.index.min()

    if settlement_time is None:
        settlement_time = df.index.max()

    # Naive timestamps are taken to be in the index's time zone.
    if listing_time.tzinfo is None and df.index.tzinfo is not None:
        listing_time = listing_time.tz_localize(df.index.tzinfo)
    if settlement_time.tzinfo is None and df.index.tzinfo is not None:
        settlement_time = settlement_time.tz_localize(df.index.tzinfo)

    total_duration = (settlement_time - listing_time).total_seconds() / 3600

    df["tsl_hours"] = (df.index - listing_time).total_seconds() / 3600
    df["tts_hours"] = (settlement_time - df.index).total_seconds() / 3600

    if total_duration > 0:
        df["lifecycle_ratio"] = df["tsl_hours"] / total_duration
    else:
        df["lifecycle_ratio"] = 0.0

    df["lifecycle_ratio"] = df["lifecycle_ratio"].clip(0, 1)

    df["lifecycle_phase"] = pd.cut(
        df["lifecycle_ratio"],
        bins=NONLINEAR_BIN_EDGES,
        labels=["early", "ramp_up", "middle", "late", "resolution"],
        include_lowest=True,
    )

    if exclude_post_resolution:
        pre_filter_count = len(df)
        df = df[df["tts_hours"] >= 0]
        post_filter_count = len(df)
        if pre_filter_count > post_filter_count:
            logger.debug(
                f"Excluded {pre_filter_count - post_filter_count} post-resolution "
                f"observations (tts_hours < 0)"
            )

    return df


def make_lifecycle_bins(
    df: pd.DataFrame,
    n_bins: int = 50,
    lifecycle_col: str = "lifecycle_ratio",
    nonlinear: bool = False,
) -> pd.Series:
    """
    Return each observation's lifecycle bin.

    Parameters
    ----------
    df : pd.DataFrame
        Frame containing ``lifecycle_col``.
    n_bins : int, default 50
        Number of equal-width bins on [0, 1]; ignored if ``nonlinear``.
    lifecycle_col : str, default "lifecycle_ratio"
        Column holding ℓ_t.
    nonlinear : bool, default False
        Use the five bins of NONLINEAR_BIN_EDGES instead.

    Returns
    -------
    pd.Series
        Integer bin index from 0. Bins are closed on the right, and ℓ = 0
        falls in bin 0.

    Raises
    ------
    ValueError
        If ``lifecycle_col`` is missing.
    """
    if lifecycle_col not in df.columns:
        raise ValueError(f"Column {lifecycle_col} not found")

    if nonlinear:
        bins = pd.cut(
            df[lifecycle_col],
            bins=NONLINEAR_BIN_EDGES,
            labels=NONLINEAR_BIN_LABELS,
            include_lowest=True,
        )
        return bins.astype(int)
    else:
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bins = pd.cut(
            df[lifecycle_col],
            bins=bin_edges,
            labels=range(n_bins),
            include_lowest=True,
        )
        return bins.astype(int)


def aggregate_by_bins(
    df: pd.DataFrame,
    bin_col: str,
    agg_dict: dict[str, str | list[str]],
) -> pd.DataFrame:
    """
    Aggregate columns within each bin.

    Parameters
    ----------
    df : pd.DataFrame
        Frame containing ``bin_col``.
    bin_col : str
        Column holding the bin index.
    agg_dict : dict of str to str or list of str
        Aggregation function name(s) per column; columns missing from ``df``
        are skipped.

    Returns
    -------
    pd.DataFrame
        Indexed by bin, with one ``<column>_<function>`` column per
        aggregation; empty if no listed column is present.
    """
    agg_spec = {}
    for col, funcs in agg_dict.items():
        if col in df.columns:
            if isinstance(funcs, str):
                agg_spec[col] = [funcs]
            else:
                agg_spec[col] = funcs

    if not agg_spec:
        return pd.DataFrame()

    result = df.groupby(bin_col).agg(agg_spec)
    result.columns = ["_".join(col).strip() for col in result.columns.values]

    return result


def resample_to_1min(
    df: pd.DataFrame,
    volume_col: str = "volume",
    bid_col: str = "yes_bid_c",
    ask_col: str = "yes_ask_c",
    price_col: str = "price_c",
) -> pd.DataFrame:
    """
    Put a contract on a regular one-minute grid (Section 2.2).

    The grid runs from the first to the last record. Volume and trade
    counts are summed within each minute, and open, high, low and close
    prices take the first, maximum, minimum and last value. Minutes without
    a record get zero volume and zero trades, and carry the last bid, ask
    and trade prices forward. Columns without an aggregation rule are
    dropped.

    Parameters
    ----------
    df : pd.DataFrame
        Frame with a DatetimeIndex; not modified.
    volume_col : str, default "volume"
        Volume column.
    bid_col : str, default "yes_bid_c"
        Closing best bid column.
    ask_col : str, default "yes_ask_c"
        Closing best ask column.
    price_col : str, default "price_c"
        Closing trade price column.

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()

    agg_dict = {}

    if volume_col in df.columns:
        agg_dict[volume_col] = "sum"

    for col in [bid_col, ask_col, price_col]:
        if col in df.columns:
            agg_dict[col] = "last"

    if "trade_count" in df.columns:
        agg_dict["trade_count"] = "sum"

    for suffix in ["_o", "_h", "_l", "_c"]:
        col = f"price{suffix}"
        if col in df.columns:
            if suffix == "_o":
                agg_dict[col] = "first"
            elif suffix == "_h":
                agg_dict[col] = "max"
            elif suffix == "_l":
                agg_dict[col] = "min"
            else:
                agg_dict[col] = "last"

    for prefix in ["yes_bid", "yes_ask"]:
        for suffix in ["_h", "_l", "_c"]:
            col = f"{prefix}{suffix}"
            if col in df.columns:
                if suffix == "_h":
                    agg_dict[col] = "max"
                elif suffix == "_l":
                    agg_dict[col] = "min"
                else:
                    agg_dict[col] = "last"

    resampled = df.resample("1min").agg(agg_dict)

    price_cols = [c for c in resampled.columns if "bid" in c or "ask" in c or "price" in c]
    for col in price_cols:
        resampled[col] = resampled[col].ffill()

    if volume_col in resampled.columns:
        resampled[volume_col] = resampled[volume_col].fillna(0)
    if "trade_count" in resampled.columns:
        resampled["trade_count"] = resampled["trade_count"].fillna(0)

    return resampled
