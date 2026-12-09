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

from src.utils.config import ELTRConfig, get_config
from src.utils.logging import get_logger

logger = get_logger("time_binning")


NONLINEAR_BIN_EDGES = [0.0, 0.05, 0.20, 0.80, 0.95, 1.0]
NONLINEAR_BIN_LABELS = [0, 1, 2, 3, 4]


def compute_lifecycle_features(
    df: pd.DataFrame,
    listing_time: pd.Timestamp | None = None,
    settlement_time: pd.Timestamp | None = None,
    event_time: pd.Timestamp | None = None,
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
        t_res; defaults to ``event_time`` if given, else the last timestamp.
    event_time : pd.Timestamp, optional
        Used as t_res when ``settlement_time`` is None.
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
        if event_time is not None:
            settlement_time = event_time
        else:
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


def make_lifecycle_bins_df(
    df: pd.DataFrame,
    n_bins: int = 50,
    lifecycle_col: str = "lifecycle_ratio",
    nonlinear: bool = False,
) -> pd.DataFrame:
    """
    Add lifecycle_bin and lifecycle_bin_center columns.

    Parameters
    ----------
    df : pd.DataFrame
        Frame containing ``lifecycle_col``; not modified.
    n_bins : int, default 50
        Number of equal-width bins on [0, 1]; ignored if ``nonlinear``.
    lifecycle_col : str, default "lifecycle_ratio"
        Column holding ℓ_t.
    nonlinear : bool, default False
        Use the five bins of NONLINEAR_BIN_EDGES instead.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with the bin index from make_lifecycle_bins and the
        bin's midpoint on the ℓ axis.

    Raises
    ------
    ValueError
        If ``lifecycle_col`` is missing.
    """
    df = df.copy()
    df["lifecycle_bin"] = make_lifecycle_bins(df, n_bins, lifecycle_col, nonlinear)

    if nonlinear:
        edges = np.array(NONLINEAR_BIN_EDGES)
        centers = (edges[:-1] + edges[1:]) / 2
        df["lifecycle_bin_center"] = df["lifecycle_bin"].map(
            {i: centers[i] for i in range(len(NONLINEAR_BIN_LABELS))}
        )
    else:
        df["lifecycle_bin_center"] = df["lifecycle_bin"] / n_bins + 0.5 / n_bins

    return df


def make_tts_bins(
    df: pd.DataFrame,
    bin_hours: float = 1.0,
    max_hours: float = 48.0,
    tts_col: str = "tts_hours",
) -> pd.DataFrame:
    """
    Add time-to-settlement bins.

    Parameters
    ----------
    df : pd.DataFrame
        Frame containing ``tts_col``; not modified.
    bin_hours : float, default 1.0
        Bin width in hours.
    max_hours : float, default 48.0
        Hours before settlement covered by the bins, a multiple of
        ``bin_hours``. Earlier observations are clipped into the last bin
        rather than dropped.
    tts_col : str, default "tts_hours"
        Column holding hours to settlement.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with tts_bin (index from 0 at settlement) and
        tts_bin_hours (bin midpoint in hours before settlement).

    Raises
    ------
    ValueError
        If ``tts_col`` is missing.
    """
    df = df.copy()

    if tts_col not in df.columns:
        raise ValueError(f"Column {tts_col} not found")

    n_bins = int(max_hours / bin_hours)
    bin_edges = np.linspace(0, max_hours, n_bins + 1)

    tts_clipped = df[tts_col].clip(0, max_hours)
    df["tts_bin"] = pd.cut(
        tts_clipped,
        bins=bin_edges,
        labels=range(n_bins),
        include_lowest=True,
    )
    df["tts_bin"] = df["tts_bin"].astype(int)
    df["tts_bin_hours"] = df["tts_bin"] * bin_hours + bin_hours / 2

    return df


def make_event_aligned_bins(
    df: pd.DataFrame,
    event_time: pd.Timestamp,
    bin_minutes: float = 5.0,
    hours_pre: float = 24.0,
    hours_post: float = 4.0,
) -> pd.DataFrame:
    """
    Add bins of time relative to an event.

    Observations outside the window from ``hours_pre`` before to
    ``hours_post`` after the event are clipped into the edge bins rather
    than dropped.

    Parameters
    ----------
    df : pd.DataFrame
        Frame with a DatetimeIndex; not modified.
    event_time : pd.Timestamp
        Alignment time; a naive timestamp is taken to be in the index's
        time zone.
    bin_minutes : float, default 5.0
        Bin width in minutes.
    hours_pre : float, default 24.0
        Hours before the event covered by the bins.
    hours_post : float, default 4.0
        Hours after the event covered by the bins.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with minutes_to_event (negative after the event),
        event_bin (index from 0 at the end of the window) and
        event_bin_minutes (bin midpoint in minutes to the event).
    """
    df = df.copy()

    if event_time.tzinfo is None and df.index.tzinfo is not None:
        event_time = event_time.tz_localize(df.index.tzinfo)

    df["minutes_to_event"] = (event_time - df.index).total_seconds() / 60

    total_minutes = (hours_pre + hours_post) * 60
    n_bins = int(total_minutes / bin_minutes)

    minutes_from_start = df["minutes_to_event"] + hours_post * 60
    minutes_clipped = minutes_from_start.clip(0, total_minutes)

    bin_edges = np.linspace(0, total_minutes, n_bins + 1)
    df["event_bin"] = pd.cut(
        minutes_clipped,
        bins=bin_edges,
        labels=range(n_bins),
        include_lowest=True,
    )
    df["event_bin"] = df["event_bin"].astype(int)

    df["event_bin_minutes"] = -hours_post * 60 + df["event_bin"] * bin_minutes + bin_minutes / 2

    return df


def make_time_bins(
    df: pd.DataFrame,
    mode: str = "lifecycle",
    n_bins: int = 50,
    event_time: pd.Timestamp | None = None,
    config: ELTRConfig | None = None,
    nonlinear: bool = False,
) -> pd.DataFrame:
    """
    Add time bins in one of three modes.

    Lifecycle features are computed first if ``df`` has no lifecycle_ratio
    column.

    Parameters
    ----------
    df : pd.DataFrame
        Frame with a DatetimeIndex; not modified.
    mode : {"lifecycle", "tts_hours", "event_aligned"}, default "lifecycle"
        make_lifecycle_bins_df; make_tts_bins with 1-hour bins over
        ``config.time_binning.event_window_hours_pre``; or
        make_event_aligned_bins with the configured pre- and post-event
        windows.
    n_bins : int, default 50
        Number of lifecycle bins ("lifecycle" mode only).
    event_time : pd.Timestamp, optional
        Settlement time for the lifecycle features, and the alignment time
        in "event_aligned" mode, where it defaults to the last timestamp.
    config : ELTRConfig, optional
        Source of the window lengths; defaults to get_config().
    nonlinear : bool, default False
        Use NONLINEAR_BIN_EDGES ("lifecycle" mode only).

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    ValueError
        If ``mode`` is not recognized.
    """
    if config is None:
        config = get_config()

    if "lifecycle_ratio" not in df.columns:
        df = compute_lifecycle_features(df, event_time=event_time)

    if mode == "lifecycle":
        return make_lifecycle_bins_df(df, n_bins=n_bins, nonlinear=nonlinear)

    elif mode == "tts_hours":
        return make_tts_bins(
            df,
            bin_hours=1.0,
            max_hours=config.time_binning.event_window_hours_pre,
        )

    elif mode == "event_aligned":
        if event_time is None:
            event_time = df.index.max()
        return make_event_aligned_bins(
            df,
            event_time=event_time,
            hours_pre=config.time_binning.event_window_hours_pre,
            hours_post=config.time_binning.event_window_hours_post,
        )

    else:
        raise ValueError(f"Unknown binning mode: {mode}")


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


def compute_binned_trajectory(
    df: pd.DataFrame,
    value_col: str,
    mode: str = "lifecycle",
    n_bins: int = 50,
    percentiles: list[float] | None = None,
    smooth_window: int = 3,
) -> pd.DataFrame:
    """
    Return percentiles of a column within each time bin.

    Parameters
    ----------
    df : pd.DataFrame
        Frame with a DatetimeIndex.
    value_col : str
        Column to summarize.
    mode : {"lifecycle", "tts_hours", "event_aligned"}, default "lifecycle"
        Binning mode passed to make_time_bins.
    n_bins : int, default 50
        Number of lifecycle bins ("lifecycle" mode only).
    percentiles : list of float, optional
        Percentiles (0 to 100); defaults to [10, 25, 50, 75, 90].
    smooth_window : int, default 3
        Width of the centered rolling median applied across bins to each
        percentile column; 1 disables smoothing.

    Returns
    -------
    pd.DataFrame
        One row per bin: the bin index, ``p<q>`` per percentile (q
        truncated to an integer), count of non-null values and the bin
        midpoint.
    """
    if percentiles is None:
        percentiles = [10, 25, 50, 75, 90]

    df = make_time_bins(df, mode=mode, n_bins=n_bins)

    if mode == "lifecycle":
        bin_col = "lifecycle_bin"
        center_col = "lifecycle_bin_center"
    elif mode == "tts_hours":
        bin_col = "tts_bin"
        center_col = "tts_bin_hours"
    else:
        bin_col = "event_bin"
        center_col = "event_bin_minutes"

    def compute_percentiles(group):
        valid = group[value_col].dropna()
        if len(valid) == 0:
            return pd.Series({f"p{int(p)}": np.nan for p in percentiles})
        return pd.Series({f"p{int(p)}": valid.quantile(p / 100) for p in percentiles})

    result = df.groupby(bin_col).apply(compute_percentiles, include_groups=False)
    result["count"] = df.groupby(bin_col)[value_col].count()

    centers = df.groupby(bin_col)[center_col].first()
    result = result.join(centers)

    if smooth_window > 1:
        for col in result.columns:
            if col.startswith("p") and col != "count":
                result[col] = (
                    result[col].rolling(window=smooth_window, min_periods=1, center=True).median()
                )

    return result.reset_index()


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
