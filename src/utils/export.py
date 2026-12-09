"""
CSV export of contract, category, lifecycle and regime-transition metrics.

Volatility throughout is σ̂_t, the 20-minute rolling mean absolute midprice
return (Eq. 5), stored by the classifier as the rolling_volatility column.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import ELTRConfig, get_config
from src.utils.logging import get_logger
from src.utils.time_binning import make_lifecycle_bins
from src.utils.types import ContractTimeseries, MarketDataset

logger = get_logger("export")

# Section 3.2 order, which fixes the column order of the exported state tables.
STATE_NAMES = [
    "frozen",
    "thin",
    "baseline",
    "active_info",
    "volatility_burst",
    "resolution_drift",
]

LIFECYCLE_METRICS = ["spread", "volume", "rolling_volatility"]


def _write(df: pd.DataFrame, output_path: Path | str, what: str) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Exported {what} to {output_path}")


def _column_mean(df: pd.DataFrame, col: str) -> float:
    return float(df[col].mean()) if col in df.columns else np.nan


class MetricsExporter:
    """
    Build the contract, category, lifecycle and transition tables.

    Parameters
    ----------
    config : ELTRConfig, optional
        Pipeline configuration; defaults to get_config().
    """

    def __init__(self, config: ELTRConfig | None = None):
        self.config = config or get_config()

    def contract_row(self, contract: ContractTimeseries) -> dict:
        """
        Return one row of the contract summary table.

        Parameters
        ----------
        contract : ContractTimeseries
            Contract with features and microstructure states.

        Returns
        -------
        dict
            Duration from first to last record in hours; means of spread,
            spread_pct, volume and rolling_volatility; total volume; maximum
            volatility; normalized regime entropy H^norm (Section 3.5, Eq. 20);
            the dominant state; ``pct_<state>``, the percentage of observations
            in each state; and ``lifecycle_<metric>_<phase>``, the median of
            spread, volume and rolling_volatility over each quarter of the
            lifecycle, [0, 0.25) to [0.75, 1).

        Notes
        -----
        H^norm is set to 0 when only one state is observed, where Eq. 20 is
        0/0.
        """
        df = contract.data
        duration_hours = 0.0
        if len(df) > 1:
            duration_hours = (df.index.max() - df.index.min()).total_seconds() / 3600

        row = {
            "contract_id": contract.contract_id,
            "category": contract.category,
            "n_observations": len(df),
            "duration_hours": duration_hours,
            "avg_spread": _column_mean(df, "spread"),
            "avg_spread_pct": _column_mean(df, "spread_pct"),
            "avg_volume": _column_mean(df, "volume"),
            "total_volume": float(df["volume"].sum()) if "volume" in df.columns else np.nan,
            "avg_volatility": _column_mean(df, "rolling_volatility"),
            "max_volatility": float(df["rolling_volatility"].max())
            if "rolling_volatility" in df.columns
            else np.nan,
            "regime_entropy": np.nan,
            "dominant_regime": "unknown",
        }

        if "microstructure_state_name" in df.columns and len(df) > 0:
            shares = df["microstructure_state_name"].value_counts(normalize=True)
            probs = shares[shares > 0].to_numpy()
            if len(probs) > 1:
                row["regime_entropy"] = float(-np.sum(probs * np.log2(probs)) / np.log2(len(probs)))
            else:
                row["regime_entropy"] = 0.0
            row["dominant_regime"] = shares.idxmax()
            for state in STATE_NAMES:
                row[f"pct_{state}"] = float(shares.get(state, 0.0)) * 100

        if "lifecycle_ratio" in df.columns:
            phases = ["early", "mid_early", "mid_late", "late"]
            for col in LIFECYCLE_METRICS:
                if col not in df.columns:
                    continue
                for i, phase in enumerate(phases):
                    in_phase = (df["lifecycle_ratio"] >= i / 4) & (
                        df["lifecycle_ratio"] < (i + 1) / 4
                    )
                    if in_phase.any():
                        row[f"lifecycle_{col}_{phase}"] = float(df.loc[in_phase, col].median())

        return row

    def category_summary(
        self,
        contract_summary: pd.DataFrame,
        output_path: Path | str,
    ) -> pd.DataFrame:
        """
        Aggregate the contract summary by category and write it as CSV (Table 1).

        Each contract counts once: spread, volume, volatility, regime entropy
        and state shares are means of the contract-level values, and duration
        is the median contract duration.

        Parameters
        ----------
        contract_summary : pd.DataFrame
            Rows from contract_row.
        output_path : Path or str
            CSV destination; parent directories are created.

        Returns
        -------
        pd.DataFrame
            One row per category.
        """
        pct_cols = [
            f"pct_{state}" for state in STATE_NAMES if f"pct_{state}" in contract_summary.columns
        ]
        grouped = contract_summary.groupby("category")
        df = pd.DataFrame(
            {
                "n_contracts": grouped.size(),
                "total_observations": grouped["n_observations"].sum(),
                "avg_spread": grouped["avg_spread"].mean(),
                "avg_spread_pct": grouped["avg_spread_pct"].mean(),
                "avg_volume": grouped["avg_volume"].mean(),
                "avg_volatility": grouped["avg_volatility"].mean(),
                "median_duration_hours": grouped["duration_hours"].median(),
                "avg_regime_entropy": grouped["regime_entropy"].mean(),
            }
        )
        df = df.join(
            contract_summary[pct_cols].fillna(0).groupby(contract_summary["category"]).mean()
        )
        df = df.reset_index()
        _write(df, output_path, "category summary")
        return df

    def export_lifecycle_binned(
        self,
        dataset: MarketDataset,
        output_path: Path | str,
        n_bins: int = 50,
    ) -> pd.DataFrame:
        """
        Write cross-contract statistics of per-bin medians as CSV (Figure 1).

        For each contract and lifecycle bin the median of spread, volume and
        rolling_volatility is taken. Each output row summarizes those medians
        across one category's contracts, or across all contracts (category
        "All"): median, mean, population standard deviation, 25th and 75th
        percentiles, and ``_n``, the number of contracts with a value. Every
        category has all ``n_bins`` rows; ``lifecycle_ratio`` is the bin
        midpoint.

        Parameters
        ----------
        dataset : MarketDataset
            Contracts with a lifecycle_ratio column; others are skipped.
        output_path : Path or str
            CSV destination; parent directories are created.
        n_bins : int, default 50
            Number of equal-width lifecycle bins.

        Returns
        -------
        pd.DataFrame
        """
        logger.info(f"Computing lifecycle-binned metrics with {n_bins} bins")

        medians = []
        for contract in dataset:
            df = contract.data
            cols = [c for c in LIFECYCLE_METRICS if c in df.columns]
            if not cols or "lifecycle_ratio" not in df.columns:
                continue
            bins = make_lifecycle_bins(df, n_bins=n_bins).rename("lifecycle_bin")
            per_bin = df[cols].groupby(bins).median()
            per_bin["category"] = contract.category
            medians.append(per_bin.reset_index())

        per_contract = pd.concat(medians, ignore_index=True)
        per_contract = pd.concat(
            [per_contract, per_contract.assign(category="All")], ignore_index=True
        )
        grouped = per_contract.groupby(["category", "lifecycle_bin"])
        stats = {}
        for metric in LIFECYCLE_METRICS:
            if metric not in per_contract.columns:
                continue
            g = grouped[metric]
            stats[f"{metric}_median"] = g.median()
            stats[f"{metric}_mean"] = g.mean()
            stats[f"{metric}_std"] = g.std(ddof=0)
            stats[f"{metric}_p25"] = g.quantile(0.25)
            stats[f"{metric}_p75"] = g.quantile(0.75)
            stats[f"{metric}_n"] = g.count()

        full_index = pd.MultiIndex.from_product(
            [sorted(per_contract["category"].unique()), range(n_bins)],
            names=["category", "lifecycle_bin"],
        )
        df = pd.DataFrame(stats).reindex(full_index).reset_index()
        n_cols = [c for c in df.columns if c.endswith("_n")]
        df[n_cols] = df[n_cols].fillna(0).astype(int)
        df.insert(2, "lifecycle_ratio", (df["lifecycle_bin"] + 0.5) / n_bins)

        _write(df, output_path, "lifecycle metrics")
        return df

    def export_lifecycle_states(
        self,
        dataset: MarketDataset,
        output_path: Path | str,
        n_bins: int = 50,
    ) -> pd.DataFrame:
        """
        Write state counts by category and lifecycle bin as CSV (Figure 2).

        Parameters
        ----------
        dataset : MarketDataset
            Contracts with lifecycle_ratio and microstructure_state_name
            columns; others are skipped.
        output_path : Path or str
            CSV destination; parent directories are created.
        n_bins : int, default 50
            Number of equal-width lifecycle bins.

        Returns
        -------
        pd.DataFrame
            One row per category and populated bin, one column per state.
        """
        counts = []
        for contract in dataset:
            df = contract.data
            if "microstructure_state_name" not in df.columns or "lifecycle_ratio" not in df.columns:
                continue
            bins = make_lifecycle_bins(df, n_bins=n_bins).rename("lifecycle_bin")
            c = df.groupby([bins, df["microstructure_state_name"]]).size()
            counts.append(c.unstack(fill_value=0).assign(category=contract.category).reset_index())

        df = pd.concat(counts, ignore_index=True).fillna(0)
        df = df.groupby(["category", "lifecycle_bin"]).sum().reset_index()
        df = df.reindex(columns=["category", "lifecycle_bin", *STATE_NAMES], fill_value=0)
        df[STATE_NAMES] = df[STATE_NAMES].astype(int)

        _write(df, output_path, "lifecycle state counts")
        return df

    def export_regime_transitions(
        self,
        dataset: MarketDataset,
        output_path: Path | str,
    ) -> pd.DataFrame:
        """
        Write first-order transition matrices as CSV (Section 3.4, Eq. 17).

        Adjacent state pairs are counted within each contract and pooled over
        all contracts (category "All") and within each category, then each
        row is normalized to sum to one. Rows and columns cover the states
        observed anywhere in the dataset; a row with no transitions is all
        zeros.

        Parameters
        ----------
        dataset : MarketDataset
            Contracts with a microstructure_state_name column; others are
            skipped.
        output_path : Path or str
            CSV destination; parent directories are created.

        Returns
        -------
        pd.DataFrame
            Columns category, from_state and one column per observed state.
        """
        logger.info("Computing regime transition matrix")

        counts: dict[str, pd.DataFrame] = {}
        for contract in dataset:
            if "microstructure_state_name" not in contract.data.columns:
                continue
            states = contract.data["microstructure_state_name"].to_numpy()
            pairs = pd.crosstab(states[:-1], states[1:])
            for key in ("All", contract.category):
                base = counts.get(key, pd.DataFrame(0, index=STATE_NAMES, columns=STATE_NAMES))
                counts[key] = base.add(pairs, fill_value=0)

        pooled = counts["All"]
        observed = [s for s in STATE_NAMES if pooled.loc[s].sum() + pooled[s].sum() > 0]
        matrices = []
        for key in ["All", *sorted(k for k in counts if k != "All")]:
            c = counts[key].loc[observed, observed]
            m = c.div(c.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
            m.index.name = "from_state"
            matrices.append(m.reset_index().assign(category=key))
        df = pd.concat(matrices, ignore_index=True)
        df = df[["category", "from_state", *observed]]

        _write(df, output_path, "regime transitions")
        return df
