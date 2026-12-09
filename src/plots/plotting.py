"""
Diagnostic figures written by the pipeline to output/figures/.

PlotManager.generate_dataset_report writes:

- category_volume_comparison, stacked_volume: volume by category.
- spread_tightening_curve: min-max scaled spread against lifecycle position.
- liquidity_trajectory: z-scored volume and depth resilience against
  lifecycle position.
- volatility_burst_map: burst intensity and frequency by category and
  lifecycle bin.
- regime_occupancy: state shares by category.

The paper's figures are built separately by scripts/make_paper_exhibits.py.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.config import ELTRConfig, get_config
from src.utils.logging import get_logger
from src.utils.normalization import normalize_series
from src.utils.time_binning import (
    aggregate_by_bins,
    compute_lifecycle_features,
    make_lifecycle_bins,
)
from src.utils.types import (
    MarketDataset,
)

logger = get_logger("plots")


class BasePlotter(ABC):
    """
    Base class for plotters: applies the configured style and saves figures.

    Parameters
    ----------
    config : ELTRConfig, optional
        Pipeline configuration; defaults to get_config().
    """

    def __init__(self, config: ELTRConfig | None = None):
        self.config = config or get_config()
        self.plot_config = self.config.plots
        self._setup_style()

    def _setup_style(self) -> None:
        """Set the global matplotlib style, DPI and font sizes."""
        plt.style.use(self.plot_config.style)

        plt.rcParams["figure.dpi"] = self.plot_config.dpi
        plt.rcParams["savefig.dpi"] = self.plot_config.dpi
        plt.rcParams["font.size"] = 10
        plt.rcParams["axes.titlesize"] = 12
        plt.rcParams["axes.labelsize"] = 10

    @abstractmethod
    def plot(self, *args, **kwargs) -> plt.Figure:
        """Return the plotter's main figure."""
        pass

    def save(self, fig: plt.Figure, filename: str, path: Path | None = None) -> Path:
        """
        Write a figure to disk and close it.

        Parameters
        ----------
        fig : plt.Figure
            Figure to write.
        filename : str
            File name without extension; the extension is
            ``config.plots.save_format``.
        path : Path, optional
            Output directory, created if missing; defaults to
            ``config.output.figures_path``.

        Returns
        -------
        Path
            Path of the written file.
        """
        if path is None:
            path = self.config.output.figures_path

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        filepath = path / f"{filename}.{self.plot_config.save_format}"
        fig.savefig(
            filepath,
            format=self.plot_config.save_format,
            transparent=self.plot_config.transparent,
            bbox_inches="tight",
        )
        plt.close(fig)

        logger.info(f"Saved figure: {filepath}")
        return filepath


class CategoryPlotter(BasePlotter):
    """Plot a metric aggregated by market category."""

    def plot(
        self,
        dataset: MarketDataset,
        metric: str = "volume",
        plot_type: str = "bar",
    ) -> plt.Figure:
        """
        Plot a metric summed over each category's observations.

        Parameters
        ----------
        dataset : MarketDataset
            Contracts to plot.
        metric : str, default "volume"
            Column to sum.
        plot_type : {"bar", "pie"}, default "bar"
            Chart type. Any other value leaves the axes empty.

        Returns
        -------
        plt.Figure
        """
        category_data = self._aggregate_by_category(dataset, metric)

        fig, ax = plt.subplots(figsize=self.plot_config.figsize.single)

        colors = [
            self.plot_config.category_colors.get(cat, "#333333") for cat in category_data.keys()
        ]

        if plot_type == "bar":
            bars = ax.bar(
                category_data.keys(),
                category_data.values(),
                color=colors,
            )
            ax.bar_label(bars, fmt="%.0f")

        elif plot_type == "pie":
            ax.pie(
                category_data.values(),
                labels=category_data.keys(),
                colors=colors,
                autopct="%1.1f%%",
            )

        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(f"{metric.replace('_', ' ').title()} by Category")
        fig.tight_layout()

        return fig

    def plot_stacked_timeseries(
        self,
        dataset: MarketDataset,
        metric: str = "volume",
        resample_freq: str = "D",
    ) -> plt.Figure:
        """
        Plot a metric summed by category and calendar period, stacked.

        Parameters
        ----------
        dataset : MarketDataset
            Contracts to plot; those without ``metric`` are skipped.
        metric : str, default "volume"
            Column to sum.
        resample_freq : str, default "D"
            Pandas offset alias for the period length.

        Returns
        -------
        plt.Figure
        """
        category_series = {}

        for category in dataset.categories:
            cat_data = dataset.filter_by_category(category)
            combined = []

            for contract in cat_data:
                if metric in contract.data.columns:
                    combined.append(contract.data[metric])

            if combined:
                merged = pd.concat(combined, axis=0)
                resampled = merged.resample(resample_freq).sum()
                category_series[category] = resampled

        if not category_series:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No data available", ha="center", va="center")
            return fig

        df = pd.DataFrame(category_series).fillna(0)

        fig, ax = plt.subplots(figsize=self.plot_config.figsize.single)

        colors = [self.plot_config.category_colors.get(cat, "#333333") for cat in df.columns]

        ax.stackplot(df.index, df.T.values, labels=df.columns, colors=colors, alpha=0.8)
        ax.legend(loc="upper left")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(f"Stacked {metric.replace('_', ' ').title()} by Category")

        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        plt.xticks(rotation=45)
        fig.tight_layout()

        return fig

    def _aggregate_by_category(self, dataset: MarketDataset, metric: str) -> dict[str, float]:
        """Sum a metric over every observation of each category's contracts."""
        result = {}
        for category in dataset.categories:
            cat_data = dataset.filter_by_category(category)
            total = 0
            for contract in cat_data:
                if metric in contract.data.columns:
                    total += contract.data[metric].sum()
            result[category] = total
        return result


class SpreadTighteningPlotter(BasePlotter):
    """Plot the bid-ask spread against lifecycle position."""

    def plot(
        self,
        dataset: MarketDataset,
        n_bins: int = 50,
        show_individual: bool = False,
        by_category: bool = True,
    ) -> plt.Figure:
        """
        Plot the cross-contract median of min-max scaled spread by lifecycle bin.

        Each contract's median spread per bin is scaled to [0, 1] within the
        contract; contracts with five or fewer populated bins are skipped.
        The band is the cross-contract interquartile range and the dashed
        line marks ℓ = 0.9.

        Parameters
        ----------
        dataset : MarketDataset
            Contracts to plot.
        n_bins : int, default 50
            Number of equal-width lifecycle bins.
        show_individual : bool, default False
            Also draw each contract's curve.
        by_category : bool, default True
            Draw one curve per category instead of one pooled curve.

        Returns
        -------
        plt.Figure
        """
        fig, ax = plt.subplots(figsize=self.plot_config.figsize.single)

        if by_category:
            categories = dataset.categories
        else:
            categories = [None]

        for category in categories:
            if category is not None:
                cat_data = dataset.filter_by_category(category)
                color = self.plot_config.category_colors.get(category, "#333333")
                label = category
            else:
                cat_data = dataset
                color = "#1f77b4"
                label = "All"

            all_curves = []
            for contract in cat_data:
                df = contract.data.copy()
                if "spread" not in df.columns:
                    continue

                if "lifecycle_ratio" not in df.columns:
                    df = compute_lifecycle_features(df)

                df["lifecycle_bin"] = make_lifecycle_bins(df, n_bins=n_bins)
                binned = aggregate_by_bins(df, "lifecycle_bin", {"spread": "median"})

                if len(binned) > 5:
                    normalized = normalize_series(binned["spread_median"], method="minmax")
                    all_curves.append(normalized)

                    if show_individual:
                        ax.plot(
                            binned.index / n_bins,
                            normalized,
                            alpha=0.15,
                            linewidth=0.5,
                            color=color,
                        )

            if all_curves:
                combined = pd.concat(all_curves, axis=1)
                median_curve = combined.median(axis=1)
                q25 = combined.quantile(0.25, axis=1)
                q75 = combined.quantile(0.75, axis=1)

                x_axis = median_curve.index / n_bins
                ax.plot(x_axis, median_curve, color=color, linewidth=2, label=label)
                ax.fill_between(x_axis, q25, q75, alpha=0.2, color=color)

        ax.set_xlabel("Lifecycle Ratio (0 = Start, 1 = Settlement)")
        ax.set_ylabel("Normalized Spread")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.1)
        ax.axvline(x=0.9, color="gray", linestyle="--", alpha=0.5, label="Resolution Zone")
        ax.legend(loc="upper right")
        ax.set_title("Spread Tightening Curve")
        fig.tight_layout()

        return fig


class LiquidityTrajectoryPlotter(BasePlotter):
    """Plot volume and depth resilience against lifecycle position."""

    def plot(
        self,
        dataset: MarketDataset,
        metric: str = "volume",
        n_bins: int = 50,
        by_category: bool = True,
    ) -> plt.Figure:
        """
        Plot cross-contract medians of a liquidity metric and depth resilience.

        Top panel: each contract's median ``metric`` per lifecycle bin,
        z-scored within the contract, with the cross-contract median and
        interquartile range. Bottom panel: the cross-contract median of the
        per-bin median ``depth_resilience``, unscaled. Contracts without
        ``metric`` are skipped in both panels, and contracts with five or
        fewer populated bins are skipped in each panel.

        Parameters
        ----------
        dataset : MarketDataset
            Contracts to plot.
        metric : str, default "volume"
            Column for the top panel.
        n_bins : int, default 50
            Number of equal-width lifecycle bins.
        by_category : bool, default True
            Draw one curve per category instead of one pooled curve.

        Returns
        -------
        plt.Figure
        """
        fig, axes = plt.subplots(2, 1, figsize=self.plot_config.figsize.quad, sharex=True)

        if by_category:
            categories = dataset.categories
        else:
            categories = [None]

        for category in categories:
            if category is not None:
                cat_data = dataset.filter_by_category(category)
                color = self.plot_config.category_colors.get(category, "#333333")
                label = category
            else:
                cat_data = dataset
                color = "#1f77b4"
                label = "All"

            volume_curves = []
            depth_curves = []

            for contract in cat_data:
                df = contract.data.copy()
                if metric not in df.columns:
                    continue

                if "lifecycle_ratio" not in df.columns:
                    df = compute_lifecycle_features(df)

                df["lifecycle_bin"] = make_lifecycle_bins(df, n_bins=n_bins)

                vol_binned = aggregate_by_bins(df, "lifecycle_bin", {metric: "median"})
                if len(vol_binned) > 5:
                    normalized = normalize_series(vol_binned[f"{metric}_median"], method="zscore")
                    volume_curves.append(normalized)

                if "depth_resilience" in df.columns:
                    depth_binned = aggregate_by_bins(
                        df, "lifecycle_bin", {"depth_resilience": "median"}
                    )
                    if len(depth_binned) > 5:
                        depth_curves.append(depth_binned["depth_resilience_median"])

            if volume_curves:
                combined = pd.concat(volume_curves, axis=1)
                median_curve = combined.median(axis=1)
                q25 = combined.quantile(0.25, axis=1)
                q75 = combined.quantile(0.75, axis=1)

                x_axis = median_curve.index / n_bins
                axes[0].plot(x_axis, median_curve, color=color, linewidth=2, label=label)
                axes[0].fill_between(x_axis, q25, q75, alpha=0.2, color=color)

            if depth_curves:
                combined = pd.concat(depth_curves, axis=1)
                median_curve = combined.median(axis=1)
                x_axis = median_curve.index / n_bins
                axes[1].plot(x_axis, median_curve, color=color, linewidth=2, label=label)

        axes[0].set_ylabel(f"Normalized {metric.replace('_', ' ').title()}")
        axes[0].set_title("Volume Trajectory")
        axes[0].legend(loc="upper right")
        axes[0].axhline(y=0, color="gray", linestyle="--", alpha=0.5)

        axes[1].set_xlabel("Lifecycle Ratio")
        axes[1].set_ylabel("Depth Resilience")
        axes[1].set_title("Depth Trajectory")
        axes[1].legend(loc="upper right")

        for ax in axes:
            ax.set_xlim(0, 1)
            ax.axvline(x=0.9, color="gray", linestyle="--", alpha=0.3)

        fig.suptitle("Liquidity Trajectory Analysis", fontweight="bold")
        fig.tight_layout()

        return fig


class VolatilityBurstPlotter(BasePlotter):
    """
    Plot the intensity and frequency of volatility bursts by lifecycle bin.

    A burst here is an observation whose volatility exceeds its contract's
    mean by more than two standard deviations. This is a diagnostic and is
    not the Volatility Burst state of Section 3.2.
    """

    def plot(
        self,
        dataset: MarketDataset,
        n_bins: int = 20,
        volatility_metric: str = "volatility_short",
    ) -> plt.Figure:
        """
        Plot burst intensity and burst frequency as category-by-bin heatmaps.

        Parameters
        ----------
        dataset : MarketDataset
            Contracts to plot.
        n_bins : int, default 20
            Number of equal-width lifecycle bins.
        volatility_metric : str, default "volatility_short"
            Volatility column.

        Returns
        -------
        plt.Figure
            Top: mean volatility over burst observations. Bottom: share of
            observations that are bursts. Contracts whose volatility is
            constant contribute to neither panel.
        """
        categories = dataset.categories
        n_categories = len(categories)

        if n_categories == 0:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No data available", ha="center", va="center")
            return fig

        burst_intensity_sum = np.zeros((n_categories, n_bins))
        burst_counts = np.zeros((n_categories, n_bins))
        total_obs_counts = np.zeros((n_categories, n_bins))

        for cat_idx, category in enumerate(categories):
            cat_data = dataset.filter_by_category(category)

            for contract in cat_data:
                df = contract.data.copy()
                if volatility_metric not in df.columns:
                    continue

                if "lifecycle_ratio" not in df.columns:
                    df = compute_lifecycle_features(df)

                df["lifecycle_bin"] = make_lifecycle_bins(df, n_bins=n_bins)

                vol_mean = df[volatility_metric].mean()
                vol_std = df[volatility_metric].std()
                if vol_std > 0:
                    burst_threshold = vol_mean + 2 * vol_std
                    df["is_burst"] = df[volatility_metric] > burst_threshold

                    for bin_idx in range(n_bins):
                        bin_data = df[df["lifecycle_bin"] == bin_idx]
                        if len(bin_data) > 0:
                            total_obs_counts[cat_idx, bin_idx] += len(bin_data)

                            burst_data = bin_data[bin_data["is_burst"]]
                            if len(burst_data) > 0:
                                burst_intensity_sum[cat_idx, bin_idx] += burst_data[
                                    volatility_metric
                                ].sum()
                                burst_counts[cat_idx, bin_idx] += len(burst_data)

        with np.errstate(all="ignore"):
            mean_burst_intensity = np.where(
                burst_counts > 0,
                burst_intensity_sum / burst_counts,
                0.0,
            )
            burst_frequency = np.where(
                total_obs_counts > 0,
                burst_counts / total_obs_counts,
                0.0,
            )

        fig, axes = plt.subplots(2, 1, figsize=self.plot_config.figsize.quad)

        im1 = axes[0].imshow(
            mean_burst_intensity,
            aspect="auto",
            cmap="YlOrRd",
            extent=[0, 1, n_categories - 0.5, -0.5],
        )
        axes[0].set_yticks(range(n_categories))
        axes[0].set_yticklabels(categories)
        axes[0].set_xlabel("Lifecycle Ratio")
        axes[0].set_title("Mean Burst Intensity (Avg Volatility During Bursts)")
        plt.colorbar(im1, ax=axes[0], label="Mean Intensity")

        im2 = axes[1].imshow(
            burst_frequency,
            aspect="auto",
            cmap="Blues",
            extent=[0, 1, n_categories - 0.5, -0.5],
        )
        axes[1].set_yticks(range(n_categories))
        axes[1].set_yticklabels(categories)
        axes[1].set_xlabel("Lifecycle Ratio")
        axes[1].set_title("Burst Frequency (Proportion of Burst Events)")
        plt.colorbar(im2, ax=axes[1], label="Frequency")

        fig.suptitle("Dual Volatility Burst Heatmaps", fontweight="bold")
        fig.tight_layout()

        return fig


class RegimeOccupancyPlotter(BasePlotter):
    """Plot microstructure state shares by category."""

    STATES = {
        "frozen": ("Frozen", "#8E9799"),
        "thin": ("Thin", "#D4B083"),
        "baseline": ("Baseline", "#77967A"),
        "active_info": ("Active Information", "#6F89A8"),
        "volatility_burst": ("Volatility Burst", "#B56D6B"),
        "resolution_drift": ("Resolution Drift", "#AFA8B5"),
    }

    def plot(
        self,
        dataset: MarketDataset,
        by_category: bool = True,
        stacked: bool = True,
    ) -> plt.Figure:
        """
        Plot the percentage of observations in each state.

        Parameters
        ----------
        dataset : MarketDataset
            Contracts to plot; those without ``microstructure_state_name``
            are skipped.
        by_category : bool, default True
            Draw one bar per category instead of one pooled bar.
        stacked : bool, default True
            Stack the states in one bar; otherwise draw them side by side.

        Returns
        -------
        plt.Figure
        """
        if by_category:
            categories = dataset.categories
        else:
            categories = ["All"]

        regime_counts = {cat: {} for cat in categories}

        for contract in dataset:
            df = contract.data
            if "microstructure_state_name" not in df.columns:
                continue

            cat = contract.category if by_category else "All"
            for state, count in df["microstructure_state_name"].value_counts().items():
                regime_counts[cat][state] = regime_counts[cat].get(state, 0) + count

        all_regimes = set()
        for cat_regimes in regime_counts.values():
            all_regimes.update(cat_regimes.keys())

        if not all_regimes:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No regime data available", ha="center", va="center")
            return fig

        all_regimes = [state for state in self.STATES if state in all_regimes]
        regime_data = {regime: [] for regime in all_regimes}

        for cat in categories:
            cat_total = sum(regime_counts[cat].values()) or 1
            for regime in all_regimes:
                count = regime_counts[cat].get(regime, 0)
                regime_data[regime].append(count / cat_total * 100)

        fig, ax = plt.subplots(figsize=self.plot_config.figsize.single)

        x = np.arange(len(categories))
        width = 0.7

        if stacked:
            bottom = np.zeros(len(categories))
            for regime in all_regimes:
                label, color = self.STATES[regime]
                ax.bar(
                    x,
                    regime_data[regime],
                    width,
                    label=label,
                    bottom=bottom,
                    color=color,
                )
                bottom += np.array(regime_data[regime])
        else:
            bar_width = width / len(all_regimes)
            for i, regime in enumerate(all_regimes):
                label, color = self.STATES[regime]
                offset = (i - len(all_regimes) / 2 + 0.5) * bar_width
                ax.bar(
                    x + offset,
                    regime_data[regime],
                    bar_width,
                    label=label,
                    color=color,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=45, ha="right")
        ax.set_ylabel("Regime Occupancy (%)")
        ax.set_title("Microstructure Regime Occupancy by Category")
        ax.legend(loc="upper right", bbox_to_anchor=(1.15, 1))
        ax.set_ylim(0, 105)

        fig.tight_layout()

        return fig


class PlotManager:
    """
    Hold one instance of each plotter and write the diagnostic figure set.

    Parameters
    ----------
    config : ELTRConfig, optional
        Pipeline configuration; defaults to get_config().
    """

    def __init__(self, config: ELTRConfig | None = None):
        self.config = config or get_config()

        self.category = CategoryPlotter(config)
        self.spread_tightening = SpreadTighteningPlotter(config)
        self.liquidity_trajectory = LiquidityTrajectoryPlotter(config)
        self.volatility_burst = VolatilityBurstPlotter(config)
        self.regime_occupancy = RegimeOccupancyPlotter(config)

    def generate_dataset_report(
        self,
        dataset: MarketDataset,
        output_dir: Path | None = None,
    ) -> list[Path]:
        """
        Write the diagnostic figures listed in the module docstring.

        Parameters
        ----------
        dataset : MarketDataset
            Contracts to plot.
        output_dir : Path, optional
            Output directory; defaults to ``config.output.figures_path``.

        Returns
        -------
        list of Path
            Paths of the written figures.
        """
        if output_dir is None:
            output_dir = self.config.output.figures_path

        output_dir = Path(output_dir)
        saved = []

        logger.info(f"Generating dataset plots for {len(dataset)} contracts")

        fig = self.category.plot(dataset, metric="volume", plot_type="bar")
        path = self.category.save(fig, "category_volume_comparison", output_dir)
        saved.append(path)

        fig = self.category.plot_stacked_timeseries(dataset, metric="volume")
        path = self.category.save(fig, "stacked_volume", output_dir)
        saved.append(path)

        logger.info("Generating lifecycle and regime plots...")

        fig = self.spread_tightening.plot(dataset, n_bins=50, by_category=True)
        path = self.spread_tightening.save(fig, "spread_tightening_curve", output_dir)
        saved.append(path)

        fig = self.liquidity_trajectory.plot(dataset, metric="volume", n_bins=50)
        path = self.liquidity_trajectory.save(fig, "liquidity_trajectory", output_dir)
        saved.append(path)

        fig = self.volatility_burst.plot(dataset, n_bins=20)
        path = self.volatility_burst.save(fig, "volatility_burst_map", output_dir)
        saved.append(path)

        fig = self.regime_occupancy.plot(dataset, by_category=True, stacked=True)
        path = self.regime_occupancy.save(fig, "regime_occupancy", output_dir)
        saved.append(path)

        logger.info(f"Generated {len(saved)} dataset figures")
        return saved
