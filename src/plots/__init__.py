"""Diagnostic figures written by the pipeline; see src.plots.plotting."""

from src.plots.plotting import (
    BasePlotter,
    CategoryFingerprintPlotter,
    CategoryPlotter,
    HeatmapPlotter,
    LiquidityTrajectoryPlotter,
    PlotManager,
    RegimeOccupancyPlotter,
    SpreadTighteningPlotter,
    VolatilityBurstPlotter,
    generate_all_plots,
)

__all__ = [
    "PlotManager",
    "BasePlotter",
    "HeatmapPlotter",
    "CategoryPlotter",
    "SpreadTighteningPlotter",
    "LiquidityTrajectoryPlotter",
    "VolatilityBurstPlotter",
    "RegimeOccupancyPlotter",
    "CategoryFingerprintPlotter",
    "generate_all_plots",
]
