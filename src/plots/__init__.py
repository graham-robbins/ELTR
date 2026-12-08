"""
Visualization module for ELTR platform.

Provides plotting capabilities for prediction market analysis.

Research plot types include:
- Spread Tightening Curves
- Liquidity Trajectories
- Volatility Burst Maps
- Regime Occupancy Diagrams
- Category Fingerprints
"""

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
