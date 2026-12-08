"""
Market microstructure measures and state classification.

Modules:
    - regimes.py: six-state microstructure classification (Section 3.2)
    - spread.py: bid-ask spread percentiles and collapse slope
    - liquidity.py: depth and liquidity resilience
    - bursts.py: volume and volatility surge detection
    - analysis.py: per-contract microstructure summary
    - event_alignment.py: event-aligned trajectory aggregation
"""

from src.microstructure.analysis import (
    MicrostructureAnalyzer,
    MicrostructureMetrics,
    analyze_microstructure,
)
from src.microstructure.bursts import (
    SurgeEvent,
    detect_volatility_surges,
    detect_volume_surges,
)
from src.microstructure.event_alignment import (
    AggregatedTrajectory,
    AlignedTrajectory,
    EventAligner,
    EventTrajectoryAnalyzer,
    TrajectoryAggregator,
    compute_event_trajectories,
)
from src.microstructure.liquidity import (
    compute_depth_resilience,
    compute_liquidity_resilience,
)
from src.microstructure.regimes import (
    MicrostructureState,
    compute_microstructure_regime,
)
from src.microstructure.spread import (
    compute_spread_collapse_slope,
    compute_spread_percentiles,
)

__all__ = [
    "AggregatedTrajectory",
    "AlignedTrajectory",
    "EventAligner",
    "EventTrajectoryAnalyzer",
    "MicrostructureAnalyzer",
    "MicrostructureMetrics",
    "MicrostructureState",
    "SurgeEvent",
    "TrajectoryAggregator",
    "analyze_microstructure",
    "compute_depth_resilience",
    "compute_event_trajectories",
    "compute_liquidity_resilience",
    "compute_microstructure_regime",
    "compute_spread_collapse_slope",
    "compute_spread_percentiles",
    "detect_volatility_surges",
    "detect_volume_surges",
]
