"""
Market microstructure measures and state classification.

Modules:
    - regimes.py: six-state microstructure classification (Section 3.2)
    - spread.py: bid-ask spread percentiles and collapse slope
    - liquidity.py: depth and liquidity resilience
    - bursts.py: volume and volatility surge detection
    - analysis.py: per-contract microstructure summary
"""

from src.microstructure.analysis import (
    MicrostructureAnalyzer,
    MicrostructureMetrics,
)
from src.microstructure.bursts import (
    SurgeEvent,
    detect_volatility_surges,
    detect_volume_surges,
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
    "MicrostructureAnalyzer",
    "MicrostructureMetrics",
    "MicrostructureState",
    "SurgeEvent",
    "compute_depth_resilience",
    "compute_liquidity_resilience",
    "compute_microstructure_regime",
    "compute_spread_collapse_slope",
    "compute_spread_percentiles",
    "detect_volatility_surges",
    "detect_volume_surges",
]
