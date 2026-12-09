"""
ELTR: Episodic Liquidity and Trading Regimes in Prediction Markets.

Analysis code for the paper of the same name (paper.tex).
"""

__version__ = "1.0.0"

from src.clean import clean_market_data
from src.features import engineer_features
from src.ingest import load_kalshi_data
from src.microstructure import analyze_microstructure
from src.plots import generate_all_plots
from src.utils.config import ELTRConfig, get_config, load_config
from src.utils.types import ContractTimeseries, MarketDataset

__all__ = [
    "__version__",
    "ELTRConfig",
    "load_config",
    "get_config",
    "MarketDataset",
    "ContractTimeseries",
    "load_kalshi_data",
    "clean_market_data",
    "engineer_features",
    "analyze_microstructure",
    "generate_all_plots",
]
