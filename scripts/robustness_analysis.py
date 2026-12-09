"""
State shares under alternative classification parameters (Section 3.6).

Runs the pipeline's own loader, cleaner, features and classifier
(compute_microstructure_regime), varying one parameter at a time, and
bootstraps the default-specification shares by resampling contracts with
replacement. Shares are percentages of all observations pooled over
contracts.

Usage:
    python scripts/robustness_analysis.py

Writes output/robustness/robustness_table.csv and bootstrap_ci.csv.
"""

from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.clean.cleaner import DataCleaner  # noqa: E402
from src.features.feature_engineering import FeatureEngineer  # noqa: E402
from src.ingest.kalshi_loader import KalshiDataLoader  # noqa: E402
from src.microstructure.regimes import compute_microstructure_regime  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.export import STATE_NAMES  # noqa: E402

SPECIFICATIONS = {
    "Default": {},
    "θ_F = 0.05": {"frozen_volume_threshold": 0.05},
    "θ_F = 0.15": {"frozen_volume_threshold": 0.15},
    "θ_T = 0.075": {"thin_spread_threshold": 0.075},
    "θ_T = 0.225": {"thin_spread_threshold": 0.225},
    "θ_A = 1.0": {"active_volume_zscore": 1.0},
    "θ_A = 2.0": {"active_volume_zscore": 2.0},
    "κ = 1.5": {"burst_volatility_k": 1.5},
    "κ = 3.5": {"burst_volatility_k": 3.5},
    "W = 10": {"rolling_window": 10},
    "W = 30": {"rolling_window": 30},
}
N_BOOTSTRAP = 1000
SEED = 42


def state_counts() -> dict[str, pd.DataFrame]:
    """Return, for each specification, observation counts by contract (rows) and state."""
    config = load_config(ROOT / "config" / "default.yaml")
    dataset = KalshiDataLoader(config).load_all(min_observations=config.cleaning.min_observations)
    dataset, _ = DataCleaner(config).clean_dataset(dataset)
    engineer = FeatureEngineer(config)
    defaults = asdict(config.microstructure.regime_classification)

    rows: dict[str, list[pd.Series]] = {name: [] for name in SPECIFICATIONS}
    for contract in dataset:
        df = engineer.engineer_features(contract).data
        for name, overrides in SPECIFICATIONS.items():
            states = compute_microstructure_regime(df, **{**defaults, **overrides})
            rows[name].append(
                states["microstructure_state_name"].value_counts().rename(contract.contract_id)
            )
    return {
        name: pd.DataFrame(series).reindex(columns=STATE_NAMES).fillna(0)
        for name, series in rows.items()
    }


def main() -> None:
    output_dir = ROOT / "output" / "robustness"
    output_dir.mkdir(parents=True, exist_ok=True)

    counts = state_counts()

    table = pd.DataFrame({name: 100 * c.sum() / c.to_numpy().sum() for name, c in counts.items()}).T
    table["n_obs"] = [int(c.to_numpy().sum()) for c in counts.values()]
    table.index.name = "specification"
    table.to_csv(output_dir / "robustness_table.csv")
    print(table.round(2).to_string())

    default = counts["Default"].to_numpy()
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(default), size=(N_BOOTSTRAP, len(default)))
    resampled = default[draws].sum(axis=1)
    shares = 100 * resampled / resampled.sum(axis=1, keepdims=True)
    ci = pd.DataFrame(
        {
            "state": STATE_NAMES,
            "mean": shares.mean(axis=0),
            "std": shares.std(axis=0),
            "ci_2.5": np.percentile(shares, 2.5, axis=0),
            "ci_97.5": np.percentile(shares, 97.5, axis=0),
        }
    )
    ci.to_csv(output_dir / "bootstrap_ci.csv", index=False)
    print(ci.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
