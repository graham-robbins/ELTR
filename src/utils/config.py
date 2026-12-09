"""
Typed configuration for the pipeline.

Each top-level section of ``config/default.yaml`` maps to a dataclass below.
`load_config` builds an `ELTRConfig` from a YAML file, and `get_config` returns
a process-wide instance loaded from the default file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    """Paths to the Kalshi data; relative paths resolve against the working directory."""

    base_path: str = "data/kalshi/kalshi_data_pull_v2"
    csv_output: str = "csv_output"
    metadata_file: str = "metadata.csv"
    schema_file: str = "schema_mapping.json"

    @property
    def csv_path(self) -> Path:
        return Path(self.base_path) / self.csv_output

    @property
    def metadata_path(self) -> Path:
        return Path(self.base_path) / self.metadata_file

    @property
    def schema_path(self) -> Path:
        return Path(self.base_path) / self.schema_file


@dataclass
class OutputConfig:
    """Output directory configuration."""

    base_path: str = "output"
    figures: str = "figures"
    tables: str = "tables"
    reports: str = "reports"

    @property
    def figures_path(self) -> Path:
        return Path(self.base_path) / self.figures

    @property
    def tables_path(self) -> Path:
        return Path(self.base_path) / self.tables


@dataclass
class CleaningConfig:
    """
    Data cleaning parameters.

    ``min_price`` and ``max_price`` are in cents, the unit of the source files.
    ``max_spread_pct`` is a fraction, not a percentage.
    """

    min_observations: int = 50
    winsorize_limits: tuple[float, float] = (0.01, 0.01)
    max_spread_pct: float = 0.50
    min_price: int = 1
    max_price: int = 99
    max_gap_minutes: int = 60
    imputation_method: str = "forward_fill"
    drop_zero_volume_only: bool = False

    def __post_init__(self):
        """Validate values and lowercase ``imputation_method``."""
        if self.min_observations < 0:
            raise ValueError(f"min_observations must be non-negative, got {self.min_observations}")
        if not (0 <= self.winsorize_limits[0] <= 0.5 and 0 <= self.winsorize_limits[1] <= 0.5):
            raise ValueError(
                f"winsorize_limits must be between 0 and 0.5, got {self.winsorize_limits}"
            )
        if not (0 < self.max_spread_pct <= 1):
            raise ValueError(f"max_spread_pct must be between 0 and 1, got {self.max_spread_pct}")
        if self.min_price < 0:
            raise ValueError(f"min_price must be non-negative, got {self.min_price}")
        if self.max_price <= self.min_price:
            raise ValueError(
                f"max_price ({self.max_price}) must be greater than min_price ({self.min_price})"
            )
        if self.max_gap_minutes <= 0:
            raise ValueError(f"max_gap_minutes must be positive, got {self.max_gap_minutes}")
        valid_methods = {"forward_fill", "backward_fill", "linear", "midpoint", "drop"}
        normalized_method = self.imputation_method.lower()
        if normalized_method not in valid_methods:
            raise ValueError(
                f"imputation_method must be one of {valid_methods}, got {self.imputation_method}"
            )
        object.__setattr__(self, "imputation_method", normalized_method)


@dataclass
class RollingWindowConfig:
    """Windows, in observations, for the rolling return volatility features."""

    short: int = 5
    medium: int = 15
    long: int = 60

    def __post_init__(self):
        """Validate window sizes are positive and in order."""
        if self.short <= 0:
            raise ValueError(f"short window must be positive, got {self.short}")
        if self.medium <= 0:
            raise ValueError(f"medium window must be positive, got {self.medium}")
        if self.long <= 0:
            raise ValueError(f"long window must be positive, got {self.long}")
        if not (self.short <= self.medium <= self.long):
            raise ValueError(
                f"Windows must satisfy short <= medium <= long, "
                f"got short={self.short}, medium={self.medium}, long={self.long}"
            )


@dataclass
class VolatilityConfig:
    """Volatility calculation parameters."""

    min_periods: int = 3
    annualization_factor: int = 525600  # minutes per year


@dataclass
class LiquidityConfig:
    """Liquidity metric parameters."""

    volume_ma_window: int = 20


@dataclass
class SpreadConfig:
    """Spread calculation parameters."""

    basis_points: bool = True


@dataclass
class FeatureConfig:
    """Feature engineering configuration."""

    rolling_windows: RollingWindowConfig = field(default_factory=RollingWindowConfig)
    volatility: VolatilityConfig = field(default_factory=VolatilityConfig)
    liquidity: LiquidityConfig = field(default_factory=LiquidityConfig)
    spread: SpreadConfig = field(default_factory=SpreadConfig)


@dataclass
class NormalizationConfig:
    """Normalization method per metric for cross-contract comparison."""

    spread: str = "zscore"
    volume: str = "percentile"
    depth: str = "minmax"
    volatility: str = "zscore"
    price: str = "minmax"
    default: str = "zscore"


@dataclass
class TimeBinningConfig:
    """
    Time binning for cross-contract aggregation.

    ``n_bins`` is the number of lifecycle bins used in the exported tables (50 in the paper).
    """

    mode: str = "lifecycle"
    n_bins: int = 50
    event_window_hours_pre: int = 24
    event_window_hours_post: int = 4

    def __post_init__(self):
        """Validate values and lowercase ``mode``."""
        valid_modes = {"lifecycle", "tts", "event_aligned", "calendar"}
        normalized_mode = self.mode.lower()
        if normalized_mode not in valid_modes:
            raise ValueError(f"mode must be one of {valid_modes}, got {self.mode}")
        object.__setattr__(self, "mode", normalized_mode)
        if self.n_bins <= 0:
            raise ValueError(f"n_bins must be positive, got {self.n_bins}")
        if self.event_window_hours_pre <= 0:
            raise ValueError(
                f"event_window_hours_pre must be positive, got {self.event_window_hours_pre}"
            )
        if self.event_window_hours_post <= 0:
            raise ValueError(
                f"event_window_hours_post must be positive, got {self.event_window_hours_post}"
            )


@dataclass
class EventAlignmentConfig:
    """Event alignment parameters."""

    interpolation_grid_minutes: int = 1
    grid_hours_pre: int = 24
    grid_hours_post: int = 4

    def __post_init__(self):
        """Validate alignment parameters."""
        if self.interpolation_grid_minutes <= 0:
            raise ValueError(
                f"interpolation_grid_minutes must be positive, got {self.interpolation_grid_minutes}"
            )


@dataclass
class SurgeDetectionConfig:
    """Surge detection parameters."""

    volume_threshold: float = 2.0
    volatility_threshold: float = 2.0
    lookback_window: int = 30

    def __post_init__(self):
        """Validate surge detection parameters."""
        if self.volume_threshold <= 0:
            raise ValueError(f"volume_threshold must be positive, got {self.volume_threshold}")
        if self.volatility_threshold <= 0:
            raise ValueError(
                f"volatility_threshold must be positive, got {self.volatility_threshold}"
            )
        if self.lookback_window <= 0:
            raise ValueError(f"lookback_window must be positive, got {self.lookback_window}")


@dataclass
class RegimeDetectionConfig:
    """Pre-game window and halftime buffer for `EventRegime`, not the six microstructure states."""

    pregame_hours: int = 24
    halftime_buffer_minutes: int = 15


@dataclass
class RegimeClassificationConfig:
    """
    Thresholds for the six microstructure states (Section 3.2).

    Notes
    -----
    The three Resolution Drift quantile levels apply per contract to its
    minutes with positive volume. s̃* is the larger of the spread quantile and
    0.05. That 0.05 floor and the rolling window W = 20 are not set here: they
    are hard-coded in `compute_microstructure_regime` and
    `MicrostructureRegimeFeatures`.
    """

    frozen_volume_threshold: float = 0.1  # θ_F, Eq. 8
    thin_spread_threshold: float = 0.15  # θ_T, Eq. 9
    active_volume_zscore: float = 1.5  # θ_A, Eq. 11
    burst_volatility_k: float = 2.5  # κ, Eq. 12
    burst_volume_multiplier: float = 1.5  # λ, Eq. 12
    resolution_lifecycle_threshold: float = 0.90  # ℓ*, Eq. 13
    resolution_spread_threshold: float = 0.05  # quantile level for s̃*, Eq. 13
    resolution_volume_quantile: float = 0.25  # quantile level for v*, Eq. 13
    resolution_volatility_quantile: float = 0.25  # quantile level for σ*, Eq. 13


@dataclass
class MicrostructureConfig:
    """Microstructure analysis configuration."""

    event_alignment: EventAlignmentConfig = field(default_factory=EventAlignmentConfig)
    surge_detection: SurgeDetectionConfig = field(default_factory=SurgeDetectionConfig)
    regime_detection: RegimeDetectionConfig = field(default_factory=RegimeDetectionConfig)
    regime_classification: RegimeClassificationConfig = field(
        default_factory=RegimeClassificationConfig
    )


@dataclass
class FigsizeConfig:
    """Figure sizes as (width, height) in inches."""

    single: tuple[int, int] = (12, 6)
    quad: tuple[int, int] = (14, 10)
    heatmap: tuple[int, int] = (16, 12)


@dataclass
class PlotConfig:
    """Plotting configuration."""

    style: str = "seaborn-v0_8-whitegrid"
    figsize: FigsizeConfig = field(default_factory=FigsizeConfig)
    dpi: int = 150
    colormap: str = "RdYlGn"
    category_colors: dict[str, str] = field(
        default_factory=lambda: {
            "Sports": "#1f77b4",
            "Politics": "#ff7f0e",
            "Economics": "#2ca02c",
            "Weather": "#d62728",
            "Culture": "#9467bd",
        }
    )
    save_format: str = "png"
    transparent: bool = False


@dataclass
class TimezoneConfig:
    """Timezone settings; `TimestampParser` ignores both and stores timestamps in UTC."""

    input: str = "UTC"
    output: str = "America/New_York"


@dataclass
class LoggingConfig:
    """Logging configuration."""

    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: str = "logs/eltr.log"


@dataclass
class PipelineConfig:
    """Pipeline execution configuration."""

    parallel_workers: int = 4


@dataclass
class ELTRConfig:
    """Top-level configuration; one field per section of ``config/default.yaml``."""

    data: DataConfig = field(default_factory=DataConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    categories: list[str] = field(
        default_factory=lambda: ["Sports", "Politics", "Economics", "Weather", "Culture"]
    )
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    time_binning: TimeBinningConfig = field(default_factory=TimeBinningConfig)
    microstructure: MicrostructureConfig = field(default_factory=MicrostructureConfig)
    plots: PlotConfig = field(default_factory=PlotConfig)
    timezone: TimezoneConfig = field(default_factory=TimezoneConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)


def _parse_nested_config(data: dict[str, Any], config_class: type) -> Any:
    """Build ``config_class`` from ``data``, recursing into nested dataclass fields."""
    if not isinstance(data, dict):
        return data

    field_types = {f.name: f.type for f in config_class.__dataclass_fields__.values()}
    parsed = {}

    for key, value in data.items():
        if key in field_types:
            field_type = field_types[key]
            if isinstance(value, dict) and hasattr(field_type, "__dataclass_fields__"):
                parsed[key] = _parse_nested_config(value, field_type)
            elif isinstance(value, list) and key == "winsorize_limits":
                parsed[key] = tuple(value)
            elif isinstance(value, list) and key in ("single", "quad", "heatmap"):
                parsed[key] = tuple(value)
            else:
                parsed[key] = value

    return config_class(**parsed)


def load_config(config_path: str | Path | None = None) -> ELTRConfig:
    """
    Load configuration from a YAML file.

    Sections and keys that the file omits keep their dataclass defaults.

    Parameters
    ----------
    config_path : str | Path | None
        YAML file to read; ``config/default.yaml`` in the repository root if None.

    Returns
    -------
    ELTRConfig
        The configuration.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    TypeError
        If a section contains a key that its dataclass does not define.
    ValueError
        If a value fails its section's validation.
    """
    if config_path is None:
        project_root = Path(__file__).parent.parent.parent
        config_path = project_root / "config" / "default.yaml"

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path) as f:
        raw_config = yaml.safe_load(f)

    config = ELTRConfig()

    if "data" in raw_config:
        config.data = DataConfig(**raw_config["data"])

    if "output" in raw_config:
        config.output = OutputConfig(**raw_config["output"])

    if "categories" in raw_config:
        config.categories = raw_config["categories"]

    if "cleaning" in raw_config:
        cleaning_data = raw_config["cleaning"]
        if "winsorize_limits" in cleaning_data:
            cleaning_data["winsorize_limits"] = tuple(cleaning_data["winsorize_limits"])
        config.cleaning = CleaningConfig(**cleaning_data)

    if "features" in raw_config:
        feat = raw_config["features"]
        config.features = FeatureConfig(
            rolling_windows=RollingWindowConfig(**feat.get("rolling_windows", {})),
            volatility=VolatilityConfig(**feat.get("volatility", {})),
            liquidity=LiquidityConfig(**feat.get("liquidity", {})),
            spread=SpreadConfig(**feat.get("spread", {})),
        )

    if "normalization" in raw_config:
        config.normalization = NormalizationConfig(**raw_config["normalization"])

    if "time_binning" in raw_config:
        config.time_binning = TimeBinningConfig(**raw_config["time_binning"])

    if "microstructure" in raw_config:
        micro = raw_config["microstructure"]
        config.microstructure = MicrostructureConfig(
            event_alignment=EventAlignmentConfig(**micro.get("event_alignment", {})),
            surge_detection=SurgeDetectionConfig(**micro.get("surge_detection", {})),
            regime_detection=RegimeDetectionConfig(**micro.get("regime_detection", {})),
            regime_classification=RegimeClassificationConfig(
                **micro.get("regime_classification", {})
            ),
        )

    if "plots" in raw_config:
        plot_data = raw_config["plots"]
        figsize_data = plot_data.pop("figsize", {})
        figsize = FigsizeConfig(
            single=tuple(figsize_data.get("single", [12, 6])),
            quad=tuple(figsize_data.get("quad", [14, 10])),
            heatmap=tuple(figsize_data.get("heatmap", [16, 12])),
        )
        config.plots = PlotConfig(figsize=figsize, **plot_data)

    if "timezone" in raw_config:
        config.timezone = TimezoneConfig(**raw_config["timezone"])

    if "logging" in raw_config:
        config.logging = LoggingConfig(**raw_config["logging"])

    if "pipeline" in raw_config:
        config.pipeline = PipelineConfig(**raw_config["pipeline"])

    return config


_global_config: ELTRConfig | None = None


def get_config() -> ELTRConfig:
    """
    Return the process-wide configuration.

    The first call loads ``config/default.yaml`` unless `set_config` has been
    called.

    Returns
    -------
    ELTRConfig
        The process-wide configuration.
    """
    global _global_config
    if _global_config is None:
        _global_config = load_config()
    return _global_config


def set_config(config: ELTRConfig) -> None:
    """
    Replace the process-wide configuration returned by `get_config`.

    Parameters
    ----------
    config : ELTRConfig
        New process-wide configuration.
    """
    global _global_config
    _global_config = config
