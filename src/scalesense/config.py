
"""Application configuration."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    """Immutable application settings."""

    app_name: str = "ScaleSense AI"
    version: str = "0.1.0"
    max_preview_rows: int = 100
    default_iqr_multiplier: float = 1.5
    default_scaling_range: tuple[float, float] = (0.0, 1.0)


DEFAULT_CONFIG = AppConfig()
