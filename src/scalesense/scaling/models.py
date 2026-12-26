"""Data models for the ScaleSense scaling module."""

from dataclasses import dataclass
from enum import Enum


class ScalingMethod(str, Enum):
    """Supported feature scaling algorithms."""

    ROBUST = "robust"
    STANDARD = "standard"
    MINMAX = "minmax"
    MAXABS = "maxabs"


@dataclass(frozen=True, slots=True)
class ScalingConfig:
    """Configuration used by the scaling engine."""

    method: ScalingMethod

    feature_range: tuple[float, float] = (0.0, 1.0)

    quantile_range: tuple[float, float] = (25.0, 75.0)

    def __post_init__(self) -> None:
        """Validate scaling configuration."""

        if not isinstance(self.method, ScalingMethod):
            raise ValueError("method must be a ScalingMethod.")

        lower, upper = self.feature_range

        if lower >= upper:
            raise ValueError(
                "feature_range lower bound must be smaller than upper bound."
            )

        lower_q, upper_q = self.quantile_range

        if not (0 <= lower_q < upper_q <= 100):
            raise ValueError("quantile_range must satisfy 0 <= lower < upper <= 100.")


@dataclass(frozen=True, slots=True)
class ScalingResult:
    """Metadata describing a completed scaling operation."""

    method: ScalingMethod
    feature_names: tuple[str, ...]
    n_samples: int
    n_features: int
    explanation: str

    def __post_init__(self) -> None:
        """Validate scaling result metadata."""

        if self.n_samples < 0:
            raise ValueError("n_samples cannot be negative.")

        if self.n_features < 0:
            raise ValueError("n_features cannot be negative.")

        if len(self.feature_names) != self.n_features:
            raise ValueError("Number of feature names must match n_features.")

        if not self.explanation.strip():
            raise ValueError("explanation cannot be empty.")
