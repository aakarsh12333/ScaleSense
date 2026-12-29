"""Data models for the ScaleSense intelligence engine."""

from dataclasses import dataclass
from enum import Enum

from scalesense.scaling.models import ScalingMethod


class OutlierSeverity(str, Enum):
    """Severity classification for detected outliers."""

    NONE = "none"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


class DistributionType(str, Enum):
    """Classification of numerical feature distributions."""

    APPROXIMATELY_NORMAL = "approximately_normal"
    POSITIVELY_SKEWED = "positively_skewed"
    NEGATIVELY_SKEWED = "negatively_skewed"
    CONSTANT = "constant"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class FeatureAnalysis:
    """Combined statistical analysis of one numerical feature."""

    feature_name: str
    skewness: float | None
    outlier_count: int
    outlier_percentage: float
    zero_percentage: float
    minimum: float | None
    maximum: float | None
    distribution: DistributionType
    outlier_severity: OutlierSeverity


@dataclass(frozen=True, slots=True)
class ScalingRecommendation:
    """Scaling recommendation for an individual feature."""

    feature_name: str
    method: ScalingMethod
    confidence: float
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DecisionReport:
    """Complete intelligence report for a dataset."""

    recommendations: tuple[ScalingRecommendation, ...]
    analyses: tuple[FeatureAnalysis, ...]
    summary: str
