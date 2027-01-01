"""Data models for the ScaleSense reporting engine."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from math import isfinite
from numbers import Integral, Real


class ReportFormat(str, Enum):
    """Supported report output formats."""

    JSON = "json"
    MARKDOWN = "markdown"
    HTML = "html"
    CSV = "csv"


@dataclass(frozen=True, slots=True)
class ReportMetadata:
    """Metadata describing a generated report."""

    title: str
    project_name: str = "ScaleSense AI"
    generated_at: datetime | None = None
    description: str = ""

    def __post_init__(self) -> None:
        for name, value in (
            ("title", self.title),
            ("project_name", self.project_name),
            ("description", self.description),
        ):
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string.")

        if not self.title.strip():
            raise ValueError("Report title cannot be empty.")

        if not self.project_name.strip():
            raise ValueError("Project name cannot be empty.")

        if self.generated_at is not None and not isinstance(
            self.generated_at, datetime
        ):
            raise TypeError("generated_at must be a datetime or None.")


@dataclass(frozen=True, slots=True)
class FeatureReport:
    """Reporting information for one processed feature."""

    feature_name: str
    recommended_scaler: str
    applied_scaler: str
    reason: str
    outlier_count: int = 0
    outlier_percentage: float = 0.0

    def __post_init__(self) -> None:
        for name, value in (
            ("feature_name", self.feature_name),
            ("recommended_scaler", self.recommended_scaler),
            ("applied_scaler", self.applied_scaler),
            ("reason", self.reason),
        ):
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string.")

        if not self.feature_name.strip():
            raise ValueError("Feature name cannot be empty.")

        if not self.recommended_scaler.strip():
            raise ValueError("Recommended scaler cannot be empty.")

        if not self.applied_scaler.strip():
            raise ValueError("Applied scaler cannot be empty.")

        if not isinstance(self.outlier_count, Integral) or isinstance(
            self.outlier_count, bool
        ):
            raise TypeError("outlier_count must be an integer.")

        if self.outlier_count < 0:
            raise ValueError("Outlier count cannot be negative.")

        if not isinstance(self.outlier_percentage, Real) or isinstance(
            self.outlier_percentage, bool
        ):
            raise TypeError("outlier_percentage must be numeric.")

        if not isfinite(self.outlier_percentage):
            raise ValueError("Outlier percentage must be finite.")

        if not 0.0 <= self.outlier_percentage <= 100.0:
            raise ValueError("Outlier percentage must be between 0 and 100.")


@dataclass(frozen=True, slots=True)
class OutlierSummary:
    """Summary of detected outliers in a feature."""

    feature_name: str
    detection_method: str
    outlier_count: int
    outlier_percentage: float
    severity: str = "unknown"

    def __post_init__(self) -> None:
        for name, value in (
            ("feature_name", self.feature_name),
            ("detection_method", self.detection_method),
            ("severity", self.severity),
        ):
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string.")

        if not self.feature_name.strip():
            raise ValueError("Feature name cannot be empty.")

        if not self.detection_method.strip():
            raise ValueError("Detection method cannot be empty.")

        if not isinstance(self.outlier_count, Integral) or isinstance(
            self.outlier_count, bool
        ):
            raise TypeError("outlier_count must be an integer.")

        if self.outlier_count < 0:
            raise ValueError("Outlier count cannot be negative.")

        if not isinstance(self.outlier_percentage, Real) or isinstance(
            self.outlier_percentage, bool
        ):
            raise TypeError("outlier_percentage must be numeric.")

        if not isfinite(self.outlier_percentage):
            raise ValueError("Outlier percentage must be finite.")

        if not 0.0 <= self.outlier_percentage <= 100.0:
            raise ValueError("Outlier percentage must be between 0 and 100.")


@dataclass(frozen=True, slots=True)
class ScalingComparison:
    """Statistical comparison before and after scaling."""

    feature_name: str
    original_mean: float
    original_std: float
    scaled_mean: float
    scaled_std: float
    original_min: float
    original_max: float
    scaled_min: float
    scaled_max: float

    def __post_init__(self) -> None:
        if not isinstance(self.feature_name, str):
            raise TypeError("feature_name must be a string.")

        if not self.feature_name.strip():
            raise ValueError("Feature name cannot be empty.")

        values = (
            self.original_mean,
            self.original_std,
            self.scaled_mean,
            self.scaled_std,
            self.original_min,
            self.original_max,
            self.scaled_min,
            self.scaled_max,
        )

        if any(
            not isinstance(value, Real) or isinstance(value, bool) for value in values
        ):
            raise TypeError("Comparison values must be numeric.")

        if not all(isfinite(value) for value in values):
            raise ValueError("Comparison values must be finite.")

        if self.original_std < 0 or self.scaled_std < 0:
            raise ValueError("Standard deviation cannot be negative.")

        if self.original_min > self.original_max:
            raise ValueError("Original minimum exceeds maximum.")

        if self.scaled_min > self.scaled_max:
            raise ValueError("Scaled minimum exceeds maximum.")


@dataclass(frozen=True, slots=True)
class ReportSection:
    """A titled section of a generated report."""

    title: str
    content: str
    order: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.title, str):
            raise TypeError("Section title must be a string.")

        if not isinstance(self.content, str):
            raise TypeError("Section content must be a string.")

        if not self.title.strip():
            raise ValueError("Section title cannot be empty.")

        if not isinstance(self.order, Integral) or isinstance(self.order, bool):
            raise TypeError("Section order must be an integer.")

        if self.order < 0:
            raise ValueError("Section order cannot be negative.")


@dataclass(frozen=True, slots=True)
class GeneratedReport:
    """Complete structured output of the reporting engine."""

    metadata: ReportMetadata
    sections: tuple[ReportSection, ...] = field(default_factory=tuple)
    feature_reports: tuple[FeatureReport, ...] = field(default_factory=tuple)
    outlier_summaries: tuple[OutlierSummary, ...] = field(default_factory=tuple)
    comparisons: tuple[ScalingComparison, ...] = field(default_factory=tuple)
    output_format: ReportFormat = ReportFormat.MARKDOWN

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, ReportMetadata):
            raise TypeError("metadata must be a ReportMetadata instance.")

        if not isinstance(self.output_format, ReportFormat):
            raise TypeError("output_format must be a ReportFormat.")

        collections = (
            (self.sections, ReportSection, "sections"),
            (self.feature_reports, FeatureReport, "feature_reports"),
            (self.outlier_summaries, OutlierSummary, "outlier_summaries"),
            (self.comparisons, ScalingComparison, "comparisons"),
        )

        for items, expected_type, name in collections:
            if not isinstance(items, tuple):
                raise TypeError(f"{name} must be a tuple.")

            if not all(isinstance(item, expected_type) for item in items):
                raise TypeError(
                    f"All items in {name} must be {expected_type.__name__} instances."
                )
