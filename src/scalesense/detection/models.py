
"""Data models for outlier detection."""

from dataclasses import dataclass
from typing import Literal

DetectionMethod = Literal["iqr", "zscore"]


@dataclass(frozen=True, slots=True)
class ColumnOutlierResult:
    """Outlier analysis results for one numerical column."""

    column_name: str
    method: DetectionMethod
    threshold: float
    lower_bound: float
    upper_bound: float
    valid_count: int
    skipped_count: int
    outlier_positions: tuple[int, ...]
    outlier_values: tuple[float, ...]

    @property
    def outlier_count(self) -> int:
        """Return the number of detected outliers."""
        return len(self.outlier_positions)

    @property
    def outlier_percentage(self) -> float:
        """Return the percentage of valid observations flagged."""
        if self.valid_count == 0:
            return 0.0

        return round(
            (self.outlier_count / self.valid_count) * 100,
            2,
        )


@dataclass(frozen=True, slots=True)
class OutlierReport:
    """Complete outlier detection report."""

    method: DetectionMethod
    columns: tuple[ColumnOutlierResult, ...]

    @property
    def total_outliers(self) -> int:
        """Return total outliers across all analyzed columns."""
        return sum(column.outlier_count for column in self.columns)
