
"""Outlier detection package."""

from scalesense.detection.detector import detect_outliers
from scalesense.detection.models import (
    ColumnOutlierResult,
    OutlierReport,
)

__all__ = [
    "ColumnOutlierResult",
    "OutlierReport",
    "detect_outliers",
]
