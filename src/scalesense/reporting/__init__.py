"""Public API for ScaleSense reporting."""

from scalesense.reporting.exceptions import (
    ReportExportError,
    ReportFormattingError,
    ReportGenerationError,
    ReportingError,
    UnsupportedReportFormatError,
)

from scalesense.reporting.exporter import ReportExporter
from scalesense.reporting.formatter import ReportFormatter

from scalesense.reporting.generator import ReportGenerator

from scalesense.reporting.models import (
    FeatureReport,
    GeneratedReport,
    OutlierSummary,
    ReportFormat,
    ReportMetadata,
    ReportSection,
    ScalingComparison,
)

__all__ = [
    "FeatureReport",
    "GeneratedReport",
    "OutlierSummary",
    "ReportExportError",
    "ReportExporter",
    "ReportFormat",
    "ReportFormatter",
    "ReportFormattingError",
    "ReportGenerationError",
    "ReportGenerator",
    "ReportMetadata",
    "ReportSection",
    "ReportingError",
    "ScalingComparison",
    "UnsupportedReportFormatError",
]
