"""Exceptions for the ScaleSense reporting subsystem."""


class ReportingError(Exception):
    """Base exception for reporting operations."""


class ReportGenerationError(ReportingError):
    """Raised when report generation fails."""


class ReportFormattingError(ReportingError):
    """Raised when report formatting fails."""


class UnsupportedReportFormatError(ReportFormattingError):
    """Raised when a report format is unsupported."""


class ReportExportError(ReportingError):
    """Raised when exporting a report fails."""
