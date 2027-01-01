"""Exceptions raised by the ScaleSense reporting engine."""


class ReportingError(Exception):
    """Base exception for reporting operations."""


class ReportGenerationError(ReportingError):
    """Raised when a report cannot be generated."""


class ReportFormattingError(ReportingError):
    """Raised when a report cannot be formatted."""


class UnsupportedReportFormatError(ReportingError):
    """Raised when a requested report format is unsupported."""
