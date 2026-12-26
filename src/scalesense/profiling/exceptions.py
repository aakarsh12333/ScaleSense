
"""Custom exceptions for dataset profiling."""


class ProfilingError(Exception):
    """Base exception for profiling-related errors."""


class InvalidDatasetError(ProfilingError):
    """Raised when a dataset cannot be profiled."""
