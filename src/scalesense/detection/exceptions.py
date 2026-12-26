
"""Custom exceptions for outlier detection."""


class DetectionError(Exception):
    """Base exception for outlier detection."""


class InvalidDetectionInputError(DetectionError):
    """Raised when detection input or parameters are invalid."""
