"""Custom exceptions for the ScaleSense scaling module."""


class ScalingError(Exception):
    """Base exception for scaling-related errors."""


class InvalidScalingInputError(ScalingError):
    """Raised when the scaling input is invalid."""


class ScalingExecutionError(ScalingError):
    """Raised when a scaling operation cannot be completed."""
