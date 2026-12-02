
"""Custom exceptions for dataset ingestion."""


class DatasetError(Exception):
    """Base exception for dataset-related errors."""


class DatasetNotFoundError(DatasetError):
    """Raised when the requested dataset does not exist."""


class UnsupportedFileFormatError(DatasetError):
    """Raised when the supplied file format is unsupported."""


class EmptyDatasetError(DatasetError):
    """Raised when a dataset contains no usable rows."""


class DatasetReadError(DatasetError):
    """Raised when a dataset cannot be read correctly."""
