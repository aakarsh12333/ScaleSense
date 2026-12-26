
"""Data models for dataset profiling."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ColumnProfile:
    """Statistical and structural information about a column."""

    name: str
    dtype: str
    inferred_type: str
    non_null_count: int
    missing_count: int
    missing_percentage: float
    unique_count: int

    mean: float | None = None
    median: float | None = None
    standard_deviation: float | None = None
    minimum: float | str | None = None
    maximum: float | str | None = None
    skewness: float | None = None


@dataclass(frozen=True, slots=True)
class DatasetProfile:
    """Overall structural and quality information about a dataset."""

    row_count: int
    column_count: int
    duplicate_row_count: int
    memory_usage_bytes: int
    columns: tuple[ColumnProfile, ...]
