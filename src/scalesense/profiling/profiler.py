
"""Dataset profiling and statistical analysis."""

import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
)

from scalesense.profiling.exceptions import InvalidDatasetError
from scalesense.profiling.models import ColumnProfile, DatasetProfile


def _to_python_scalar(value):
    """Convert NumPy and Pandas scalar values into Python values."""
    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        value = value.item()

    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()

    return value


def _infer_column_type(series: pd.Series) -> str:
    """Determine the logical type of a column."""

    if is_bool_dtype(series.dtype):
        return "boolean"

    if is_datetime64_any_dtype(series.dtype):
        return "datetime"

    if is_numeric_dtype(series.dtype):
        return "numerical"

    return "categorical"


def _profile_column(name: str, series: pd.Series) -> ColumnProfile:
    """Generate a profile for an individual column."""

    missing_count = int(series.isna().sum())
    row_count = len(series)

    missing_percentage = (
        (missing_count / row_count) * 100 if row_count else 0.0
    )

    non_null = series.dropna()
    inferred_type = _infer_column_type(series)

    profile = {
        "name": str(name),
        "dtype": str(series.dtype),
        "inferred_type": inferred_type,
        "non_null_count": len(non_null),
        "missing_count": missing_count,
        "missing_percentage": round(missing_percentage, 2),
        "unique_count": int(non_null.nunique()),
    }

    if inferred_type == "numerical":
        values = non_null.astype(float)

        profile.update({
            "mean": (
                float(values.mean()) if not values.empty else None
            ),
            "median": (
                float(values.median()) if not values.empty else None
            ),
            "standard_deviation": (
                float(values.std())
                if len(values) > 1 else None
            ),
            "minimum": (
                float(values.min()) if not values.empty else None
            ),
            "maximum": (
                float(values.max()) if not values.empty else None
            ),
            "skewness": (
                float(values.skew())
                if len(values) >= 3 else None
            ),
        })

    elif inferred_type == "datetime":
        profile.update({
            "minimum": _to_python_scalar(non_null.min())
            if not non_null.empty else None,
            "maximum": _to_python_scalar(non_null.max())
            if not non_null.empty else None,
        })

    return ColumnProfile(**profile)


def profile_dataset(dataframe: pd.DataFrame) -> DatasetProfile:
    """
    Analyze dataset structure, quality and statistical characteristics.

    Args:
        dataframe: Dataset loaded into a Pandas DataFrame.

    Returns:
        A structured DatasetProfile.

    Raises:
        InvalidDatasetError: If the input is invalid or has no columns.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise InvalidDatasetError(
            "Input must be a Pandas DataFrame."
        )

    if dataframe.empty or dataframe.shape[1] == 0:
        raise InvalidDatasetError(
            "Cannot profile an empty dataset."
        )

    columns = tuple(
        _profile_column(str(dataframe.columns[index]), dataframe.iloc[:, index])
        for index in range(dataframe.shape[1])
    )

    return DatasetProfile(
        row_count=len(dataframe),
        column_count=len(dataframe.columns),
        duplicate_row_count=int(dataframe.duplicated().sum()),
        memory_usage_bytes=int(
            dataframe.memory_usage(index=True, deep=True).sum()
        ),
        columns=columns,
    )
