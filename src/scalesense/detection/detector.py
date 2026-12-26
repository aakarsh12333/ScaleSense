
"""Statistical outlier detection using IQR and Z-score."""

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from scalesense.detection.exceptions import InvalidDetectionInputError
from scalesense.detection.models import (
    ColumnOutlierResult,
    DetectionMethod,
    OutlierReport,
)


def _detect_column_outliers(
    name: str,
    series: pd.Series,
    method: DetectionMethod,
    threshold: float,
) -> ColumnOutlierResult:
    """Detect outliers in a single numerical column."""

    numeric = pd.to_numeric(series, errors="coerce")
    values = numeric.to_numpy(dtype=float, na_value=np.nan)

    valid_mask = np.isfinite(values)
    valid_values = values[valid_mask]

    positions = np.flatnonzero(valid_mask)
    skipped_count = len(values) - len(valid_values)

    if len(valid_values) == 0:
        lower_bound = float("-inf")
        upper_bound = float("inf")
        outlier_mask = np.zeros(0, dtype=bool)

    elif method == "iqr":
        q1, q3 = np.quantile(valid_values, [0.25, 0.75])
        iqr = q3 - q1

        lower_bound = float(q1 - threshold * iqr)
        upper_bound = float(q3 + threshold * iqr)

        outlier_mask = (
            (valid_values < lower_bound)
            | (valid_values > upper_bound)
        )

    else:
        mean = float(np.mean(valid_values))
        standard_deviation = float(np.std(valid_values))

        if standard_deviation == 0:
            lower_bound = mean
            upper_bound = mean
            outlier_mask = np.zeros(len(valid_values), dtype=bool)

        else:
            lower_bound = mean - threshold * standard_deviation
            upper_bound = mean + threshold * standard_deviation

            z_scores = np.abs(
                (valid_values - mean) / standard_deviation
            )

            outlier_mask = z_scores > threshold

    outlier_positions = positions[outlier_mask]
    outlier_values = valid_values[outlier_mask]

    return ColumnOutlierResult(
        column_name=name,
        method=method,
        threshold=threshold,
        lower_bound=float(lower_bound),
        upper_bound=float(upper_bound),
        valid_count=len(valid_values),
        skipped_count=skipped_count,
        outlier_positions=tuple(
            int(position) for position in outlier_positions
        ),
        outlier_values=tuple(
            float(value) for value in outlier_values
        ),
    )


def detect_outliers(
    dataframe: pd.DataFrame,
    method: DetectionMethod = "iqr",
    threshold: float | None = None,
) -> OutlierReport:
    """
    Detect statistical outliers in numerical dataset columns.

    Args:
        dataframe: Input Pandas DataFrame.
        method: Detection algorithm, either 'iqr' or 'zscore'.
        threshold: IQR multiplier or absolute Z-score threshold.

    Returns:
        Structured OutlierReport.

    Raises:
        InvalidDetectionInputError: If input or parameters are invalid.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise InvalidDetectionInputError(
            "Input must be a Pandas DataFrame."
        )

    if dataframe.empty or dataframe.shape[1] == 0:
        raise InvalidDetectionInputError(
            "Cannot detect outliers in an empty dataset."
        )

    if method not in ("iqr", "zscore"):
        raise InvalidDetectionInputError(
            "Method must be 'iqr' or 'zscore'."
        )

    if threshold is None:
        threshold = 1.5 if method == "iqr" else 3.0

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not np.isfinite(threshold)
        or threshold <= 0
    ):
        raise InvalidDetectionInputError(
            "Threshold must be a positive finite number."
        )

    numeric_columns = [
        (str(dataframe.columns[index]), dataframe.iloc[:, index])
        for index in range(dataframe.shape[1])
        if (
            is_numeric_dtype(dataframe.iloc[:, index].dtype)
            and not is_bool_dtype(dataframe.iloc[:, index].dtype)
        )
    ]

    results = tuple(
        _detect_column_outliers(
            name=name,
            series=series,
            method=method,
            threshold=float(threshold),
        )
        for name, series in numeric_columns
    )

    return OutlierReport(
        method=method,
        columns=results,
    )
