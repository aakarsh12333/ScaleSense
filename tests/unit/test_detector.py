
"""Tests for the outlier detection engine."""

import numpy as np
import pandas as pd
import pytest

from scalesense.detection import detect_outliers
from scalesense.detection.exceptions import InvalidDetectionInputError


def test_iqr_detects_outlier():
    dataframe = pd.DataFrame({
        "score": [10, 11, 12, 13, 14, 100]
    })

    result = detect_outliers(dataframe)

    column = result.columns[0]

    assert result.method == "iqr"
    assert column.outlier_count == 1
    assert column.outlier_values == (100.0,)


def test_zscore_detects_outlier():
    dataframe = pd.DataFrame({
        "score": [10, 11, 12, 13, 14, 100]
    })

    result = detect_outliers(
        dataframe,
        method="zscore",
        threshold=1.5,
    )

    assert result.columns[0].outlier_count == 1


def test_no_outliers():
    dataframe = pd.DataFrame({
        "score": [10, 10, 10, 10]
    })

    result = detect_outliers(dataframe)

    assert result.total_outliers == 0


def test_multiple_numeric_columns():
    dataframe = pd.DataFrame({
        "age": [20, 21, 22, 23, 100],
        "salary": [1000, 1100, 1200, 1300, 10000],
        "city": ["A", "B", "C", "D", "E"],
    })

    result = detect_outliers(dataframe)

    assert len(result.columns) == 2
    assert result.total_outliers == 2


def test_missing_values_are_skipped():
    dataframe = pd.DataFrame({
        "score": [10, 11, np.nan, 12, 13]
    })

    result = detect_outliers(dataframe)

    assert result.columns[0].valid_count == 4
    assert result.columns[0].skipped_count == 1


def test_infinite_values_are_skipped():
    dataframe = pd.DataFrame({
        "score": [10, 11, np.inf, 12, -np.inf]
    })

    result = detect_outliers(dataframe)

    assert result.columns[0].valid_count == 3
    assert result.columns[0].skipped_count == 2


def test_outlier_percentage():
    dataframe = pd.DataFrame({
        "score": [10, 11, 12, 13, 14, 100]
    })

    result = detect_outliers(dataframe)

    assert result.columns[0].outlier_percentage == 16.67


def test_invalid_method():
    dataframe = pd.DataFrame({"score": [1, 2, 3]})

    with pytest.raises(InvalidDetectionInputError):
        detect_outliers(dataframe, method="invalid")


@pytest.mark.parametrize("threshold", [0, -1, float("inf"), float("nan"), True])
def test_invalid_threshold(threshold):
    dataframe = pd.DataFrame({"score": [1, 2, 3]})

    with pytest.raises(InvalidDetectionInputError):
        detect_outliers(dataframe, threshold=threshold)


def test_invalid_input():
    with pytest.raises(InvalidDetectionInputError):
        detect_outliers([1, 2, 3])


def test_empty_dataframe():
    with pytest.raises(InvalidDetectionInputError):
        detect_outliers(pd.DataFrame())


def test_boolean_column_is_ignored():
    dataframe = pd.DataFrame({
        "active": [True, False, True],
    })

    result = detect_outliers(dataframe)

    assert len(result.columns) == 0


def test_outlier_positions_are_positional():
    dataframe = pd.DataFrame(
        {"score": [10, 11, 12, 13, 100]},
        index=[10, 20, 30, 40, 50],
    )

    result = detect_outliers(dataframe)

    assert result.columns[0].outlier_positions == (4,)


def test_duplicate_column_names():
    dataframe = pd.DataFrame(
        [[10, 20], [11, 21], [12, 22], [13, 23], [100, 200]],
        columns=["score", "score"],
    )

    result = detect_outliers(dataframe)

    assert len(result.columns) == 2
