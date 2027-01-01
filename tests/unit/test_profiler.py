"""Tests for the dataset profiling engine."""

import pandas as pd
import pytest

from scalesense.profiling import profile_dataset
from scalesense.profiling.exceptions import InvalidDatasetError


def test_profile_dataset_basic_statistics():
    dataframe = pd.DataFrame(
        {
            "age": [20, 30, 40, 50],
            "name": ["A", "B", "C", "D"],
        }
    )

    result = profile_dataset(dataframe)

    assert result.row_count == 4
    assert result.column_count == 2
    assert result.duplicate_row_count == 0

    age = result.columns[0]

    assert age.inferred_type == "numerical"
    assert age.mean == 35.0
    assert age.median == 35.0
    assert age.minimum == 20.0
    assert age.maximum == 50.0


def test_missing_value_detection():
    dataframe = pd.DataFrame(
        {
            "age": [20, None, 40, None],
        }
    )

    result = profile_dataset(dataframe)
    column = result.columns[0]

    assert column.missing_count == 2
    assert column.missing_percentage == 50.0
    assert column.non_null_count == 2


def test_categorical_column_detection():
    dataframe = pd.DataFrame(
        {
            "city": ["Delhi", "Mumbai", "Delhi"],
        }
    )

    result = profile_dataset(dataframe)

    assert result.columns[0].inferred_type == "categorical"
    assert result.columns[0].unique_count == 2


def test_boolean_column_detection():
    dataframe = pd.DataFrame(
        {
            "active": [True, False, True],
        }
    )

    result = profile_dataset(dataframe)

    assert result.columns[0].inferred_type == "boolean"


def test_datetime_column_detection():
    dataframe = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-03",
                ]
            ),
        }
    )

    result = profile_dataset(dataframe)

    assert result.columns[0].inferred_type == "datetime"


def test_duplicate_row_detection():
    dataframe = pd.DataFrame(
        {
            "value": [10, 20, 20, 30],
        }
    )

    result = profile_dataset(dataframe)

    assert result.duplicate_row_count == 1


def test_memory_usage():
    dataframe = pd.DataFrame(
        {
            "value": [10, 20, 30],
        }
    )

    result = profile_dataset(dataframe)

    assert result.memory_usage_bytes > 0


def test_invalid_input():
    with pytest.raises(InvalidDatasetError):
        profile_dataset([1, 2, 3])


def test_empty_dataset():
    with pytest.raises(InvalidDatasetError):
        profile_dataset(pd.DataFrame())


def test_single_value_statistics():
    dataframe = pd.DataFrame(
        {
            "score": [100],
        }
    )

    result = profile_dataset(dataframe)
    column = result.columns[0]

    assert column.mean == 100.0
    assert column.median == 100.0
    assert column.standard_deviation is None
    assert column.skewness is None


def test_all_missing_numeric_column():
    dataframe = pd.DataFrame({"score": pd.Series([None, None], dtype="float64")})

    result = profile_dataset(dataframe)
    column = result.columns[0]

    assert column.missing_count == 2
    assert column.mean is None
    assert column.median is None


def test_constant_numeric_column():
    dataframe = pd.DataFrame({"score": [10, 10, 10, 10]})

    result = profile_dataset(dataframe)
    column = result.columns[0]

    assert column.mean == 10.0
    assert column.minimum == 10.0
    assert column.maximum == 10.0


def test_duplicate_column_names():
    dataframe = pd.DataFrame([[10, 20], [30, 40]], columns=["score", "score"])

    result = profile_dataset(dataframe)

    assert result.column_count == 2
    assert len(result.columns) == 2


def test_empty_column_name():
    dataframe = pd.DataFrame({"": [10, 20, 30]})

    result = profile_dataset(dataframe)

    assert result.columns[0].name == ""
