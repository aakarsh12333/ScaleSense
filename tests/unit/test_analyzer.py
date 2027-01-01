"""Tests for the ScaleSense feature analyzer."""

import pandas as pd

from scalesense.intelligence import (
    DistributionType,
    OutlierSeverity,
    analyze_features,
)


def test_analyze_numerical_features():
    dataframe = pd.DataFrame(
        {
            "age": [20, 21, 22, 23, 24],
            "salary": [1000, 1100, 1200, 1300, 10000],
            "city": ["A", "B", "C", "D", "E"],
        }
    )

    result = analyze_features(dataframe)

    assert len(result) == 2
    assert result[0].feature_name == "age"
    assert result[1].feature_name == "salary"


def test_detect_outlier_severity():
    dataframe = pd.DataFrame(
        {
            "score": [10, 11, 12, 13, 14, 100],
        }
    )

    result = analyze_features(dataframe)

    assert result[0].outlier_count == 1
    assert result[0].outlier_severity == OutlierSeverity.HIGH


def test_constant_feature():
    dataframe = pd.DataFrame(
        {
            "score": [10, 10, 10, 10],
        }
    )

    result = analyze_features(dataframe)

    assert result[0].distribution == DistributionType.CONSTANT


def test_zero_percentage():
    dataframe = pd.DataFrame(
        {
            "score": [0, 0, 10, 20],
        }
    )

    result = analyze_features(dataframe)

    assert result[0].zero_percentage == 50.0


def test_boolean_columns_are_ignored():
    dataframe = pd.DataFrame(
        {
            "active": [True, False, True],
            "score": [10, 20, 30],
        }
    )

    result = analyze_features(dataframe)

    assert len(result) == 1
    assert result[0].feature_name == "score"


def test_no_numerical_features():
    dataframe = pd.DataFrame(
        {
            "city": ["Delhi", "Mumbai", "Pune"],
        }
    )

    result = analyze_features(dataframe)

    assert result == ()
