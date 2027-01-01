"""Tests for the intelligent scaling decision engine."""

import pandas as pd
import pytest

from scalesense.intelligence import recommend_scaling
from scalesense.scaling.models import ScalingMethod


def test_recommends_robust_scaler_for_outlier_heavy_feature():
    dataframe = pd.DataFrame(
        {
            "score": [10, 11, 12, 13, 14, 100],
        }
    )

    report = recommend_scaling(dataframe)

    recommendation = report.recommendations[0]

    assert recommendation.method == ScalingMethod.ROBUST
    assert recommendation.confidence == 0.90
    assert recommendation.reasons


def test_recommends_maxabs_for_zero_heavy_feature():
    dataframe = pd.DataFrame(
        {
            "sparse_feature": [0, 0, 0, 10, 20, 30],
        }
    )

    report = recommend_scaling(dataframe)

    assert report.recommendations[0].method == ScalingMethod.MAXABS


def test_recommends_minmax_for_non_negative_feature():
    dataframe = pd.DataFrame(
        {
            "age": [20, 25, 30, 35, 40],
        }
    )

    report = recommend_scaling(dataframe)

    assert report.recommendations[0].method == ScalingMethod.MINMAX


def test_recommends_standard_for_negative_values():
    dataframe = pd.DataFrame(
        {
            "temperature": [-10, -5, 0, 5, 10],
        }
    )

    report = recommend_scaling(dataframe)

    assert report.recommendations[0].method == ScalingMethod.STANDARD


def test_recommendations_are_feature_specific():
    dataframe = pd.DataFrame(
        {
            "age": [20, 25, 30, 35, 40],
            "temperature": [-10, -5, 0, 5, 10],
        }
    )

    report = recommend_scaling(dataframe)

    assert len(report.recommendations) == 2

    assert report.recommendations[0].method == ScalingMethod.MINMAX
    assert report.recommendations[1].method == ScalingMethod.STANDARD


def test_report_contains_explanations():
    dataframe = pd.DataFrame(
        {
            "score": [10, 11, 12, 13, 14],
        }
    )

    report = recommend_scaling(dataframe)

    for recommendation in report.recommendations:
        assert recommendation.reasons
        assert all(reason.strip() for reason in recommendation.reasons)


def test_report_contains_summary():
    dataframe = pd.DataFrame(
        {
            "age": [20, 25, 30, 35, 40],
        }
    )

    report = recommend_scaling(dataframe)

    assert "Analyzed 1 numerical features" in report.summary


def test_no_numerical_features():
    dataframe = pd.DataFrame(
        {
            "city": ["Delhi", "Mumbai", "Pune"],
        }
    )

    report = recommend_scaling(dataframe)

    assert report.recommendations == ()
    assert report.analyses == ()
    assert "No numerical features" in report.summary


@pytest.mark.parametrize("method", ["iqr", "zscore"])
def test_supports_outlier_detection_methods(method):
    dataframe = pd.DataFrame(
        {
            "score": [10, 11, 12, 13, 14, 100],
        }
    )

    report = recommend_scaling(dataframe, method=method)

    assert len(report.recommendations) == 1
