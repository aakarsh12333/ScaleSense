
"""Unit tests for the intelligent scaling pipeline."""

import numpy as np
import pandas as pd
import pytest

import scalesense.intelligence.pipeline as pipeline_module
from scalesense.intelligence.models import (
    DecisionReport,
    ScalingRecommendation,
)
from scalesense.intelligence.pipeline import IntelligentScalingPipeline
from scalesense.scaling.exceptions import (
    InvalidScalingInputError,
    ScalingExecutionError,
)
from scalesense.scaling.models import ScalingMethod


def make_report(methods: dict[str, ScalingMethod]) -> DecisionReport:
    """Create a controlled decision report for testing."""

    recommendations = tuple(
        ScalingRecommendation(
            feature_name=feature,
            method=method,
            confidence=0.90,
            reasons=("Test recommendation.",),
        )
        for feature, method in methods.items()
    )

    return DecisionReport(
        recommendations=recommendations,
        analyses=(),
        summary="Test decision report.",
    )


def test_mixed_scaling_methods(monkeypatch: pytest.MonkeyPatch) -> None:
    """Different features should receive their recommended scalers."""

    data = pd.DataFrame(
        {
            "age": [20.0, 30.0, 40.0, 50.0],
            "salary": [100.0, 200.0, 300.0, 10000.0],
            "experience": [1.0, 2.0, 3.0, 4.0],
            "marks": [-2.0, 0.0, 2.0, 4.0],
        }
    )

    report = make_report(
        {
            "age": ScalingMethod.STANDARD,
            "salary": ScalingMethod.ROBUST,
            "experience": ScalingMethod.MINMAX,
            "marks": ScalingMethod.MAXABS,
        }
    )

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: report,
    )

    pipeline = IntelligentScalingPipeline()
    output = pipeline.fit_transform(data)

    assert list(output.data.columns) == list(data.columns)
    assert output.report == report

    assert output.data["age"].mean() == pytest.approx(0.0)
    assert output.data["experience"].min() == pytest.approx(0.0)
    assert output.data["experience"].max() == pytest.approx(1.0)
    assert output.data["marks"].abs().max() == pytest.approx(1.0)


def test_transform_preserves_training_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transform must reuse the parameters learned during fitting."""

    report = make_report(
        {"feature": ScalingMethod.STANDARD}
    )

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: report,
    )

    training_data = pd.DataFrame(
        {"feature": [0.0, 10.0]}
    )

    testing_data = pd.DataFrame(
        {"feature": [20.0, 30.0]},
        index=[10, 11],
    )

    pipeline = IntelligentScalingPipeline()
    pipeline.fit(training_data)

    output = pipeline.transform(testing_data)

    np.testing.assert_allclose(
        output.data["feature"].to_numpy(),
        [3.0, 5.0],
    )

    assert output.data.index.equals(testing_data.index)


def test_transform_before_fit_raises_error() -> None:
    """Transformation must not work before fitting."""

    pipeline = IntelligentScalingPipeline()

    data = pd.DataFrame({"feature": [1.0, 2.0]})

    with pytest.raises(ScalingExecutionError):
        pipeline.transform(data)


def test_invalid_input_raises_error() -> None:
    """Non-numerical features must be rejected."""

    pipeline = IntelligentScalingPipeline()

    data = pd.DataFrame(
        {
            "age": [20, 30],
            "name": ["A", "B"],
        }
    )

    with pytest.raises(InvalidScalingInputError):
        pipeline.fit(data)


def test_feature_order_must_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transformation must preserve the fitted feature structure."""

    report = make_report(
        {
            "age": ScalingMethod.STANDARD,
            "marks": ScalingMethod.MINMAX,
        }
    )

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: report,
    )

    training_data = pd.DataFrame(
        {
            "age": [10.0, 20.0],
            "marks": [40.0, 80.0],
        }
    )

    pipeline = IntelligentScalingPipeline()
    pipeline.fit(training_data)

    reordered_data = training_data[["marks", "age"]]

    with pytest.raises(InvalidScalingInputError):
        pipeline.transform(reordered_data)


def test_constant_feature_is_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Constant features should not break standard scaling."""

    report = make_report(
        {"constant": ScalingMethod.STANDARD}
    )

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: report,
    )

    data = pd.DataFrame(
        {"constant": [5.0, 5.0, 5.0]}
    )

    pipeline = IntelligentScalingPipeline()
    output = pipeline.fit_transform(data)

    np.testing.assert_allclose(
        output.data["constant"].to_numpy(),
        [0.0, 0.0, 0.0],
    )
