
"""End-to-end integration and reliability tests for ScaleSense."""

import numpy as np
import pandas as pd
import pytest

import scalesense.intelligence.pipeline as pipeline_module
from scalesense.detection import detect_outliers
from scalesense.intelligence import (
    IntelligentScalingPipeline,
    analyze_features,
    recommend_scaling,
)
from scalesense.intelligence.models import (
    DecisionReport,
    ScalingRecommendation,
)
from scalesense.scaling.exceptions import (
    InvalidScalingInputError,
    ScalingExecutionError,
)
from scalesense.scaling.models import ScalingMethod


def make_dataset() -> pd.DataFrame:
    """Create a realistic dataset requiring multiple scaling strategies."""

    return pd.DataFrame(
        {
            "age": [20, 25, 30, 35, 40, 45],
            "income": [10, 11, 12, 13, 14, 1000],
            "temperature": [-10, -5, 0, 5, 10, 15],
            "sparse": [0, 0, 0, 10, 20, 30],
        },
        index=pd.Index(
            ["a", "b", "c", "d", "e", "f"],
            name="sample",
        ),
        dtype=np.float64,
    )


def make_standard_report(
    feature_names: tuple[str, ...],
) -> DecisionReport:
    """Create a deterministic report for failure testing."""

    recommendations = tuple(
        ScalingRecommendation(
            feature_name=name,
            method=ScalingMethod.STANDARD,
            confidence=0.90,
            reasons=("Standard scaling selected.",),
        )
        for name in feature_names
    )

    return DecisionReport(
        recommendations=recommendations,
        analyses=(),
        summary="Standard scaling for all features.",
    )


# ---------------------------------------------------------
# 6.7.1 - 6.7.2: Detection and analysis integration
# ---------------------------------------------------------


def test_detection_and_analysis_share_consistent_results() -> None:
    """Outlier detection and feature analysis must agree."""

    data = make_dataset()

    detection = detect_outliers(data, method="iqr")
    analyses = analyze_features(data, method="iqr")

    assert len(detection.columns) == len(data.columns)
    assert len(analyses) == len(data.columns)

    for detected, analysis in zip(
        detection.columns,
        analyses,
        strict=True,
    ):
        assert detected.column_name == analysis.feature_name
        assert detected.outlier_count == analysis.outlier_count
        assert detected.outlier_percentage == analysis.outlier_percentage


def test_analysis_handles_mixed_dataset_columns() -> None:
    """Categorical columns must not become numerical analyses."""

    data = make_dataset()
    data["city"] = ["Delhi", "Mumbai", "Pune", "Delhi", "Jaipur", "Pune"]

    analyses = analyze_features(data)

    names = tuple(item.feature_name for item in analyses)

    assert names == (
        "age",
        "income",
        "temperature",
        "sparse",
    )


# ---------------------------------------------------------
# 6.7.3: Analysis and recommendation integration
# ---------------------------------------------------------


def test_recommendations_match_feature_analyses() -> None:
    """Every analyzed numerical feature must receive one recommendation."""

    data = make_dataset()

    analyses = analyze_features(data)
    report = recommend_scaling(data)

    analysis_names = tuple(
        item.feature_name for item in analyses
    )
    recommendation_names = tuple(
        item.feature_name for item in report.recommendations
    )

    assert analysis_names == recommendation_names
    assert report.analyses == analyses
    assert report.summary.strip()

    methods = {
        item.feature_name: item.method
        for item in report.recommendations
    }

    assert methods["age"] == ScalingMethod.MINMAX
    assert methods["income"] == ScalingMethod.ROBUST
    assert methods["temperature"] == ScalingMethod.STANDARD
    assert methods["sparse"] == ScalingMethod.MAXABS


def test_recommendations_include_valid_explanations() -> None:
    """Every recommendation must provide usable decision explanations."""

    report = recommend_scaling(make_dataset())

    for recommendation in report.recommendations:
        assert 0 <= recommendation.confidence <= 1
        assert recommendation.reasons
        assert all(
            isinstance(reason, str) and reason.strip()
            for reason in recommendation.reasons
        )


def test_zscore_detection_integrates_with_analysis() -> None:
    """The alternative detection method must work through analysis."""

    data = make_dataset()

    detection = detect_outliers(
        data,
        method="zscore",
        threshold=2.0,
    )

    analyses = analyze_features(
        data,
        method="zscore",
        threshold=2.0,
    )

    assert len(detection.columns) == len(analyses)

    for detected, analysis in zip(
        detection.columns,
        analyses,
        strict=True,
    ):
        assert detected.outlier_count == analysis.outlier_count


# ---------------------------------------------------------
# 6.7.4 - 6.7.5: Recommendation and scaling integration
# ---------------------------------------------------------


def test_complete_intelligent_pipeline() -> None:
    """Execute detection through verified scaling output."""

    data = make_dataset()

    pipeline = IntelligentScalingPipeline()
    output = pipeline.fit_transform(data)

    assert isinstance(output.report, DecisionReport)

    assert output.data.shape == data.shape
    assert output.data.columns.equals(data.columns)
    assert output.data.index.equals(data.index)

    assert np.isfinite(output.data.to_numpy()).all()

    recommendations = {
        item.feature_name: item.method
        for item in output.report.recommendations
    }

    executions = {
        execution.method: execution.feature_names
        for execution in output.execution_report.scaler_executions
    }

    for feature, method in recommendations.items():
        assert feature in executions[method]

    assert output.execution_report.n_samples == len(data)
    assert output.execution_report.n_features == len(data.columns)

    assert output.diagnostics.n_features == len(data.columns)
    assert len(output.diagnostics.decision_traces) == len(data.columns)


def test_fit_transform_matches_separate_fit_and_transform() -> None:
    """Combined and separate execution must produce equivalent results."""

    data = make_dataset()

    combined = IntelligentScalingPipeline().fit_transform(data)

    separate_pipeline = IntelligentScalingPipeline()
    separate_pipeline.fit(data)
    separate = separate_pipeline.transform(data)

    pd.testing.assert_frame_equal(
        combined.data,
        separate.data,
    )

    assert combined.report == separate.report
    assert combined.execution_report == separate.execution_report


def test_transformation_preserves_original_index() -> None:
    """Scaling must preserve original DataFrame indexing."""

    data = make_dataset()

    output = IntelligentScalingPipeline().fit_transform(data)

    assert output.data.index.equals(data.index)
    assert output.data.index.name == data.index.name


def test_transformation_uses_training_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """New observations must use fitted, not newly calculated parameters."""

    report = make_standard_report(("feature",))

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: report,
    )

    training = pd.DataFrame(
        {"feature": [0.0, 10.0]}
    )

    testing = pd.DataFrame(
        {"feature": [20.0, 30.0]},
        index=[10, 11],
    )

    pipeline = IntelligentScalingPipeline()
    pipeline.fit(training)

    output = pipeline.transform(testing)

    np.testing.assert_allclose(
        output.data["feature"].to_numpy(),
        [3.0, 5.0],
    )

    assert output.data.index.equals(testing.index)


# ---------------------------------------------------------
# 6.7.6: Edge cases and failure handling
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_pipeline_rejects_non_finite_values(
    invalid_value: float,
) -> None:
    """NaN and infinite values must not enter scaling."""

    data = pd.DataFrame(
        {"feature": [1.0, 2.0, 3.0]}
    )

    data.loc[0, "feature"] = invalid_value

    with pytest.raises(InvalidScalingInputError):
        IntelligentScalingPipeline().fit(data)


def test_pipeline_rejects_duplicate_feature_names() -> None:
    """Duplicate columns must not create ambiguous scaler assignments."""

    data = pd.DataFrame(
        [[1.0, 2.0], [3.0, 4.0]],
        columns=["feature", "feature"],
    )

    with pytest.raises(InvalidScalingInputError):
        IntelligentScalingPipeline().fit(data)


def test_pipeline_rejects_boolean_features() -> None:
    """Boolean columns must not silently enter numerical scaling."""

    data = pd.DataFrame(
        {
            "feature": [True, False, True],
        }
    )

    with pytest.raises(InvalidScalingInputError):
        IntelligentScalingPipeline().fit(data)


def test_pipeline_rejects_changed_feature_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transformation must reject missing or reordered features."""

    report = make_standard_report(("age", "marks"))

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: report,
    )

    training = pd.DataFrame(
        {
            "age": [10.0, 20.0],
            "marks": [40.0, 80.0],
        }
    )

    pipeline = IntelligentScalingPipeline()
    pipeline.fit(training)

    reordered = training[["marks", "age"]]

    with pytest.raises(InvalidScalingInputError):
        pipeline.transform(reordered)


def test_failed_refit_preserves_previous_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed refit must not destroy the previous fitted pipeline."""

    data = make_dataset()

    valid_report = make_standard_report(tuple(data.columns))

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: valid_report,
    )

    pipeline = IntelligentScalingPipeline()
    pipeline.fit(data)

    previous = pipeline.transform(data)

    invalid_report = DecisionReport(
        recommendations=(
            ScalingRecommendation(
                feature_name="unknown",
                method=ScalingMethod.STANDARD,
                confidence=0.90,
                reasons=("Invalid feature.",),
            ),
        ),
        analyses=(),
        summary="Invalid report.",
    )

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: invalid_report,
    )

    with pytest.raises(ScalingExecutionError):
        pipeline.fit(data)

    recovered = pipeline.transform(data)

    pd.testing.assert_frame_equal(
        previous.data,
        recovered.data,
    )

    assert previous.report == recovered.report


def test_failed_scaler_transform_does_not_corrupt_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scaler failure must not prevent subsequent successful execution."""

    data = make_dataset()

    report = make_standard_report(tuple(data.columns))

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: report,
    )

    pipeline = IntelligentScalingPipeline()
    pipeline.fit(data)

    scaler = pipeline._scalers[ScalingMethod.STANDARD]

    def failing_transform(values: np.ndarray) -> np.ndarray:
        raise ValueError("Simulated scaler failure.")

    with monkeypatch.context() as patch:
        patch.setattr(
            scaler,
            "transform",
            failing_transform,
        )

        with pytest.raises(ScalingExecutionError):
            pipeline.transform(data)

    recovered = pipeline.transform(data)

    assert recovered.data.shape == data.shape
    assert np.isfinite(recovered.data.to_numpy()).all()


# ---------------------------------------------------------
# 6.7.7: Reliability and regression
# ---------------------------------------------------------


def test_pipeline_results_are_deterministic() -> None:
    """Repeated runs must produce equivalent recommendations and results."""

    data = make_dataset()

    first = IntelligentScalingPipeline().fit_transform(data)
    second = IntelligentScalingPipeline().fit_transform(data)

    pd.testing.assert_frame_equal(first.data, second.data)

    assert first.report == second.report
    assert first.execution_report == second.execution_report


def test_constant_feature_remains_valid() -> None:
    """Constant numerical features must remain processable."""

    data = pd.DataFrame(
        {"constant": [5.0, 5.0, 5.0, 5.0]}
    )

    output = IntelligentScalingPipeline().fit_transform(data)

    assert np.isfinite(output.data.to_numpy()).all()

    np.testing.assert_allclose(
        output.data["constant"].to_numpy(),
        [0.0, 0.0, 0.0, 0.0],
    )


def test_categorical_only_recommendation_report() -> None:
    """The recommendation engine must handle datasets without numeric columns."""

    data = pd.DataFrame(
        {
            "city": ["Delhi", "Mumbai", "Pune"],
            "department": ["AI", "CS", "IT"],
        }
    )

    report = recommend_scaling(data)

    assert report.recommendations == ()
    assert report.analyses == ()
    assert "No numerical features" in report.summary
