
"""End-to-end integration and failure-recovery tests."""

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


def make_data() -> pd.DataFrame:
    """Create a dataset covering multiple scaling strategies."""

    return pd.DataFrame(
        {
            "positive": [10, 20, 30, 40, 50, 60],
            "outlier": [10, 11, 12, 13, 14, 1000],
            "signed": [-5, -3, -1, 1, 3, 5],
        },
        index=pd.Index(
            ["a", "b", "c", "d", "e", "f"],
            name="sample",
        ),
        dtype=np.float64,
    )


def make_standard_report() -> DecisionReport:
    """Create a deterministic report for failure-recovery tests."""

    return DecisionReport(
        recommendations=(
            ScalingRecommendation(
                feature_name="positive",
                method=ScalingMethod.STANDARD,
                confidence=0.90,
                reasons=("Standard scaling selected.",),
            ),
            ScalingRecommendation(
                feature_name="outlier",
                method=ScalingMethod.STANDARD,
                confidence=0.90,
                reasons=("Standard scaling selected.",),
            ),
            ScalingRecommendation(
                feature_name="signed",
                method=ScalingMethod.STANDARD,
                confidence=0.90,
                reasons=("Standard scaling selected.",),
            ),
        ),
        analyses=(),
        summary="Standard scaling for all features.",
    )


def test_detection_analysis_and_scaling_work_end_to_end() -> None:
    """Real detection and analysis should drive feature scaling."""

    data = make_data()

    pipeline = IntelligentScalingPipeline()

    output = pipeline.fit_transform(data)

    assert output.data.shape == data.shape
    assert output.data.index.equals(data.index)
    assert output.data.columns.equals(data.columns)

    assert np.isfinite(output.data.to_numpy()).all()

    recommendations = {
        item.feature_name: item.method
        for item in output.report.recommendations
    }

    assert recommendations["outlier"] == ScalingMethod.ROBUST
    assert recommendations["positive"] == ScalingMethod.MINMAX
    assert recommendations["signed"] == ScalingMethod.STANDARD

    assert output.execution_report.n_samples == len(data)
    assert output.execution_report.feature_names == tuple(data.columns)

    assert len(output.diagnostics.decision_traces) == len(data.columns)


def test_invalid_input_is_rejected_during_transformation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid transformation data must be rejected."""

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: make_standard_report(),
    )

    pipeline = IntelligentScalingPipeline()
    pipeline.fit(make_data())

    invalid_data = make_data()
    invalid_data.loc["a", "positive"] = np.nan

    with pytest.raises(InvalidScalingInputError):
        pipeline.transform(invalid_data)


def test_failed_refit_preserves_previous_working_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed refit must not destroy an existing fitted pipeline."""

    data = make_data()

    valid_report = make_standard_report()

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: valid_report,
    )

    pipeline = IntelligentScalingPipeline()
    pipeline.fit(data)

    previous_output = pipeline.transform(data)

    invalid_report = DecisionReport(
        recommendations=(
            ScalingRecommendation(
                feature_name="unknown_feature",
                method=ScalingMethod.STANDARD,
                confidence=0.90,
                reasons=("Invalid feature.",),
            ),
        ),
        analyses=(),
        summary="Invalid recommendation report.",
    )

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: invalid_report,
    )

    with pytest.raises(ScalingExecutionError):
        pipeline.fit(data)

    recovered_output = pipeline.transform(data)

    pd.testing.assert_frame_equal(
        recovered_output.data,
        previous_output.data,
    )

    assert recovered_output.report == previous_output.report
    assert recovered_output.diagnostics.decision_traces == (
        previous_output.diagnostics.decision_traces
    )


def test_failed_transform_does_not_corrupt_fitted_scalers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed transform must allow a subsequent successful transform."""

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: make_standard_report(),
    )

    pipeline = IntelligentScalingPipeline()
    data = make_data()

    pipeline.fit(data)

    scaler = pipeline._scalers[ScalingMethod.STANDARD]

    def fail_transform(values: object) -> np.ndarray:
        """Simulate a scaler execution failure."""

        raise ValueError("Simulated scaler failure.")

    with monkeypatch.context() as patch:
        patch.setattr(scaler, "transform", fail_transform)

        with pytest.raises(
            ScalingExecutionError,
            match="Pipeline transformation failed",
        ):
            pipeline.transform(data)

    recovered_output = pipeline.transform(data)

    assert recovered_output.data.shape == data.shape
    assert np.isfinite(recovered_output.data.to_numpy()).all()
    assert recovered_output.report.summary == (
        "Standard scaling for all features."
    )
