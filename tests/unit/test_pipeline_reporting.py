"""Tests for execution reporting and pipeline hardening."""

import numpy as np
import pandas as pd
import pytest

import scalesense.intelligence.pipeline as pipeline_module
from scalesense.intelligence.models import (
    DecisionReport,
    ScalingRecommendation,
)
from scalesense.intelligence.pipeline import IntelligentScalingPipeline
from scalesense.intelligence.pipeline_models import (
    ExecutionReport,
    ScalerExecution,
)
from scalesense.scaling.exceptions import (
    InvalidScalingInputError,
    ScalingExecutionError,
)
from scalesense.scaling.models import ScalingConfig, ScalingMethod


def make_report(
    methods: dict[str, ScalingMethod],
) -> DecisionReport:
    """Build a controlled decision report."""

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


def test_execution_report_contains_scaler_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execution report should describe every scaler group."""

    data = pd.DataFrame(
        {
            "age": [20.0, 30.0, 40.0],
            "salary": [100.0, 200.0, 300.0],
            "marks": [50.0, 60.0, 70.0],
        }
    )

    report = make_report(
        {
            "age": ScalingMethod.STANDARD,
            "salary": ScalingMethod.ROBUST,
            "marks": ScalingMethod.STANDARD,
        }
    )

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: report,
    )

    pipeline = IntelligentScalingPipeline()
    output = pipeline.fit_transform(data)

    execution = output.execution_report

    assert isinstance(execution, ExecutionReport)
    assert execution.n_samples == 3
    assert execution.n_features == 3
    assert execution.n_scalers == 2

    assert set(execution.feature_names) == {
        "age",
        "salary",
        "marks",
    }

    standard_execution = next(
        item
        for item in execution.scaler_executions
        if item.method == ScalingMethod.STANDARD
    )

    assert standard_execution.n_features == 2
    assert standard_execution.n_samples == 3
    assert standard_execution.config.method == ScalingMethod.STANDARD


def test_execution_report_preserves_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execution report should expose the actual scaler configuration."""

    report = make_report({"feature": ScalingMethod.MINMAX})

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: report,
    )

    pipeline = IntelligentScalingPipeline(feature_range=(-1.0, 1.0))

    data = pd.DataFrame({"feature": [1.0, 2.0, 3.0]})

    output = pipeline.fit_transform(data)

    config = output.execution_report.scaler_executions[0].config

    assert config.feature_range == (-1.0, 1.0)


@pytest.mark.parametrize(
    "threshold",
    [
        0,
        -1,
        float("nan"),
        float("inf"),
        True,
        "invalid",
    ],
)
def test_invalid_threshold_is_rejected(
    threshold: object,
) -> None:
    """Threshold must be a finite positive number."""

    with pytest.raises(InvalidScalingInputError):
        IntelligentScalingPipeline(threshold=threshold)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "feature_range",
    [
        (1.0, 1.0),
        (2.0, 1.0),
        (float("nan"), 1.0),
        (0.0, float("inf")),
        (0.0, 1.0, 2.0),
    ],
)
def test_invalid_feature_range_is_rejected(
    feature_range: tuple[float, ...],
) -> None:
    """Invalid MinMax output ranges must be rejected."""

    with pytest.raises(InvalidScalingInputError):
        IntelligentScalingPipeline(
            feature_range=feature_range  # type: ignore[arg-type]
        )


def test_invalid_quantile_range_is_rejected() -> None:
    """Quantile range must remain inside zero and one hundred."""

    with pytest.raises(InvalidScalingInputError):
        IntelligentScalingPipeline(quantile_range=(10.0, 110.0))


def test_malformed_decision_report_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recommendations must cover all features exactly once."""

    data = pd.DataFrame(
        {
            "age": [20.0, 30.0],
            "marks": [50.0, 60.0],
        }
    )

    malformed_report = make_report({"age": ScalingMethod.STANDARD})

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: malformed_report,
    )

    pipeline = IntelligentScalingPipeline()

    with pytest.raises(ScalingExecutionError):
        pipeline.fit(data)


def test_failed_refit_preserves_previous_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed refit must not destroy previously fitted scalers."""

    data = pd.DataFrame({"feature": [10.0, 20.0, 30.0]})

    valid_report = make_report({"feature": ScalingMethod.STANDARD})

    invalid_report = make_report({"unknown": ScalingMethod.STANDARD})

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: valid_report,
    )

    pipeline = IntelligentScalingPipeline()
    pipeline.fit(data)

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: invalid_report,
    )

    with pytest.raises(ScalingExecutionError):
        pipeline.fit(data)

    output = pipeline.transform(data)

    assert output.report == valid_report
    assert output.data.shape == data.shape


def test_scaler_fit_failure_is_wrapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scaler fitting failures must become execution errors."""

    report = make_report({"feature": ScalingMethod.STANDARD})

    class BrokenScaler:
        """Scaler that deliberately fails during fitting."""

        def fit(self, values: np.ndarray) -> None:
            raise ValueError("Simulated scaler failure.")

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: report,
    )

    monkeypatch.setattr(
        pipeline_module,
        "create_scaler",
        lambda config: BrokenScaler(),
    )

    pipeline = IntelligentScalingPipeline()

    data = pd.DataFrame({"feature": [1.0, 2.0, 3.0]})

    with pytest.raises(ScalingExecutionError):
        pipeline.fit(data)


def test_execution_report_rejects_duplicate_feature_execution() -> None:
    """A feature cannot be reported under multiple scaler groups."""

    standard_config = ScalingConfig(method=ScalingMethod.STANDARD)

    robust_config = ScalingConfig(method=ScalingMethod.ROBUST)

    executions = (
        ScalerExecution(
            method=ScalingMethod.STANDARD,
            feature_names=("age",),
            n_samples=3,
            config=standard_config,
        ),
        ScalerExecution(
            method=ScalingMethod.ROBUST,
            feature_names=("age",),
            n_samples=3,
            config=robust_config,
        ),
    )

    with pytest.raises(ValueError):
        ExecutionReport(
            feature_names=("age",),
            n_samples=3,
            scaler_executions=executions,
            summary="Test report.",
        )
