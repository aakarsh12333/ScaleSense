
"""Tests for ScaleSense pipeline diagnostics and observability."""

import json
import logging

import pandas as pd
import pytest

import scalesense.intelligence.pipeline as pipeline_module
from scalesense.intelligence.models import (
    DecisionReport,
    ScalingRecommendation,
)
from scalesense.intelligence.pipeline import IntelligentScalingPipeline
from scalesense.intelligence.pipeline_models import (
    FeatureDecisionTrace,
    PipelineDiagnostics,
    ScalerTiming,
    StageTiming,
)
from scalesense.logging_config import StructuredLogFormatter
from scalesense.scaling.exceptions import ScalingExecutionError
from scalesense.scaling.models import ScalingMethod


def make_report() -> DecisionReport:
    """Create a controlled recommendation report."""

    recommendations = (
        ScalingRecommendation(
            feature_name="age",
            method=ScalingMethod.STANDARD,
            confidence=0.90,
            reasons=("General-purpose standardization.",),
        ),
        ScalingRecommendation(
            feature_name="salary",
            method=ScalingMethod.ROBUST,
            confidence=0.95,
            reasons=("Extreme values were detected.",),
        ),
    )

    return DecisionReport(
        recommendations=recommendations,
        analyses=(),
        summary="Two features analysed.",
    )


def make_data() -> pd.DataFrame:
    """Create a small numerical dataset."""

    return pd.DataFrame(
        {
            "age": [20.0, 30.0, 40.0],
            "salary": [100.0, 200.0, 10000.0],
        }
    )


def test_pipeline_generates_complete_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pipeline should generate complete diagnostics."""

    report = make_report()

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: report,
    )

    output = IntelligentScalingPipeline().fit_transform(make_data())

    diagnostics = output.diagnostics

    assert isinstance(diagnostics, PipelineDiagnostics)
    assert diagnostics.n_samples == 3
    assert diagnostics.fit_n_samples == 3
    assert diagnostics.n_features == 2

    assert diagnostics.fit_duration_seconds >= 0
    assert diagnostics.transform_duration_seconds >= 0

    assert diagnostics.total_duration_seconds == pytest.approx(
        diagnostics.fit_duration_seconds
        + diagnostics.transform_duration_seconds
    )

    assert len(diagnostics.decision_traces) == 2
    assert diagnostics.stage_timings
    assert diagnostics.scaler_timings


def test_decision_trace_preserves_original_reasons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decision diagnostics must preserve recommendation information."""

    report = make_report()

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: report,
    )

    output = IntelligentScalingPipeline().fit_transform(make_data())

    salary_trace = next(
        item
        for item in output.diagnostics.decision_traces
        if item.feature_name == "salary"
    )

    assert salary_trace.method == ScalingMethod.ROBUST
    assert salary_trace.confidence == 0.95
    assert salary_trace.reasons == (
        "Extreme values were detected.",
    )


def test_scaler_timings_cover_all_features(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both fit and transform timings must cover every feature."""

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: make_report(),
    )

    diagnostics = IntelligentScalingPipeline().fit_transform(
        make_data()
    ).diagnostics

    for phase in ("fit", "transform"):
        timings = [
            item
            for item in diagnostics.scaler_timings
            if item.phase == phase
        ]

        processed = {
            feature
            for timing in timings
            for feature in timing.feature_names
        }

        assert processed == {"age", "salary"}


def test_training_and_testing_sample_counts_are_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Diagnostics must distinguish training and transform samples."""

    monkeypatch.setattr(
        pipeline_module,
        "recommend_scaling",
        lambda *args, **kwargs: make_report(),
    )

    pipeline = IntelligentScalingPipeline()

    training_data = make_data()
    pipeline.fit(training_data)

    testing_data = pd.DataFrame(
        {
            "age": [50.0, 60.0],
            "salary": [500.0, 600.0],
        }
    )

    output = pipeline.transform(testing_data)

    assert output.diagnostics.fit_n_samples == 3
    assert output.diagnostics.n_samples == 2


def test_failed_refit_preserves_previous_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed refit must preserve the previous successful fit."""

    valid_report = make_report()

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
        lambda *args, **kwargs: valid_report,
    )

    pipeline = IntelligentScalingPipeline()
    data = make_data()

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
    assert output.diagnostics.fit_n_samples == 3
    assert len(output.diagnostics.decision_traces) == 2


def test_invalid_stage_timing_is_rejected() -> None:
    """Stage duration must be finite and non-negative."""

    with pytest.raises(ValueError):
        StageTiming("analysis", -1.0)

    with pytest.raises(ValueError):
        StageTiming("analysis", float("inf"))


def test_invalid_feature_decision_trace_is_rejected() -> None:
    """Decision confidence must remain within zero and one."""

    with pytest.raises(ValueError):
        FeatureDecisionTrace(
            feature_name="age",
            method=ScalingMethod.STANDARD,
            confidence=1.5,
            reasons=("Invalid confidence.",),
        )


def test_invalid_scaler_phase_is_rejected() -> None:
    """Scaler timing must use a supported execution phase."""

    with pytest.raises(ValueError):
        ScalerTiming(
            phase="predict",
            method=ScalingMethod.STANDARD,
            feature_names=("age",),
            duration_seconds=0.1,
        )


def test_structured_formatter_produces_valid_json() -> None:
    """Logging formatter should produce machine-readable JSON."""

    record = logging.LogRecord(
        name="scalesense.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="pipeline_fit_completed",
        args=(),
        exc_info=None,
    )

    record.event = "pipeline_fit_completed"
    record.stage = "fit"
    record.n_samples = 100

    payload = json.loads(
        StructuredLogFormatter().format(record)
    )

    assert payload["event"] == "pipeline_fit_completed"
    assert payload["stage"] == "fit"
    assert payload["n_samples"] == 100
    assert payload["level"] == "INFO"


def test_pipeline_failure_logs_stage_context(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Pipeline failures should include the failing stage."""

    report = DecisionReport(
        recommendations=(
            ScalingRecommendation(
                feature_name="age",
                method=ScalingMethod.STANDARD,
                confidence=0.90,
                reasons=("Test recommendation.",),
            ),
        ),
        analyses=(),
        summary="Test report.",
    )

    class BrokenScaler:
        """A scaler that deliberately fails."""

        def fit(self, values: object) -> None:
            raise ValueError("Simulated failure.")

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

    test_logger = logging.getLogger("scalesense_test_diagnostics")
    test_logger.handlers.clear()
    test_logger.propagate = True

    monkeypatch.setattr(pipeline_module, "logger", test_logger)

    caplog.set_level(logging.ERROR, logger=test_logger.name)

    with pytest.raises(ScalingExecutionError):
        IntelligentScalingPipeline().fit(
            pd.DataFrame({"age": [20.0, 30.0, 40.0]})
        )

    failure = next(
        record
        for record in caplog.records
        if getattr(record, "event", None) == "pipeline_stage_failed"
    )

    assert failure.stage == "fit_scaler:standard"
    assert failure.error_type == "ValueError"
