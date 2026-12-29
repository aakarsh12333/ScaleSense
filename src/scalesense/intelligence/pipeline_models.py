"""Execution metadata models for the intelligent scaling pipeline."""

import math
from dataclasses import dataclass

from scalesense.scaling.models import ScalingConfig, ScalingMethod


@dataclass(frozen=True, slots=True)
class ScalerExecution:
    """Metadata describing one scaler execution group."""

    method: ScalingMethod
    feature_names: tuple[str, ...]
    n_samples: int
    config: ScalingConfig

    def __post_init__(self) -> None:
        """Validate scaler execution metadata."""

        if not isinstance(self.method, ScalingMethod):
            raise ValueError("method must be a ScalingMethod.")

        if not isinstance(self.config, ScalingConfig):
            raise ValueError("config must be a ScalingConfig.")

        if self.config.method != self.method:
            raise ValueError("Scaler method must match its configuration.")

        if not self.feature_names:
            raise ValueError("feature_names cannot be empty.")

        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("feature_names must be unique.")

        if not all(
            isinstance(name, str) and name.strip() for name in self.feature_names
        ):
            raise ValueError("Feature names must be non-empty strings.")

        if self.n_samples <= 0:
            raise ValueError("n_samples must be positive.")

    @property
    def n_features(self) -> int:
        """Return the number of features processed by this scaler."""

        return len(self.feature_names)


@dataclass(frozen=True, slots=True)
class ExecutionReport:
    """Metadata describing a successful pipeline transformation."""

    feature_names: tuple[str, ...]
    n_samples: int
    scaler_executions: tuple[ScalerExecution, ...]
    summary: str

    def __post_init__(self) -> None:
        """Validate the execution report."""

        if self.n_samples <= 0:
            raise ValueError("n_samples must be positive.")

        if not self.feature_names:
            raise ValueError("feature_names cannot be empty.")

        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("feature_names must be unique.")

        if not self.scaler_executions:
            raise ValueError("scaler_executions cannot be empty.")

        if not self.summary.strip():
            raise ValueError("summary cannot be empty.")

        executed_features = tuple(
            feature
            for execution in self.scaler_executions
            for feature in execution.feature_names
        )

        if len(set(executed_features)) != len(executed_features):
            raise ValueError("A feature cannot appear in multiple executions.")

        if set(executed_features) != set(self.feature_names):
            raise ValueError("Scaler executions must cover all report features.")

        if any(
            execution.n_samples != self.n_samples
            for execution in self.scaler_executions
        ):
            raise ValueError("All scaler executions must use the report sample count.")

    @property
    def n_features(self) -> int:
        """Return the total number of processed features."""

        return len(self.feature_names)

    @property
    def n_scalers(self) -> int:
        """Return the number of distinct scaler executions."""

        return len(self.scaler_executions)


@dataclass(frozen=True, slots=True)
class StageTiming:
    """Execution duration for an individual pipeline stage."""

    stage: str
    duration_seconds: float

    def __post_init__(self) -> None:
        if not isinstance(self.stage, str) or not self.stage.strip():
            raise ValueError("stage must be a non-empty string.")

        if (
            isinstance(self.duration_seconds, bool)
            or not isinstance(self.duration_seconds, (int, float))
            or not math.isfinite(self.duration_seconds)
            or self.duration_seconds < 0
        ):
            raise ValueError("duration_seconds must be finite and non-negative.")


@dataclass(frozen=True, slots=True)
class FeatureDecisionTrace:
    """Explain the scaling decision for an individual feature."""

    feature_name: str
    method: ScalingMethod
    confidence: float
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            raise ValueError("feature_name must be a non-empty string.")

        if not isinstance(self.method, ScalingMethod):
            raise ValueError("method must be a ScalingMethod.")

        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(self.confidence)
            or not 0 <= self.confidence <= 1
        ):
            raise ValueError("confidence must be between zero and one.")

        if not isinstance(self.reasons, tuple) or not all(
            isinstance(reason, str) and reason.strip()
            for reason in self.reasons
        ):
            raise ValueError("reasons must be a tuple of non-empty strings.")


@dataclass(frozen=True, slots=True)
class ScalerTiming:
    """Performance information for one scaler operation."""

    phase: str
    method: ScalingMethod
    feature_names: tuple[str, ...]
    duration_seconds: float

    def __post_init__(self) -> None:
        if self.phase not in ("fit", "transform"):
            raise ValueError("phase must be 'fit' or 'transform'.")

        if not isinstance(self.method, ScalingMethod):
            raise ValueError("method must be a ScalingMethod.")

        if not isinstance(self.feature_names, tuple) or not self.feature_names:
            raise ValueError("feature_names must be a non-empty tuple.")

        if not all(
            isinstance(name, str) and name.strip()
            for name in self.feature_names
        ):
            raise ValueError("Feature names must be non-empty strings.")

        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("feature_names must be unique.")

        if (
            isinstance(self.duration_seconds, bool)
            or not isinstance(self.duration_seconds, (int, float))
            or not math.isfinite(self.duration_seconds)
            or self.duration_seconds < 0
        ):
            raise ValueError("duration_seconds must be finite and non-negative.")


@dataclass(frozen=True, slots=True)
class PipelineDiagnostics:
    """Complete diagnostic information for a pipeline execution."""

    feature_names: tuple[str, ...]
    n_samples: int
    fit_n_samples: int
    decision_traces: tuple[FeatureDecisionTrace, ...]
    stage_timings: tuple[StageTiming, ...]
    scaler_timings: tuple[ScalerTiming, ...]
    fit_duration_seconds: float
    transform_duration_seconds: float
    total_duration_seconds: float

    def __post_init__(self) -> None:
        if not isinstance(self.feature_names, tuple) or not self.feature_names:
            raise ValueError("feature_names must be a non-empty tuple.")

        if not all(
            isinstance(name, str) and name.strip()
            for name in self.feature_names
        ):
            raise ValueError("Feature names must be non-empty strings.")

        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("feature_names must be unique.")

        for name, value in (
            ("n_samples", self.n_samples),
            ("fit_n_samples", self.fit_n_samples),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

        if not isinstance(self.decision_traces, tuple) or not all(
            isinstance(item, FeatureDecisionTrace)
            for item in self.decision_traces
        ):
            raise ValueError("Invalid decision trace.")

        if not isinstance(self.stage_timings, tuple) or not all(
            isinstance(item, StageTiming)
            for item in self.stage_timings
        ):
            raise ValueError("Invalid stage timing.")

        if not isinstance(self.scaler_timings, tuple) or not all(
            isinstance(item, ScalerTiming)
            for item in self.scaler_timings
        ):
            raise ValueError("Invalid scaler timing.")

        trace_names = tuple(item.feature_name for item in self.decision_traces)
        if (
            len(trace_names) != len(self.feature_names)
            or len(set(trace_names)) != len(trace_names)
            or set(trace_names) != set(self.feature_names)
        ):
            raise ValueError("Decision traces must cover every feature exactly once.")

        for phase in ("fit", "transform"):
            processed = tuple(
                feature
                for timing in self.scaler_timings
                if timing.phase == phase
                for feature in timing.feature_names
            )
            if (
                len(processed) != len(self.feature_names)
                or len(set(processed)) != len(processed)
                or set(processed) != set(self.feature_names)
            ):
                raise ValueError(
                    f"{phase} timings must cover every feature exactly once."
                )

        durations = (
            self.fit_duration_seconds,
            self.transform_duration_seconds,
            self.total_duration_seconds,
        )
        for duration in durations:
            if (
                isinstance(duration, bool)
                or not isinstance(duration, (int, float))
                or not math.isfinite(duration)
                or duration < 0
            ):
                raise ValueError(
                    "Pipeline durations must be finite and non-negative."
                )

        if not math.isclose(
            self.total_duration_seconds,
            self.fit_duration_seconds + self.transform_duration_seconds,
            rel_tol=1e-6,
            abs_tol=1e-9,
        ):
            raise ValueError("Total duration must equal fit plus transform duration.")

    @property
    def n_features(self) -> int:
        """Return the number of processed features."""

        return len(self.feature_names)
