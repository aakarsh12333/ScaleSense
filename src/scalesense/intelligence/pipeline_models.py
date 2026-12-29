"""Execution metadata models for the intelligent scaling pipeline."""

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
