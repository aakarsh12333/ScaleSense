"""Intelligent feature scaling pipeline for ScaleSense."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator

from scalesense.intelligence.decision_engine import recommend_scaling
from scalesense.intelligence.models import DecisionReport
from scalesense.intelligence.pipeline_models import (
    ExecutionReport,
    ScalerExecution,
)
from scalesense.scaling.exceptions import (
    InvalidScalingInputError,
    ScalingExecutionError,
)
from scalesense.scaling.models import ScalingConfig, ScalingMethod
from scalesense.scaling.scalers import create_scaler


@dataclass(frozen=True, slots=True)
class IntelligentScalingOutput:
    """Output containing transformed data and execution metadata."""

    data: pd.DataFrame
    report: DecisionReport
    execution_report: ExecutionReport


class IntelligentScalingPipeline:
    """Automatically recommend and apply feature-specific scalers."""

    def __init__(
        self,
        outlier_method: str = "iqr",
        threshold: float | None = None,
        feature_range: tuple[float, float] = (0.0, 1.0),
        quantile_range: tuple[float, float] = (25.0, 75.0),
    ) -> None:
        """Initialize the intelligent scaling pipeline."""

        if outlier_method not in ("iqr", "zscore"):
            raise InvalidScalingInputError("outlier_method must be 'iqr' or 'zscore'.")

        if threshold is not None:
            if (
                isinstance(threshold, (bool, np.bool_))
                or not isinstance(
                    threshold,
                    (int, float, np.integer, np.floating),
                )
                or not np.isfinite(threshold)
                or threshold <= 0
            ):
                raise InvalidScalingInputError(
                    "threshold must be a finite positive number."
                )

        self._feature_range = self._validate_range(
            feature_range,
            "feature_range",
            minimum=None,
            maximum=None,
        )
        self._quantile_range = self._validate_range(
            quantile_range,
            "quantile_range",
            minimum=0.0,
            maximum=100.0,
        )

        self._outlier_method = outlier_method
        self._threshold = threshold

        self._scalers: dict[ScalingMethod, BaseEstimator] = {}
        self._configs: dict[ScalingMethod, ScalingConfig] = {}

        self._feature_groups: dict[ScalingMethod, tuple[str, ...]] = {}

        self._feature_names: tuple[str, ...] | None = None
        self._report: DecisionReport | None = None

    @staticmethod
    def _validate_range(
        value: tuple[float, float],
        name: str,
        minimum: float | None,
        maximum: float | None,
    ) -> tuple[float, float]:
        """Validate a finite two-value numerical range."""

        if not isinstance(value, tuple) or len(value) != 2:
            raise InvalidScalingInputError(
                f"{name} must be a tuple containing two numbers."
            )

        if any(
            isinstance(item, (bool, np.bool_))
            or not isinstance(
                item,
                (int, float, np.integer, np.floating),
            )
            or not np.isfinite(item)
            for item in value
        ):
            raise InvalidScalingInputError(
                f"{name} must contain finite numerical values."
            )

        lower, upper = value

        if lower >= upper:
            raise InvalidScalingInputError(
                f"{name} lower bound must be smaller than upper bound."
            )

        if minimum is not None and lower < minimum:
                raise InvalidScalingInputError(
                    f"{name} lower bound must be at least {minimum}."
                )

        if maximum is not None and upper > maximum:
            raise InvalidScalingInputError(
                f"{name} upper bound cannot exceed {maximum}."
            )

        return float(lower), float(upper)

    @staticmethod
    def _validate_data(data: pd.DataFrame) -> NDArray[np.float64]:
        """Validate a numerical DataFrame and return its values."""

        if not isinstance(data, pd.DataFrame):
            raise InvalidScalingInputError("Input must be a pandas DataFrame.")

        if data.empty:
            raise InvalidScalingInputError("Input DataFrame cannot be empty.")

        if not data.columns.is_unique:
            raise InvalidScalingInputError("DataFrame columns must be unique.")

        if not all(
            isinstance(column, str) and column.strip() for column in data.columns
        ):
            raise InvalidScalingInputError("Feature names must be non-empty strings.")

        if not all(
            pd.api.types.is_numeric_dtype(dtype)
            and not pd.api.types.is_bool_dtype(dtype)
            and not pd.api.types.is_complex_dtype(dtype)
            for dtype in data.dtypes
        ):
            raise InvalidScalingInputError(
                "All features must contain real numerical data."
            )

        try:
            values = data.to_numpy(
                dtype=np.float64,
                na_value=np.nan,
            )
        except (TypeError, ValueError, OverflowError) as error:
            raise InvalidScalingInputError(
                "Dataset cannot be converted to numerical values."
            ) from error

        if not np.isfinite(values).all():
            raise InvalidScalingInputError("Dataset contains NaN or infinite values.")

        return values

    @staticmethod
    def _group_recommendations(
        report: DecisionReport,
        feature_names: tuple[str, ...],
    ) -> dict[ScalingMethod, tuple[str, ...]]:
        """Validate and group feature recommendations."""

        if not isinstance(report, DecisionReport):
            raise ScalingExecutionError("Decision engine must return a DecisionReport.")

        if not isinstance(report.summary, str) or not report.summary.strip():
            raise ScalingExecutionError("Decision report must contain a valid summary.")

        grouped: dict[ScalingMethod, list[str]] = {}

        recommendations = report.recommendations

        if not isinstance(recommendations, tuple):
            raise ScalingExecutionError("Decision recommendations must be a tuple.")

        recommended_names: list[str] = []

        for recommendation in recommendations:
            if not hasattr(recommendation, "feature_name"):
                raise ScalingExecutionError("Invalid scaling recommendation.")

            if not isinstance(recommendation.feature_name, str):
                raise ScalingExecutionError(
                    "Recommendation feature name must be a string."
                )

            if recommendation.feature_name not in feature_names:
                raise ScalingExecutionError(
                    "Recommendation references an unknown feature."
                )

            if not isinstance(recommendation.method, ScalingMethod):
                raise ScalingExecutionError(
                    "Recommendation contains an unsupported scaling method."
                )

            if (
                not isinstance(recommendation.confidence, (int, float))
                or isinstance(recommendation.confidence, bool)
                or not np.isfinite(recommendation.confidence)
                or not 0 <= recommendation.confidence <= 1
            ):
                raise ScalingExecutionError(
                    "Recommendation confidence must be between 0 and 1."
                )

            if not isinstance(recommendation.reasons, tuple) or not all(
                isinstance(reason, str) and reason.strip()
                for reason in recommendation.reasons
            ):
                raise ScalingExecutionError(
                    "Recommendation reasons must be valid text entries."
                )

            recommended_names.append(recommendation.feature_name)

            grouped.setdefault(recommendation.method, []).append(
                recommendation.feature_name
            )

        if (
            len(recommended_names) != len(feature_names)
            or len(set(recommended_names)) != len(recommended_names)
            or set(recommended_names) != set(feature_names)
        ):
            raise ScalingExecutionError(
                "Decision recommendations do not match input features."
            )

        return {method: tuple(features) for method, features in grouped.items()}

    def fit(self, data: pd.DataFrame) -> "IntelligentScalingPipeline":
        """Analyse features and fit their recommended scalers."""

        self._validate_data(data)

        feature_names = tuple(data.columns)

        try:
            report = recommend_scaling(
                data,
                method=self._outlier_method,
                threshold=self._threshold,
            )

            feature_groups = self._group_recommendations(
                report,
                feature_names,
            )

            fitted_scalers: dict[ScalingMethod, BaseEstimator] = {}
            fitted_configs: dict[ScalingMethod, ScalingConfig] = {}

            for method, features in feature_groups.items():
                config = ScalingConfig(
                    method=method,
                    feature_range=self._feature_range,
                    quantile_range=self._quantile_range,
                )

                scaler = create_scaler(config)

                feature_data = data.loc[:, list(features)].to_numpy(dtype=np.float64)

                scaler.fit(feature_data)

                fitted_scalers[method] = scaler
                fitted_configs[method] = config

        except ScalingExecutionError:
            raise

        except (
            ValueError,
            TypeError,
            FloatingPointError,
            OverflowError,
        ) as error:
            raise ScalingExecutionError(f"Pipeline fitting failed: {error}") from error

        # A failed refit therefore preserves the previous working state.

        self._scalers = fitted_scalers
        self._configs = fitted_configs
        self._feature_groups = feature_groups
        self._feature_names = feature_names
        self._report = report

        return self

    def transform(self, data: pd.DataFrame) -> IntelligentScalingOutput:
        """Transform data using previously fitted scaling parameters."""

        if self._feature_names is None or self._report is None or not self._scalers:
            raise ScalingExecutionError(
                "Pipeline has not been fitted. Call fit() first."
            )

        values = self._validate_data(data)

        if tuple(data.columns) != self._feature_names:
            raise InvalidScalingInputError(
                "Input features must match fitted feature names and order."
            )

        transformed = np.empty_like(values)

        column_positions = {
            name: position for position, name in enumerate(self._feature_names)
        }

        executions: list[ScalerExecution] = []

        try:
            for method, features in self._feature_groups.items():
                scaler = self._scalers[method]
                config = self._configs[method]

                feature_values = data.loc[:, list(features)].to_numpy(dtype=np.float64)

                scaled_values = np.asarray(
                    scaler.transform(feature_values),
                    dtype=np.float64,
                )

                expected_shape = (len(data), len(features))

                if scaled_values.shape != expected_shape:
                    raise ScalingExecutionError(
                        f"Unexpected output shape from {method.value} scaler."
                    )

                if not np.isfinite(scaled_values).all():
                    raise ScalingExecutionError(
                        f"{method.value} scaling produced non-finite values."
                    )

                positions = [column_positions[feature] for feature in features]

                transformed[:, positions] = scaled_values

                executions.append(
                    ScalerExecution(
                        method=method,
                        feature_names=features,
                        n_samples=len(data),
                        config=config,
                    )
                )

        except ScalingExecutionError:
            raise

        except (
            ValueError,
            TypeError,
            FloatingPointError,
            OverflowError,
        ) as error:
            raise ScalingExecutionError(
                f"Pipeline transformation failed: {error}"
            ) from error

        output = pd.DataFrame(
            transformed,
            columns=self._feature_names,
            index=data.index,
        )

        summary = (
            f"Successfully transformed {len(data)} samples across "
            f"{len(self._feature_names)} features using "
            f"{len(executions)} scaler groups."
        )

        execution_report = ExecutionReport(
            feature_names=self._feature_names,
            n_samples=len(data),
            scaler_executions=tuple(executions),
            summary=summary,
        )

        return IntelligentScalingOutput(
            data=output,
            report=self._report,
            execution_report=execution_report,
        )

    def fit_transform(
        self,
        data: pd.DataFrame,
    ) -> IntelligentScalingOutput:
        """Fit recommended scalers and transform the supplied dataset."""

        self.fit(data)

        return self.transform(data)
