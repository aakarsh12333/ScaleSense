
"""Intelligent feature scaling pipeline for ScaleSense."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator

from scalesense.intelligence.decision_engine import recommend_scaling
from scalesense.intelligence.models import DecisionReport
from scalesense.scaling.exceptions import (
    InvalidScalingInputError,
    ScalingExecutionError,
)
from scalesense.scaling.models import ScalingConfig, ScalingMethod
from scalesense.scaling.scalers import create_scaler


@dataclass(frozen=True, slots=True)
class IntelligentScalingOutput:
    """Output containing transformed data and intelligence report."""

    data: pd.DataFrame
    report: DecisionReport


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
            raise InvalidScalingInputError(
                "outlier_method must be 'iqr' or 'zscore'."
            )

        try:
            ScalingConfig(
                method=ScalingMethod.MINMAX,
                feature_range=feature_range,
            )
            ScalingConfig(
                method=ScalingMethod.ROBUST,
                quantile_range=quantile_range,
            )
        except (ValueError, TypeError) as error:
            raise InvalidScalingInputError(
                f"Invalid scaling configuration: {error}"
            ) from error

        self._outlier_method = outlier_method
        self._threshold = threshold
        self._feature_range = feature_range
        self._quantile_range = quantile_range

        self._scalers: dict[ScalingMethod, BaseEstimator] = {}
        self._feature_groups: dict[
            ScalingMethod, tuple[str, ...]
        ] = {}

        self._feature_names: tuple[str, ...] | None = None
        self._report: DecisionReport | None = None

    @staticmethod
    def _validate_data(data: pd.DataFrame) -> NDArray[np.float64]:
        """Validate a numerical DataFrame and return its values."""

        if not isinstance(data, pd.DataFrame):
            raise InvalidScalingInputError(
                "Input must be a pandas DataFrame."
            )

        if data.empty:
            raise InvalidScalingInputError(
                "Input DataFrame cannot be empty."
            )

        if not data.columns.is_unique:
            raise InvalidScalingInputError(
                "DataFrame columns must be unique."
            )

        if not all(
            isinstance(column, str) and column.strip()
            for column in data.columns
        ):
            raise InvalidScalingInputError(
                "Feature names must be non-empty strings."
            )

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
            raise InvalidScalingInputError(
                "Dataset contains NaN or infinite values."
            )

        return values

    def _reset(self) -> None:
        """Clear previously fitted pipeline state."""

        self._scalers = {}
        self._feature_groups = {}
        self._feature_names = None
        self._report = None

    @staticmethod
    def _group_recommendations(
        report: DecisionReport,
        feature_names: tuple[str, ...],
    ) -> dict[ScalingMethod, tuple[str, ...]]:
        """Group features according to their recommended scaling method."""

        grouped: dict[ScalingMethod, list[str]] = {}

        recommended_names = [
            recommendation.feature_name
            for recommendation in report.recommendations
        ]

        if (
            len(recommended_names) != len(feature_names)
            or len(set(recommended_names)) != len(recommended_names)
            or set(recommended_names) != set(feature_names)
        ):
            raise ScalingExecutionError(
                "Decision report recommendations do not match "
                "the input feature names."
            )

        for recommendation in report.recommendations:
            if not isinstance(recommendation.method, ScalingMethod):
                raise ScalingExecutionError(
                    "Decision report contains an unsupported scaling method."
                )

            grouped.setdefault(recommendation.method, []).append(
                recommendation.feature_name
            )

        return {
            method: tuple(features)
            for method, features in grouped.items()
        }

    def fit(self, data: pd.DataFrame) -> "IntelligentScalingPipeline":
        """Analyse features and fit their recommended scalers."""

        self._reset()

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

            for method, features in feature_groups.items():
                config = ScalingConfig(
                    method=method,
                    feature_range=self._feature_range,
                    quantile_range=self._quantile_range,
                )

                scaler = create_scaler(config)

                feature_data = data.loc[:, list(features)].to_numpy(
                    dtype=np.float64
                )

                scaler.fit(feature_data)

                fitted_scalers[method] = scaler

            self._scalers = fitted_scalers
            self._feature_groups = feature_groups
            self._feature_names = feature_names
            self._report = report

        except ScalingExecutionError:
            self._reset()
            raise

        except (ValueError, TypeError, FloatingPointError, OverflowError) as error:
            self._reset()

            raise ScalingExecutionError(
                f"Intelligent scaling pipeline failed during fitting: {error}"
            ) from error

        return self

    def transform(self, data: pd.DataFrame) -> IntelligentScalingOutput:
        """Apply previously fitted scalers to new data."""

        if (
            self._feature_names is None
            or self._report is None
            or not self._scalers
        ):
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
            name: position
            for position, name in enumerate(self._feature_names)
        }

        try:
            for method, features in self._feature_groups.items():
                scaler = self._scalers[method]

                feature_values = data.loc[:, list(features)].to_numpy(
                    dtype=np.float64
                )

                scaled_values = np.asarray(
                    scaler.transform(feature_values),
                    dtype=np.float64,
                )

                if scaled_values.shape != (
                    len(data),
                    len(features),
                ):
                    raise ScalingExecutionError(
                        f"Unexpected output shape from {method.value} scaler."
                    )

                if not np.isfinite(scaled_values).all():
                    raise ScalingExecutionError(
                        f"{method.value} scaling produced non-finite values."
                    )

                positions = [
                    column_positions[feature]
                    for feature in features
                ]

                transformed[:, positions] = scaled_values

        except ScalingExecutionError:
            raise

        except (
            ValueError,
            TypeError,
            FloatingPointError,
            OverflowError,
        ) as error:
            raise ScalingExecutionError(
                f"Intelligent scaling pipeline failed during transformation: "
                f"{error}"
            ) from error

        output = pd.DataFrame(
            transformed,
            columns=self._feature_names,
            index=data.index,
        )

        return IntelligentScalingOutput(
            data=output,
            report=self._report,
        )

    def fit_transform(
        self,
        data: pd.DataFrame,
    ) -> IntelligentScalingOutput:
        """Fit all recommended scalers and transform the dataset."""

        self.fit(data)

        return self.transform(data)
