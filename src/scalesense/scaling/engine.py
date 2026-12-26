"""Production-ready execution engine for ScaleSense feature scaling."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator

from scalesense.scaling.exceptions import (
    InvalidScalingInputError,
    ScalingExecutionError,
)
from scalesense.scaling.models import ScalingConfig, ScalingResult
from scalesense.scaling.scalers import create_scaler


@dataclass(frozen=True, slots=True)
class ScalingOutput:
    """Container for transformed data and scaling metadata."""

    data: pd.DataFrame
    result: ScalingResult


class ScalingEngine:
    """Fit and apply feature scaling consistently."""

    def __init__(self, config: ScalingConfig) -> None:
        if not isinstance(config, ScalingConfig):
            raise InvalidScalingInputError("config must be a ScalingConfig instance.")

        self._config = config
        self._scaler: BaseEstimator | None = None
        self._feature_names: tuple[str, ...] | None = None

    @staticmethod
    def _validate_data(data: pd.DataFrame) -> NDArray[np.float64]:
        """Validate input and convert it to a numerical array."""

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
            for dtype in data.dtypes
        ):
            raise InvalidScalingInputError("All columns must contain numerical data.")

        try:
            values = data.to_numpy(
                dtype=np.float64,
                na_value=np.nan,
            )
        except (TypeError, ValueError) as error:
            raise InvalidScalingInputError(
                "Input cannot be converted to numerical values."
            ) from error

        if not np.isfinite(values).all():
            raise InvalidScalingInputError("Dataset contains NaN or infinite values.")

        return values

    def fit(self, data: pd.DataFrame) -> "ScalingEngine":
        """Learn scaling parameters from training data."""

        values = self._validate_data(data)

        try:
            scaler = create_scaler(self._config)
            scaler.fit(values)

            self._scaler = scaler
            self._feature_names = tuple(data.columns)

        except (ValueError, TypeError, FloatingPointError, OverflowError) as error:
            self._scaler = None
            self._feature_names = None

            raise ScalingExecutionError(f"Failed to fit scaler: {error}") from error

        return self

    def transform(self, data: pd.DataFrame) -> ScalingOutput:
        """Transform data using previously learned parameters."""

        if self._scaler is None or self._feature_names is None:
            raise ScalingExecutionError("Scaler has not been fitted. Call fit() first.")

        values = self._validate_data(data)

        if tuple(data.columns) != self._feature_names:
            raise InvalidScalingInputError(
                "Input features must match the fitted feature names and order."
            )

        try:
            transformed: NDArray[np.float64] = self._scaler.transform(values)

            if not np.isfinite(transformed).all():
                raise ScalingExecutionError("Scaling produced non-finite values.")

        except ScalingExecutionError:
            raise

        except (ValueError, TypeError, FloatingPointError, OverflowError) as error:
            raise ScalingExecutionError(f"Failed to transform data: {error}") from error

        output = pd.DataFrame(
            transformed,
            columns=data.columns,
            index=data.index,
        )

        result = ScalingResult(
            method=self._config.method,
            feature_names=self._feature_names,
            n_samples=len(data),
            n_features=len(data.columns),
            explanation=(f"Successfully applied {self._config.method.value} scaling."),
        )

        return ScalingOutput(data=output, result=result)

    def fit_transform(self, data: pd.DataFrame) -> ScalingOutput:
        """Fit the scaler and transform the supplied dataset."""

        self.fit(data)
        return self.transform(data)
