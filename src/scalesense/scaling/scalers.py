"""Factory for creating supported feature scaling algorithms."""

from sklearn.base import BaseEstimator
from sklearn.preprocessing import (
    MaxAbsScaler,
    MinMaxScaler,
    RobustScaler,
    StandardScaler,
)

from scalesense.scaling.exceptions import InvalidScalingInputError
from scalesense.scaling.models import ScalingConfig, ScalingMethod


def create_scaler(config: ScalingConfig) -> BaseEstimator:
    """Create a scaler based on the supplied configuration.

    Args:
        config: Configuration describing the scaling method.

    Returns:
        A configured scikit-learn scaler.

    Raises:
        InvalidScalingInputError: If the configuration is invalid.
    """

    if not isinstance(config, ScalingConfig):
        raise InvalidScalingInputError("config must be an instance of ScalingConfig.")

    if config.method == ScalingMethod.ROBUST:
        return RobustScaler(quantile_range=config.quantile_range)

    if config.method == ScalingMethod.STANDARD:
        return StandardScaler()

    if config.method == ScalingMethod.MINMAX:
        return MinMaxScaler(feature_range=config.feature_range)

    if config.method == ScalingMethod.MAXABS:
        return MaxAbsScaler()

    raise InvalidScalingInputError(f"Unsupported scaling method: {config.method}")
