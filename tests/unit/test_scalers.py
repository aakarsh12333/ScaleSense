"""Tests for the scaling factory."""

import numpy as np
import pytest

from sklearn.preprocessing import (
    MaxAbsScaler,
    MinMaxScaler,
    RobustScaler,
    StandardScaler,
)

from scalesense.scaling.exceptions import InvalidScalingInputError
from scalesense.scaling.models import ScalingConfig, ScalingMethod
from scalesense.scaling.scalers import create_scaler


@pytest.mark.parametrize(
    ("method", "expected_type"),
    [
        (ScalingMethod.ROBUST, RobustScaler),
        (ScalingMethod.STANDARD, StandardScaler),
        (ScalingMethod.MINMAX, MinMaxScaler),
        (ScalingMethod.MAXABS, MaxAbsScaler),
    ],
)
def test_create_scaler(method, expected_type):
    config = ScalingConfig(method=method)

    scaler = create_scaler(config)

    assert isinstance(scaler, expected_type)


def test_minmax_custom_range():
    config = ScalingConfig(
        method=ScalingMethod.MINMAX,
        feature_range=(-1.0, 1.0),
    )

    scaler = create_scaler(config)

    assert scaler.feature_range == (-1.0, 1.0)


def test_robust_custom_quantile_range():
    config = ScalingConfig(
        method=ScalingMethod.ROBUST,
        quantile_range=(10.0, 90.0),
    )

    scaler = create_scaler(config)

    assert scaler.quantile_range == (10.0, 90.0)


def test_scaler_transforms_data():
    data = np.array(
        [
            [10.0, 100.0],
            [20.0, 200.0],
            [30.0, 300.0],
        ]
    )

    scaler = create_scaler(ScalingConfig(method=ScalingMethod.STANDARD))

    transformed = scaler.fit_transform(data)

    assert transformed.shape == data.shape
    assert np.allclose(transformed.mean(axis=0), 0.0)


def test_invalid_configuration_type():
    with pytest.raises(InvalidScalingInputError):
        create_scaler("robust")
