"""Tests for the ScaleSense scaling engine."""

import numpy as np
import pandas as pd
import pytest

from scalesense.scaling import (
    ScalingConfig,
    ScalingEngine,
    ScalingMethod,
)
from scalesense.scaling.exceptions import (
    InvalidScalingInputError,
)


@pytest.fixture
def sample_data():
    return pd.DataFrame(
        {
            "age": [20.0, 30.0, 40.0],
            "salary": [20000.0, 30000.0, 40000.0],
        }
    )


@pytest.mark.parametrize("method", list(ScalingMethod))
def test_engine_scales_data(sample_data, method):
    engine = ScalingEngine(ScalingConfig(method=method))

    output = engine.fit_transform(sample_data)

    assert output.data.shape == sample_data.shape
    assert output.result.method == method
    assert output.result.n_samples == 3
    assert output.result.n_features == 2


def test_engine_preserves_columns_and_index(sample_data):
    engine = ScalingEngine(ScalingConfig(method=ScalingMethod.STANDARD))

    output = engine.fit_transform(sample_data)

    assert list(output.data.columns) == list(sample_data.columns)
    assert output.data.index.equals(sample_data.index)


def test_standard_scaler_mean_is_zero(sample_data):
    engine = ScalingEngine(ScalingConfig(method=ScalingMethod.STANDARD))

    output = engine.fit_transform(sample_data)

    assert np.allclose(
        output.data.mean().to_numpy(),
        0.0,
    )


def test_engine_rejects_empty_dataframe():
    engine = ScalingEngine(ScalingConfig(method=ScalingMethod.STANDARD))

    with pytest.raises(InvalidScalingInputError):
        engine.fit_transform(pd.DataFrame())


def test_transform_requires_fitted_scaler(sample_data):
    engine = ScalingEngine(ScalingConfig(method=ScalingMethod.STANDARD))

    from scalesense.scaling.exceptions import ScalingExecutionError

    with pytest.raises(ScalingExecutionError):
        engine.transform(sample_data)


def test_fit_and_transform_separately(sample_data):
    engine = ScalingEngine(ScalingConfig(method=ScalingMethod.STANDARD))

    training_data = sample_data.iloc[:2]
    testing_data = sample_data.iloc[2:]

    engine.fit(training_data)
    output = engine.transform(testing_data)

    assert output.data.shape == testing_data.shape
    assert output.result.n_samples == 1


def test_transform_preserves_training_parameters(sample_data):
    engine = ScalingEngine(ScalingConfig(method=ScalingMethod.STANDARD))

    training_data = sample_data.iloc[:2]
    testing_data = sample_data.iloc[2:]

    engine.fit(training_data)

    expected = engine.transform(testing_data).data

    # Repeated transformation must use the same fitted parameters.
    actual = engine.transform(testing_data).data

    pd.testing.assert_frame_equal(expected, actual)


def test_transform_rejects_different_feature_order(sample_data):
    engine = ScalingEngine(ScalingConfig(method=ScalingMethod.STANDARD))

    engine.fit(sample_data)

    reordered = sample_data[["salary", "age"]]

    with pytest.raises(InvalidScalingInputError):
        engine.transform(reordered)


def test_engine_rejects_non_numeric_data():
    engine = ScalingEngine(ScalingConfig(method=ScalingMethod.STANDARD))

    data = pd.DataFrame(
        {
            "name": ["A", "B", "C"],
        }
    )

    with pytest.raises(InvalidScalingInputError):
        engine.fit_transform(data)


def test_engine_rejects_missing_values():
    engine = ScalingEngine(ScalingConfig(method=ScalingMethod.STANDARD))

    data = pd.DataFrame(
        {
            "age": [20.0, np.nan, 40.0],
        }
    )

    with pytest.raises(InvalidScalingInputError):
        engine.fit_transform(data)


def test_engine_rejects_infinite_values():
    engine = ScalingEngine(ScalingConfig(method=ScalingMethod.STANDARD))

    data = pd.DataFrame(
        {
            "age": [20.0, np.inf, 40.0],
        }
    )

    with pytest.raises(InvalidScalingInputError):
        engine.fit_transform(data)


def test_engine_rejects_duplicate_columns():
    engine = ScalingEngine(ScalingConfig(method=ScalingMethod.STANDARD))

    data = pd.DataFrame(
        [[1.0, 2.0], [3.0, 4.0]],
        columns=["age", "age"],
    )

    with pytest.raises(InvalidScalingInputError):
        engine.fit_transform(data)


def test_engine_rejects_boolean_columns():
    engine = ScalingEngine(ScalingConfig(method=ScalingMethod.STANDARD))

    data = pd.DataFrame(
        {
            "active": [True, False],
        }
    )

    with pytest.raises(InvalidScalingInputError):
        engine.fit_transform(data)
