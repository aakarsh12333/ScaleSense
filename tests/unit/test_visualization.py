"""Tests for the ScaleSense visualization engine."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from scalesense.visualization import (
    VisualizationConfig,
    VisualizationEngine,
)


@pytest.fixture
def sample_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [18, 22, 25, 30, 35, 40, 45, 100],
            "salary": [
                20000,
                25000,
                30000,
                35000,
                40000,
                45000,
                50000,
                100000,
            ],
            "experience": [0, 1, 2, 4, 6, 8, 10, 15],
        }
    )


@pytest.fixture
def engine() -> VisualizationEngine:
    return VisualizationEngine(
        VisualizationConfig(
            figsize=(8.0, 5.0),
            dpi=80,
            bins=10,
        )
    )


def test_default_configuration() -> None:
    config = VisualizationConfig()

    assert config.figsize == (10.0, 6.0)
    assert config.dpi == 120
    assert config.bins == 30


@pytest.mark.parametrize(
    "kwargs",
    [
        {"figsize": (0, 5)},
        {"figsize": (5, -1)},
        {"figsize": (5,)},
        {"dpi": 0},
        {"bins": 0},
        {"show_grid": "yes"},
    ],
)
def test_invalid_configuration(kwargs: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError)):
        VisualizationConfig(**kwargs)


def test_distribution_plot(
    engine: VisualizationEngine,
    sample_data: pd.DataFrame,
) -> None:
    figure = engine.plot_distributions(sample_data)

    assert len(figure.axes) == 4
    assert figure.axes[0].get_title() == "Distribution: age"

    plt.close(figure)


def test_distribution_plot_selected_features(
    engine: VisualizationEngine,
    sample_data: pd.DataFrame,
) -> None:
    figure = engine.plot_distributions(
        sample_data,
        features=("age", "salary"),
    )

    assert len(figure.axes) == 2

    plt.close(figure)


def test_outlier_plot(
    engine: VisualizationEngine,
    sample_data: pd.DataFrame,
) -> None:
    figure = engine.plot_outliers(sample_data)

    assert figure.axes[0].get_title() == "Feature Outlier Inspection"

    plt.close(figure)


def test_scaling_comparison_plot(
    engine: VisualizationEngine,
    sample_data: pd.DataFrame,
) -> None:
    scaled = (sample_data - sample_data.min()) / (sample_data.max() - sample_data.min())

    figure = engine.plot_scaling_comparison(
        sample_data,
        scaled,
    )

    assert len(figure.axes) == 4

    plt.close(figure)


def test_correlation_plot(
    engine: VisualizationEngine,
    sample_data: pd.DataFrame,
) -> None:
    figure = engine.plot_correlation(sample_data)

    assert figure.axes[0].get_title() == "Feature Correlation (Pearson)"
    assert len(figure.axes) == 2

    plt.close(figure)


def test_spearman_correlation(
    engine: VisualizationEngine,
    sample_data: pd.DataFrame,
) -> None:
    figure = engine.plot_correlation(
        sample_data,
        method="spearman",
    )

    assert "Spearman" in figure.axes[0].get_title()

    plt.close(figure)


def test_rejects_non_dataframe(
    engine: VisualizationEngine,
) -> None:
    with pytest.raises(TypeError):
        engine.plot_distributions([1, 2, 3])  # type: ignore[arg-type]


def test_rejects_empty_dataframe(
    engine: VisualizationEngine,
) -> None:
    with pytest.raises(ValueError):
        engine.plot_distributions(pd.DataFrame())


def test_rejects_non_numeric_data(
    engine: VisualizationEngine,
) -> None:
    data = pd.DataFrame({"name": ["A", "B", "C"]})

    with pytest.raises(TypeError):
        engine.plot_distributions(data)


def test_rejects_infinite_values(
    engine: VisualizationEngine,
) -> None:
    data = pd.DataFrame({"feature": [1.0, 2.0, np.inf]})

    with pytest.raises(ValueError):
        engine.plot_distributions(data)


def test_rejects_unknown_feature(
    engine: VisualizationEngine,
    sample_data: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="Unknown features"):
        engine.plot_distributions(
            sample_data,
            features=("unknown",),
        )


def test_rejects_duplicate_features(
    engine: VisualizationEngine,
    sample_data: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="duplicates"):
        engine.plot_distributions(
            sample_data,
            features=("age", "age"),
        )


def test_rejects_invalid_correlation_method(
    engine: VisualizationEngine,
    sample_data: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="method"):
        engine.plot_correlation(
            sample_data,
            method="invalid",
        )


def test_rejects_single_feature_correlation(
    engine: VisualizationEngine,
    sample_data: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="At least two"):
        engine.plot_correlation(
            sample_data,
            features=("age",),
        )


def test_scaling_comparison_requires_matching_columns(
    engine: VisualizationEngine,
    sample_data: pd.DataFrame,
) -> None:
    scaled = sample_data[["age", "salary"]]

    with pytest.raises(ValueError, match="identical columns"):
        engine.plot_scaling_comparison(sample_data, scaled)
