"""Tests for advanced ScaleSense visualization features."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from scalesense.visualization import VisualizationEngine


@pytest.fixture
def engine() -> VisualizationEngine:
    return VisualizationEngine()


@pytest.fixture
def incomplete_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [20.0, np.nan, 30.0, 40.0, np.nan],
            "salary": [20000.0, 30000.0, np.nan, 50000.0, 60000.0],
            "experience": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )


def test_plot_missing_values(
    engine: VisualizationEngine,
    incomplete_data: pd.DataFrame,
) -> None:
    figure = engine.plot_missing_values(incomplete_data)

    axis = figure.axes[0]

    assert axis.get_title() == "Missing Values by Feature"
    assert len(axis.patches) == 3
    assert [bar.get_height() for bar in axis.patches] == [2, 1, 0]

    plt.close(figure)


def test_plot_missing_values_selected_features(
    engine: VisualizationEngine,
    incomplete_data: pd.DataFrame,
) -> None:
    figure = engine.plot_missing_values(
        incomplete_data,
        features=("age", "salary"),
    )

    assert len(figure.axes[0].patches) == 2

    plt.close(figure)


def test_plot_missingness_matrix(
    engine: VisualizationEngine,
    incomplete_data: pd.DataFrame,
) -> None:
    figure = engine.plot_missingness_matrix(incomplete_data)

    assert figure.axes[0].get_title() == "Missingness Pattern"
    assert len(figure.axes) == 2

    plt.close(figure)


def test_missingness_matrix_selected_features(
    engine: VisualizationEngine,
    incomplete_data: pd.DataFrame,
) -> None:
    figure = engine.plot_missingness_matrix(
        incomplete_data,
        features=("age", "experience"),
    )

    assert len(figure.axes[0].images) == 1
    assert figure.axes[0].images[0].get_array().shape == (5, 2)

    plt.close(figure)


def test_missing_values_all_complete_data(
    engine: VisualizationEngine,
) -> None:
    data = pd.DataFrame(
        {
            "first": [1.0, 2.0, 3.0],
            "second": [4.0, 5.0, 6.0],
        }
    )

    figure = engine.plot_missing_values(data)

    assert all(bar.get_height() == 0 for bar in figure.axes[0].patches)

    plt.close(figure)


def test_missingness_matrix_all_missing_feature(
    engine: VisualizationEngine,
) -> None:
    data = pd.DataFrame(
        {
            "empty": [np.nan, np.nan, np.nan],
            "complete": [1.0, 2.0, 3.0],
        }
    )

    figure = engine.plot_missingness_matrix(data)

    assert figure.axes[0].images[0].get_array().shape == (3, 2)

    plt.close(figure)


def test_correlation_marks_constant_feature_as_na(
    engine: VisualizationEngine,
) -> None:
    data = pd.DataFrame(
        {
            "constant": [5.0, 5.0, 5.0, 5.0],
            "variable": [1.0, 2.0, 3.0, 4.0],
        }
    )

    figure = engine.plot_correlation(data)

    labels = [text.get_text() for text in figure.axes[0].texts]

    assert "N/A" in labels
    assert "1.00" in labels

    plt.close(figure)


def test_correlation_method_is_case_insensitive(
    engine: VisualizationEngine,
) -> None:
    data = pd.DataFrame(
        {
            "first": [1.0, 2.0, 3.0],
            "second": [3.0, 2.0, 1.0],
        }
    )

    figure = engine.plot_correlation(data, method="SPEARMAN")

    assert "Spearman" in figure.axes[0].get_title()

    plt.close(figure)


def test_missing_values_rejects_unknown_feature(
    engine: VisualizationEngine,
    incomplete_data: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="Unknown features"):
        engine.plot_missing_values(
            incomplete_data,
            features=("unknown",),
        )


def test_missingness_matrix_rejects_non_dataframe(
    engine: VisualizationEngine,
) -> None:
    with pytest.raises(TypeError):
        engine.plot_missingness_matrix([1, 2, 3])  # type: ignore[arg-type]


def test_missingness_matrix_rejects_infinite_values(
    engine: VisualizationEngine,
) -> None:
    data = pd.DataFrame({"feature": [1.0, np.inf, 3.0]})

    with pytest.raises(ValueError, match="infinite"):
        engine.plot_missingness_matrix(data)
