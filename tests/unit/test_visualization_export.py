"""Tests for visualization figure export."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure

from scalesense.visualization import VisualizationEngine


@pytest.fixture
def engine() -> VisualizationEngine:
    return VisualizationEngine()


@pytest.fixture
def figure() -> Figure:
    result, axis = plt.subplots()
    axis.plot([1, 2, 3], [2, 4, 6])
    yield result
    plt.close(result)


@pytest.mark.parametrize(
    ("extension", "expected_format"),
    [
        ("png", "png"),
        ("svg", "svg"),
        ("pdf", "pdf"),
    ],
)
def test_export_figure_infers_format(
    engine: VisualizationEngine,
    figure: Figure,
    tmp_path,
    extension: str,
    expected_format: str,
) -> None:
    destination = tmp_path / f"chart.{extension}"

    result = engine.export_figure(figure, destination)

    assert result == destination
    assert destination.exists()
    assert destination.stat().st_size > 0
    assert result.suffix == f".{expected_format}"


def test_export_figure_appends_extension(
    engine: VisualizationEngine,
    figure: Figure,
    tmp_path,
) -> None:
    destination = tmp_path / "chart"

    result = engine.export_figure(
        figure,
        destination,
        file_format="png",
    )

    assert result == tmp_path / "chart.png"
    assert result.exists()


def test_export_figure_accepts_uppercase_format(
    engine: VisualizationEngine,
    figure: Figure,
    tmp_path,
) -> None:
    destination = tmp_path / "chart.PNG"

    result = engine.export_figure(figure, destination)

    assert result.exists()


def test_export_figure_supports_transparency(
    engine: VisualizationEngine,
    figure: Figure,
    tmp_path,
) -> None:
    destination = tmp_path / "transparent.png"

    result = engine.export_figure(
        figure,
        destination,
        transparent=True,
    )

    assert result.exists()


def test_export_rejects_non_figure(
    engine: VisualizationEngine,
    tmp_path,
) -> None:
    with pytest.raises(TypeError, match="matplotlib Figure"):
        engine.export_figure(
            object(),  # type: ignore[arg-type]
            tmp_path / "chart.png",
        )


def test_export_rejects_empty_path(
    engine: VisualizationEngine,
    figure: Figure,
) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        engine.export_figure(figure, "")


def test_export_rejects_unsupported_format(
    engine: VisualizationEngine,
    figure: Figure,
    tmp_path,
) -> None:
    with pytest.raises(ValueError, match="Unsupported export format"):
        engine.export_figure(
            figure,
            tmp_path / "chart.jpg",
        )


def test_export_rejects_mismatched_extension(
    engine: VisualizationEngine,
    figure: Figure,
    tmp_path,
) -> None:
    with pytest.raises(ValueError, match="extension must match"):
        engine.export_figure(
            figure,
            tmp_path / "chart.pdf",
            file_format="png",
        )


def test_export_rejects_missing_directory(
    engine: VisualizationEngine,
    figure: Figure,
    tmp_path,
) -> None:
    destination = tmp_path / "missing" / "chart.png"

    with pytest.raises(FileNotFoundError, match="does not exist"):
        engine.export_figure(figure, destination)


def test_export_rejects_directory_as_destination(
    engine: VisualizationEngine,
    figure: Figure,
    tmp_path,
) -> None:
    with pytest.raises(ValueError, match="not a directory"):
        engine.export_figure(figure, tmp_path)


def test_export_rejects_invalid_transparency(
    engine: VisualizationEngine,
    figure: Figure,
    tmp_path,
) -> None:
    with pytest.raises(TypeError, match="transparent"):
        engine.export_figure(
            figure,
            tmp_path / "chart.png",
            transparent="yes",  # type: ignore[arg-type]
        )


def test_export_does_not_close_figure(
    engine: VisualizationEngine,
    figure: Figure,
    tmp_path,
) -> None:
    engine.export_figure(figure, tmp_path / "chart.png")

    assert plt.fignum_exists(figure.number)
