"""Visualization engine for ScaleSense datasets and scaling results."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from scalesense.visualization.models import VisualizationConfig


class VisualizationEngine:
    """Generate and export reusable visualizations."""

    SUPPORTED_FORMATS = frozenset({"png", "svg", "pdf"})

    def __init__(
        self,
        config: VisualizationConfig | None = None,
    ) -> None:
        self._config = config or VisualizationConfig()

        if not isinstance(self._config, VisualizationConfig):
            raise TypeError("config must be a VisualizationConfig instance.")

    @staticmethod
    def _validate_dataframe(
        data: pd.DataFrame,
        *,
        name: str = "data",
    ) -> None:
        """Validate a non-empty numerical DataFrame."""

        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame.")

        if data.empty:
            raise ValueError(f"{name} cannot be empty.")

        if not data.columns.is_unique:
            raise ValueError(f"{name} must have unique column names.")

        if not all(
            isinstance(column, str) and column.strip() for column in data.columns
        ):
            raise ValueError(f"{name} must have non-empty string column names.")

        if not all(
            pd.api.types.is_numeric_dtype(dtype)
            and not pd.api.types.is_bool_dtype(dtype)
            and not pd.api.types.is_complex_dtype(dtype)
            for dtype in data.dtypes
        ):
            raise TypeError(f"All columns in {name} must be real numerical data.")

        values = data.to_numpy(dtype=np.float64, na_value=np.nan)

        if np.isinf(values).any():
            raise ValueError(f"{name} cannot contain infinite values.")

    @staticmethod
    def _validate_features(
        data: pd.DataFrame,
        features: Sequence[str] | None,
        *,
        minimum: int = 1,
    ) -> tuple[str, ...]:
        """Validate and normalize selected feature names."""

        selected = tuple(features) if features is not None else tuple(data.columns)

        if len(selected) < minimum:
            if minimum == 2:
                raise ValueError("At least two features must be selected.")

            raise ValueError(f"At least {minimum} feature(s) must be selected.")

        if not all(isinstance(feature, str) for feature in selected):
            raise TypeError("Feature names must be strings.")

        if len(set(selected)) != len(selected):
            raise ValueError("Feature selection cannot contain duplicates.")

        unknown = set(selected).difference(data.columns)

        if unknown:
            raise ValueError(f"Unknown features requested: {sorted(unknown)}")

        return selected

    def _create_figure(self) -> tuple[Figure, Axes]:
        """Create a figure and axes using the shared configuration."""

        return plt.subplots(
            figsize=self._config.figsize,
            dpi=self._config.dpi,
        )

    def _finish_figure(self, figure: Figure) -> Figure:
        """Apply final layout configuration."""

        if self._config.tight_layout:
            figure.tight_layout()

        return figure

    def plot_distributions(
        self,
        data: pd.DataFrame,
        features: Sequence[str] | None = None,
    ) -> Figure:
        """Create histograms showing selected feature distributions."""

        self._validate_dataframe(data)
        selected = self._validate_features(data, features)

        count = len(selected)
        columns = min(2, count)
        rows = (count + columns - 1) // columns

        figure, axes = plt.subplots(
            rows,
            columns,
            figsize=(
                self._config.figsize[0],
                self._config.figsize[1] * rows,
            ),
            dpi=self._config.dpi,
            squeeze=False,
        )

        for index, feature in enumerate(selected):
            axis = axes[index // columns][index % columns]
            values = data[feature].dropna().to_numpy(dtype=np.float64)

            if values.size == 0:
                plt.close(figure)
                raise ValueError(f"Feature '{feature}' contains no valid values.")

            axis.hist(values, bins=self._config.bins)
            axis.set_title(f"Distribution: {feature}")
            axis.set_xlabel(feature)
            axis.set_ylabel("Frequency")

            if self._config.show_grid:
                axis.grid(True, alpha=0.3)

        for index in range(count, rows * columns):
            axes[index // columns][index % columns].set_visible(False)

        return self._finish_figure(figure)

    def plot_outliers(
        self,
        data: pd.DataFrame,
        features: Sequence[str] | None = None,
    ) -> Figure:
        """Create box plots to visually inspect feature outliers."""

        self._validate_dataframe(data)
        selected = self._validate_features(data, features)

        values = [
            data[feature].dropna().to_numpy(dtype=np.float64) for feature in selected
        ]

        if any(array.size == 0 for array in values):
            raise ValueError("Selected features must contain valid values.")

        figure, axis = self._create_figure()
        axis.boxplot(values, showmeans=True)
        axis.set_xticks(range(1, len(selected) + 1))
        axis.set_xticklabels(selected)
        axis.set_title("Feature Outlier Inspection")
        axis.set_xlabel("Features")
        axis.set_ylabel("Values")

        if self._config.show_grid:
            axis.grid(True, axis="y", alpha=0.3)

        return self._finish_figure(figure)

    def plot_scaling_comparison(
        self,
        original: pd.DataFrame,
        scaled: pd.DataFrame,
        features: Sequence[str] | None = None,
    ) -> Figure:
        """Compare feature distributions before and after scaling."""

        self._validate_dataframe(original, name="original")
        self._validate_dataframe(scaled, name="scaled")

        if tuple(original.columns) != tuple(scaled.columns):
            raise ValueError(
                "Original and scaled DataFrames must have identical columns "
                "and column order."
            )

        selected = self._validate_features(original, features)

        count = len(selected)
        columns = min(2, count)
        rows = (count + columns - 1) // columns

        figure, axes = plt.subplots(
            rows,
            columns,
            figsize=(
                self._config.figsize[0],
                self._config.figsize[1] * rows,
            ),
            dpi=self._config.dpi,
            squeeze=False,
        )

        for index, feature in enumerate(selected):
            axis = axes[index // columns][index % columns]
            original_values = original[feature].dropna().to_numpy(dtype=np.float64)
            scaled_values = scaled[feature].dropna().to_numpy(dtype=np.float64)

            if original_values.size == 0 or scaled_values.size == 0:
                plt.close(figure)
                raise ValueError(
                    f"Feature '{feature}' must contain valid values in both datasets."
                )

            axis.hist(
                original_values,
                bins=self._config.bins,
                alpha=0.55,
                label="Before scaling",
            )
            axis.hist(
                scaled_values,
                bins=self._config.bins,
                alpha=0.55,
                label="After scaling",
            )
            axis.set_title(f"Scaling comparison: {feature}")
            axis.set_xlabel("Value")
            axis.set_ylabel("Frequency")
            axis.legend()

            if self._config.show_grid:
                axis.grid(True, alpha=0.3)

        for index in range(count, rows * columns):
            axes[index // columns][index % columns].set_visible(False)

        return self._finish_figure(figure)

    def plot_correlation(
        self,
        data: pd.DataFrame,
        method: str = "pearson",
        features: Sequence[str] | None = None,
    ) -> Figure:
        """Create a correlation heatmap for numerical features."""

        self._validate_dataframe(data)

        if not isinstance(method, str):
            raise TypeError("method must be a string.")

        method = method.lower()

        if method not in ("pearson", "spearman", "kendall"):
            raise ValueError("method must be 'pearson', 'spearman', or 'kendall'.")

        selected = self._validate_features(data, features, minimum=2)
        correlation = data.loc[:, list(selected)].corr(method=method)

        figure, axis = self._create_figure()
        matrix = correlation.to_numpy(dtype=np.float64)

        image = axis.imshow(
            matrix,
            vmin=-1.0,
            vmax=1.0,
            aspect="auto",
        )

        axis.set_xticks(range(len(selected)))
        axis.set_yticks(range(len(selected)))
        axis.set_xticklabels(selected, rotation=45, ha="right")
        axis.set_yticklabels(selected)
        axis.set_title(f"Feature Correlation ({method.title()})")

        for row in range(len(selected)):
            for column in range(len(selected)):
                value = matrix[row, column]
                label = f"{value:.2f}" if np.isfinite(value) else "N/A"

                axis.text(
                    column,
                    row,
                    label,
                    ha="center",
                    va="center",
                )

        figure.colorbar(image, ax=axis, label="Correlation")
        return self._finish_figure(figure)

    def plot_missing_values(
        self,
        data: pd.DataFrame,
        features: Sequence[str] | None = None,
    ) -> Figure:
        """Plot missing-value counts and percentages for each feature."""

        self._validate_dataframe(data)
        selected = self._validate_features(data, features)

        counts = data.loc[:, list(selected)].isna().sum()
        percentages = counts / len(data) * 100

        figure, axis = self._create_figure()
        bars = axis.bar(selected, counts.to_numpy())

        axis.set_title("Missing Values by Feature")
        axis.set_xlabel("Features")
        axis.set_ylabel("Missing Values (count)")
        axis.set_ylim(bottom=0)
        axis.tick_params(axis="x", rotation=45)

        for bar, count, percentage in zip(
            bars,
            counts,
            percentages,
            strict=True,
        ):
            axis.annotate(
                f"{count} ({percentage:.1f}%)",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
            )

        if self._config.show_grid:
            axis.grid(True, axis="y", alpha=0.3)

        return self._finish_figure(figure)

    def plot_missingness_matrix(
        self,
        data: pd.DataFrame,
        features: Sequence[str] | None = None,
    ) -> Figure:
        """Visualize the positions of missing and present observations."""

        self._validate_dataframe(data)
        selected = self._validate_features(data, features)

        missingness = data.loc[:, list(selected)].isna().to_numpy(dtype=np.float64)

        figure, axis = self._create_figure()
        image = axis.imshow(
            missingness,
            aspect="auto",
            interpolation="nearest",
            cmap="binary",
            vmin=0,
            vmax=1,
        )

        axis.set_title("Missingness Pattern")
        axis.set_xlabel("Features")
        axis.set_ylabel("Observation")
        axis.set_xticks(range(len(selected)))
        axis.set_xticklabels(selected, rotation=45, ha="right")

        figure.colorbar(
            image,
            ax=axis,
            ticks=[0, 1],
            label="Missingness (0 = Present, 1 = Missing)",
        )

        return self._finish_figure(figure)

    def export_figure(
        self,
        figure: Figure,
        path: str | Path,
        *,
        file_format: str | None = None,
        transparent: bool = False,
    ) -> Path:
        """Export a Matplotlib figure as PNG, SVG, or PDF."""

        if not isinstance(figure, Figure):
            raise TypeError("figure must be a matplotlib Figure instance.")

        if not isinstance(transparent, bool):
            raise TypeError("transparent must be a boolean.")

        if not isinstance(path, (str, Path)):
            raise TypeError("path must be a string or pathlib.Path.")

        if not str(path).strip():
            raise ValueError("Export path cannot be empty.")

        destination = Path(path)

        if destination.exists() and destination.is_dir():
            raise ValueError("Export path must point to a file, not a directory.")

        if file_format is not None:
            if not isinstance(file_format, str):
                raise TypeError("file_format must be a string or None.")

            selected_format = file_format.lower().lstrip(".")
        else:
            selected_format = destination.suffix.lower().lstrip(".")

        if not selected_format:
            raise ValueError(
                "A file extension or an explicit file_format must be provided."
            )

        if selected_format not in self.SUPPORTED_FORMATS:
            supported = ", ".join(sorted(self.SUPPORTED_FORMATS))
            raise ValueError(
                f"Unsupported export format '{selected_format}'. "
                f"Supported formats: {supported}."
            )

        suffix = destination.suffix.lower().lstrip(".")

        if suffix and suffix != selected_format:
            raise ValueError("File extension must match the requested export format.")

        if not suffix:
            destination = destination.with_suffix(f".{selected_format}")

        if not destination.parent.exists():
            raise FileNotFoundError(
                f"Export directory does not exist: {destination.parent}"
            )

        if not destination.parent.is_dir():
            raise NotADirectoryError(
                f"Export parent path is not a directory: {destination.parent}"
            )

        figure.savefig(
            destination,
            format=selected_format,
            dpi=self._config.dpi,
            transparent=transparent,
        )

        return destination
