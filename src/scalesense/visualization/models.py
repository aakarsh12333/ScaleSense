"""Configuration models for ScaleSense visualizations."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VisualizationConfig:
    """Shared configuration for generated charts."""

    figsize: tuple[float, float] = (10.0, 6.0)
    dpi: int = 120
    bins: int = 30
    show_grid: bool = True
    tight_layout: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.figsize, tuple) or len(self.figsize) != 2:
            raise ValueError("figsize must be a tuple containing two values.")

        if any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0
            for value in self.figsize
        ):
            raise ValueError("figsize values must be positive numbers.")

        if isinstance(self.dpi, bool) or not isinstance(self.dpi, int):
            raise TypeError("dpi must be an integer.")

        if self.dpi <= 0:
            raise ValueError("dpi must be positive.")

        if isinstance(self.bins, bool) or not isinstance(self.bins, int):
            raise TypeError("bins must be an integer.")

        if self.bins < 1:
            raise ValueError("bins must be at least 1.")

        if not isinstance(self.show_grid, bool):
            raise TypeError("show_grid must be a boolean.")

        if not isinstance(self.tight_layout, bool):
            raise TypeError("tight_layout must be a boolean.")
