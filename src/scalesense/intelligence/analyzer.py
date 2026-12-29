"""Feature analysis combining profiling and outlier detection."""

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from scalesense.detection import detect_outliers
from scalesense.intelligence.models import (
    DistributionType,
    FeatureAnalysis,
    OutlierSeverity,
)
from scalesense.profiling import profile_dataset


def _classify_outlier_severity(
    outlier_percentage: float,
) -> OutlierSeverity:
    """Classify outlier severity using the percentage of flagged values."""

    if outlier_percentage == 0:
        return OutlierSeverity.NONE

    if outlier_percentage <= 1:
        return OutlierSeverity.LOW

    if outlier_percentage <= 5:
        return OutlierSeverity.MODERATE

    return OutlierSeverity.HIGH


def _classify_distribution(
    skewness: float | None,
    minimum: float | None,
    maximum: float | None,
) -> DistributionType:
    """Classify a distribution using skewness as a heuristic."""

    if minimum is None or maximum is None:
        return DistributionType.UNKNOWN

    if minimum == maximum:
        return DistributionType.CONSTANT

    if skewness is None or not np.isfinite(skewness):
        return DistributionType.UNKNOWN

    if skewness > 1:
        return DistributionType.POSITIVELY_SKEWED

    if skewness < -1:
        return DistributionType.NEGATIVELY_SKEWED

    return DistributionType.APPROXIMATELY_NORMAL


def analyze_features(
    dataframe: pd.DataFrame,
    method: str = "iqr",
    threshold: float | None = None,
) -> tuple[FeatureAnalysis, ...]:
    """
    Analyze numerical features using existing profiling and detection engines.

    Returns:
        A tuple containing one FeatureAnalysis per numerical feature.
    """

    profile = profile_dataset(dataframe)

    outlier_report = detect_outliers(
        dataframe,
        method=method,
        threshold=threshold,
    )

    numeric_indices = [
        index
        for index in range(dataframe.shape[1])
        if (
            is_numeric_dtype(dataframe.iloc[:, index].dtype)
            and not is_bool_dtype(dataframe.iloc[:, index].dtype)
        )
    ]

    numerical_profiles = [profile.columns[index] for index in numeric_indices]

    analyses = []

    for index, column_profile, outlier_result in zip(
        numeric_indices,
        numerical_profiles,
        outlier_report.columns,
        strict=True,
    ):
        series = pd.to_numeric(
            dataframe.iloc[:, index],
            errors="coerce",
        )

        values = series.to_numpy(dtype=float, na_value=np.nan)
        finite_values = values[np.isfinite(values)]

        zero_percentage = (
            float(np.count_nonzero(finite_values == 0) / len(finite_values) * 100)
            if len(finite_values)
            else 0.0
        )

        minimum = float(np.min(finite_values)) if len(finite_values) else None

        maximum = float(np.max(finite_values)) if len(finite_values) else None

        skewness = column_profile.skewness

        analyses.append(
            FeatureAnalysis(
                feature_name=column_profile.name,
                skewness=skewness,
                outlier_count=outlier_result.outlier_count,
                outlier_percentage=outlier_result.outlier_percentage,
                zero_percentage=round(zero_percentage, 2),
                minimum=minimum,
                maximum=maximum,
                distribution=_classify_distribution(
                    skewness,
                    minimum,
                    maximum,
                ),
                outlier_severity=_classify_outlier_severity(
                    outlier_result.outlier_percentage,
                ),
            )
        )

    return tuple(analyses)
