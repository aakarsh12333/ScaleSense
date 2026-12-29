"""Rule-based intelligent scaling recommendation engine."""

import pandas as pd

from scalesense.intelligence.analyzer import analyze_features
from scalesense.intelligence.models import (
    DecisionReport,
    DistributionType,
    FeatureAnalysis,
    OutlierSeverity,
    ScalingRecommendation,
)
from scalesense.scaling.models import ScalingMethod


def _recommend_feature_scaling(
    analysis: FeatureAnalysis,
) -> ScalingRecommendation:
    """Select a scaling method using transparent feature-level heuristics."""

    reasons: list[str] = []

    if analysis.outlier_severity in (
        OutlierSeverity.MODERATE,
        OutlierSeverity.HIGH,
    ):
        method = ScalingMethod.ROBUST
        confidence = 0.90

        reasons.append(
            f"{analysis.outlier_percentage}% of valid values were flagged "
            "as outliers, so RobustScaler is preferred for its resistance "
            "to extreme values."
        )

    elif (
        analysis.minimum is not None
        and analysis.minimum >= 0
        and analysis.zero_percentage >= 50
    ):
        method = ScalingMethod.MAXABS
        confidence = 0.85

        reasons.append(
            f"{analysis.zero_percentage}% of finite values are zero and "
            "the feature is non-negative. MaxAbsScaler preserves zero "
            "values and is suitable for zero-heavy data."
        )

    elif (
        analysis.minimum is not None
        and analysis.minimum >= 0
        and analysis.maximum is not None
        and analysis.maximum > 0
    ):
        method = ScalingMethod.MINMAX
        confidence = 0.75

        reasons.append(
            "The feature contains non-negative values. MinMaxScaler "
            "will map its observed range to the configured range [0, 1]."
        )

    else:
        method = ScalingMethod.STANDARD
        confidence = 0.75

        reasons.append(
            "No strong outlier or zero-heavy non-negative pattern was "
            "detected. StandardScaler is selected as the general-purpose "
            "standardization method."
        )

    if analysis.distribution == DistributionType.POSITIVELY_SKEWED:
        reasons.append(
            "The feature is positively skewed. Scaling changes its "
            "magnitude but does not remove distribution skewness."
        )

    elif analysis.distribution == DistributionType.NEGATIVELY_SKEWED:
        reasons.append(
            "The feature is negatively skewed. Scaling changes its "
            "magnitude but does not remove distribution skewness."
        )

    elif analysis.distribution == DistributionType.CONSTANT:
        reasons.append(
            "The feature is constant. Scaling cannot create information "
            "or variation that is not present."
        )

    elif analysis.distribution == DistributionType.UNKNOWN:
        reasons.append(
            "Distribution characteristics could not be determined "
            "reliably from the available statistics."
        )

    return ScalingRecommendation(
        feature_name=analysis.feature_name,
        method=method,
        confidence=confidence,
        reasons=tuple(reasons),
    )


def recommend_scaling(
    dataframe: pd.DataFrame,
    method: str = "iqr",
    threshold: float | None = None,
) -> DecisionReport:
    """
    Analyze a dataset and recommend a scaler for each numerical feature.

    Args:
        dataframe: Input dataset.
        method: Outlier detection method ('iqr' or 'zscore').
        threshold: Optional outlier detection threshold.

    Returns:
        A DecisionReport containing feature analyses and recommendations.
    """

    analyses = analyze_features(
        dataframe,
        method=method,
        threshold=threshold,
    )

    recommendations = tuple(
        _recommend_feature_scaling(analysis) for analysis in analyses
    )

    if not recommendations:
        summary = "No numerical features were available for scaling."

    else:
        method_counts: dict[ScalingMethod, int] = {}

        for recommendation in recommendations:
            method_counts[recommendation.method] = (
                method_counts.get(recommendation.method, 0) + 1
            )

        summary_parts = [
            f"{scaling_method.value}: {count}"
            for scaling_method, count in method_counts.items()
        ]

        summary = (
            f"Analyzed {len(recommendations)} numerical features. "
            "Recommendations: " + ", ".join(summary_parts) + "."
        )

    return DecisionReport(
        recommendations=recommendations,
        analyses=analyses,
        summary=summary,
    )
