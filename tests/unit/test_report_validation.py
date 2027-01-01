"""Validation tests for the ScaleSense reporting engine."""

import pytest

from scalesense.reporting.exceptions import ReportGenerationError
from scalesense.reporting.generator import ReportGenerator
from scalesense.reporting.models import (
    FeatureReport,
    OutlierSummary,
    ReportFormat,
    ReportMetadata,
    ScalingComparison,
)


@pytest.fixture
def generator() -> ReportGenerator:
    return ReportGenerator()


@pytest.fixture
def metadata() -> ReportMetadata:
    return ReportMetadata(title="Validation Test")


@pytest.fixture
def feature() -> FeatureReport:
    return FeatureReport(
        feature_name="age",
        recommended_scaler="StandardScaler",
        applied_scaler="StandardScaler",
        reason="Approximately normal distribution.",
    )


@pytest.fixture
def second_feature() -> FeatureReport:
    return FeatureReport(
        feature_name="salary",
        recommended_scaler="RobustScaler",
        applied_scaler="RobustScaler",
        reason="Outliers detected.",
    )


@pytest.fixture
def outlier() -> OutlierSummary:
    return OutlierSummary(
        feature_name="age",
        detection_method="IQR",
        outlier_count=2,
        outlier_percentage=5.0,
        severity="low",
    )


@pytest.fixture
def comparison() -> ScalingComparison:
    return ScalingComparison(
        feature_name="age",
        original_mean=30.0,
        original_std=10.0,
        scaled_mean=0.0,
        scaled_std=1.0,
        original_min=10.0,
        original_max=50.0,
        scaled_min=-2.0,
        scaled_max=2.0,
    )


def test_complete_report_accepts_valid_inputs(
    generator,
    metadata,
    feature,
    outlier,
    comparison,
):
    report = generator.generate_complete_report(
        metadata=metadata,
        feature_reports=(feature,),
        outlier_summaries=(outlier,),
        comparisons=(comparison,),
    )

    assert len(report.sections) == 4
    assert report.metadata == metadata
    assert report.feature_reports == (feature,)
    assert report.outlier_summaries == (outlier,)
    assert report.comparisons == (comparison,)


def test_complete_report_preserves_section_order(
    generator,
    metadata,
    feature,
    outlier,
    comparison,
):
    report = generator.generate_complete_report(
        metadata=metadata,
        feature_reports=(feature,),
        outlier_summaries=(outlier,),
        comparisons=(comparison,),
    )

    assert [section.order for section in report.sections] == [
        1,
        2,
        3,
        4,
    ]

    assert [section.title for section in report.sections] == [
        "Feature Scaling Decisions",
        "Outlier Analysis",
        "Scaling Decision Explanations",
        "Statistical Comparisons",
    ]


def test_complete_report_preserves_output_format(
    generator,
    metadata,
    feature,
):
    report = generator.generate_complete_report(
        metadata=metadata,
        feature_reports=(feature,),
        outlier_summaries=(),
        comparisons=(),
        output_format=ReportFormat.JSON,
    )

    assert report.output_format == ReportFormat.JSON


def test_complete_report_accepts_generators(
    generator,
    metadata,
    feature,
    outlier,
    comparison,
):
    report = generator.generate_complete_report(
        metadata=metadata,
        feature_reports=(item for item in (feature,)),
        outlier_summaries=(item for item in (outlier,)),
        comparisons=(item for item in (comparison,)),
    )

    assert len(report.sections) == 4


def test_complete_report_rejects_empty_inputs(
    generator,
    metadata,
):
    with pytest.raises(
        ReportGenerationError,
        match="At least one report input collection",
    ):
        generator.generate_complete_report(
            metadata=metadata,
            feature_reports=(),
            outlier_summaries=(),
            comparisons=(),
        )


@pytest.mark.parametrize(
    "invalid_collection",
    [None, "invalid", b"invalid", 123],
)
def test_complete_report_rejects_invalid_collections(
    generator,
    metadata,
    invalid_collection,
):
    with pytest.raises(ReportGenerationError):
        generator.generate_complete_report(
            metadata=metadata,
            feature_reports=invalid_collection,
            outlier_summaries=(),
            comparisons=(),
        )


@pytest.mark.parametrize(
    ("argument", "value", "message"),
    [
        ("feature_reports", (object(),), "feature_reports"),
        ("outlier_summaries", (object(),), "outlier_summaries"),
        ("comparisons", (object(),), "comparisons"),
    ],
)
def test_complete_report_rejects_invalid_items(
    generator,
    metadata,
    argument,
    value,
    message,
):
    inputs = {
        "feature_reports": (),
        "outlier_summaries": (),
        "comparisons": (),
    }
    inputs[argument] = value

    with pytest.raises(ReportGenerationError, match=message):
        generator.generate_complete_report(
            metadata=metadata,
            **inputs,
        )


def test_complete_report_rejects_invalid_metadata(
    generator,
    feature,
):
    with pytest.raises(
        ReportGenerationError,
        match="metadata must be a ReportMetadata",
    ):
        generator.generate_complete_report(
            metadata="invalid",
            feature_reports=(feature,),
            outlier_summaries=(),
            comparisons=(),
        )


def test_complete_report_rejects_invalid_format(
    generator,
    metadata,
    feature,
):
    with pytest.raises(
        ReportGenerationError,
        match="supported ReportFormat",
    ):
        generator.generate_complete_report(
            metadata=metadata,
            feature_reports=(feature,),
            outlier_summaries=(),
            comparisons=(),
            output_format="invalid",
        )


def test_duplicate_feature_reports_rejected(
    generator,
    metadata,
    feature,
):
    with pytest.raises(
        ReportGenerationError,
        match="Duplicate feature names",
    ):
        generator.generate_complete_report(
            metadata=metadata,
            feature_reports=(feature, feature),
            outlier_summaries=(),
            comparisons=(),
        )


def test_duplicate_outlier_summaries_rejected(
    generator,
    metadata,
    outlier,
):
    with pytest.raises(
        ReportGenerationError,
        match="Duplicate feature names",
    ):
        generator.generate_complete_report(
            metadata=metadata,
            feature_reports=(),
            outlier_summaries=(outlier, outlier),
            comparisons=(),
        )


def test_duplicate_comparisons_rejected(
    generator,
    metadata,
    comparison,
):
    with pytest.raises(
        ReportGenerationError,
        match="Duplicate feature names",
    ):
        generator.generate_complete_report(
            metadata=metadata,
            feature_reports=(),
            outlier_summaries=(),
            comparisons=(comparison, comparison),
        )


def test_unknown_outlier_feature_rejected(
    generator,
    metadata,
    feature,
):
    unknown = OutlierSummary(
        feature_name="salary",
        detection_method="IQR",
        outlier_count=3,
        outlier_percentage=10.0,
    )

    with pytest.raises(
        ReportGenerationError,
        match="salary",
    ):
        generator.generate_complete_report(
            metadata=metadata,
            feature_reports=(feature,),
            outlier_summaries=(unknown,),
            comparisons=(),
        )


def test_unknown_comparison_feature_rejected(
    generator,
    metadata,
    feature,
):
    unknown = ScalingComparison(
        feature_name="salary",
        original_mean=100.0,
        original_std=20.0,
        scaled_mean=0.0,
        scaled_std=1.0,
        original_min=50.0,
        original_max=150.0,
        scaled_min=-2.0,
        scaled_max=2.0,
    )

    with pytest.raises(
        ReportGenerationError,
        match="salary",
    ):
        generator.generate_complete_report(
            metadata=metadata,
            feature_reports=(feature,),
            outlier_summaries=(),
            comparisons=(unknown,),
        )


def test_partial_outlier_report_is_supported(
    generator,
    metadata,
    outlier,
):
    report = generator.generate_complete_report(
        metadata=metadata,
        feature_reports=(),
        outlier_summaries=(outlier,),
        comparisons=(),
    )

    assert len(report.sections) == 1
    assert report.sections[0].title == "Outlier Analysis"


def test_partial_statistics_report_is_supported(
    generator,
    metadata,
    comparison,
):
    report = generator.generate_complete_report(
        metadata=metadata,
        feature_reports=(),
        outlier_summaries=(),
        comparisons=(comparison,),
    )

    assert len(report.sections) == 1
    assert report.sections[0].title == "Statistical Comparisons"


def test_partial_report_allows_different_feature_names(
    generator,
    metadata,
    outlier,
    comparison,
):
    report = generator.generate_complete_report(
        metadata=metadata,
        feature_reports=(),
        outlier_summaries=(outlier,),
        comparisons=(comparison,),
    )

    assert len(report.sections) == 2


def test_duplicate_features_rejected_in_standalone_feature_report(
    generator,
    metadata,
    feature,
):
    with pytest.raises(
        ReportGenerationError,
        match="Duplicate feature names",
    ):
        generator.generate_feature_report(
            metadata,
            (feature, feature),
        )


def test_duplicate_features_rejected_in_standalone_outlier_report(
    generator,
    metadata,
    outlier,
):
    with pytest.raises(
        ReportGenerationError,
        match="Duplicate feature names",
    ):
        generator.generate_outlier_report(
            metadata,
            (outlier, outlier),
        )


def test_duplicate_features_rejected_in_standalone_statistics_report(
    generator,
    metadata,
    comparison,
):
    with pytest.raises(
        ReportGenerationError,
        match="Duplicate feature names",
    ):
        generator.generate_statistics_report(
            metadata,
            (comparison, comparison),
        )


def test_statistics_report_contains_original_and_scaled_values(
    generator,
    metadata,
    comparison,
):
    report = generator.generate_statistics_report(
        metadata,
        (comparison,),
    )

    content = report.sections[0].content

    assert "Original mean: 30.000000" in content
    assert "Scaled mean: 0.000000" in content
    assert "Original standard deviation: 10.000000" in content
    assert "Scaled standard deviation: 1.000000" in content


def test_distinct_features_are_accepted(
    generator,
    metadata,
    feature,
    second_feature,
):
    report = generator.generate_complete_report(
        metadata=metadata,
        feature_reports=(feature, second_feature),
        outlier_summaries=(),
        comparisons=(),
    )

    assert len(report.feature_reports) == 2
