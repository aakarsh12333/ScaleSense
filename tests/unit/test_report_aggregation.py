"""Tests for complete report aggregation."""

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
    return ReportMetadata(title="Scaling Analysis")


@pytest.fixture
def feature_reports() -> tuple[FeatureReport, ...]:
    return (
        FeatureReport(
            feature_name="age",
            recommended_scaler="StandardScaler",
            applied_scaler="StandardScaler",
            reason="Approximately normal distribution.",
            outlier_count=2,
            outlier_percentage=4.0,
        ),
        FeatureReport(
            feature_name="income",
            recommended_scaler="RobustScaler",
            applied_scaler="RobustScaler",
            reason="High outlier presence.",
            outlier_count=8,
            outlier_percentage=16.0,
        ),
    )


@pytest.fixture
def outlier_summaries() -> tuple[OutlierSummary, ...]:
    return (
        OutlierSummary(
            feature_name="age",
            detection_method="IQR",
            outlier_count=2,
            outlier_percentage=4.0,
            severity="low",
        ),
        OutlierSummary(
            feature_name="income",
            detection_method="IQR",
            outlier_count=8,
            outlier_percentage=16.0,
            severity="high",
        ),
    )


@pytest.fixture
def comparisons() -> tuple[ScalingComparison, ...]:
    return (
        ScalingComparison(
            feature_name="age",
            original_mean=35.0,
            original_std=10.0,
            scaled_mean=0.0,
            scaled_std=1.0,
            original_min=18.0,
            original_max=65.0,
            scaled_min=-1.7,
            scaled_max=3.0,
        ),
    )


def test_generate_complete_report_contains_all_sections(
    generator,
    metadata,
    feature_reports,
    outlier_summaries,
    comparisons,
):
    report = generator.generate_complete_report(
        metadata=metadata,
        feature_reports=feature_reports,
        outlier_summaries=outlier_summaries,
        comparisons=comparisons,
    )

    assert len(report.sections) == 4

    assert [section.title for section in report.sections] == [
        "Feature Scaling Decisions",
        "Outlier Analysis",
        "Scaling Decision Explanations",
        "Statistical Comparisons",
    ]


def test_complete_report_preserves_original_data(
    generator,
    metadata,
    feature_reports,
    outlier_summaries,
    comparisons,
):
    report = generator.generate_complete_report(
        metadata=metadata,
        feature_reports=feature_reports,
        outlier_summaries=outlier_summaries,
        comparisons=comparisons,
    )

    assert report.metadata == metadata
    assert report.feature_reports == feature_reports
    assert report.outlier_summaries == outlier_summaries
    assert report.comparisons == comparisons


def test_complete_report_preserves_output_format(
    generator,
    metadata,
    feature_reports,
):
    report = generator.generate_complete_report(
        metadata=metadata,
        feature_reports=feature_reports,
        outlier_summaries=(),
        comparisons=(),
        output_format=ReportFormat.JSON,
    )

    assert report.output_format == ReportFormat.JSON


def test_complete_report_supports_feature_only(
    generator,
    metadata,
    feature_reports,
):
    report = generator.generate_complete_report(
        metadata=metadata,
        feature_reports=feature_reports,
        outlier_summaries=(),
        comparisons=(),
    )

    assert len(report.sections) == 2
    assert report.sections[0].title == "Feature Scaling Decisions"
    assert report.sections[1].title == "Scaling Decision Explanations"


def test_complete_report_supports_outlier_only(
    generator,
    metadata,
    outlier_summaries,
):
    report = generator.generate_complete_report(
        metadata=metadata,
        feature_reports=(),
        outlier_summaries=outlier_summaries,
        comparisons=(),
    )

    assert len(report.sections) == 1
    assert report.sections[0].title == "Outlier Analysis"


def test_complete_report_supports_statistics_only(
    generator,
    metadata,
    comparisons,
):
    report = generator.generate_complete_report(
        metadata=metadata,
        feature_reports=(),
        outlier_summaries=(),
        comparisons=comparisons,
    )

    assert len(report.sections) == 1
    assert report.sections[0].title == "Statistical Comparisons"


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
    feature_reports,
):
    with pytest.raises(
        ReportGenerationError,
        match="metadata must be a ReportMetadata",
    ):
        generator.generate_complete_report(
            metadata="invalid",
            feature_reports=feature_reports,
            outlier_summaries=(),
            comparisons=(),
        )


def test_complete_report_rejects_invalid_output_format(
    generator,
    metadata,
    feature_reports,
):
    with pytest.raises(
        ReportGenerationError,
        match="supported ReportFormat",
    ):
        generator.generate_complete_report(
            metadata=metadata,
            feature_reports=feature_reports,
            outlier_summaries=(),
            comparisons=(),
            output_format="invalid",
        )


def test_complete_report_accepts_generators(
    generator,
    metadata,
    feature_reports,
    outlier_summaries,
    comparisons,
):
    report = generator.generate_complete_report(
        metadata=metadata,
        feature_reports=(item for item in feature_reports),
        outlier_summaries=(item for item in outlier_summaries),
        comparisons=(item for item in comparisons),
    )

    assert len(report.sections) == 4
    assert len(report.feature_reports) == 2
    assert len(report.outlier_summaries) == 2
    assert len(report.comparisons) == 1


def test_statistics_section_contains_before_and_after_values(
    generator,
    metadata,
    comparisons,
):
    report = generator.generate_statistics_report(
        metadata,
        comparisons,
    )

    content = report.sections[0].content

    assert "Original mean: 35.000000" in content
    assert "Scaled mean: 0.000000" in content
    assert "Original standard deviation: 10.000000" in content
    assert "Scaled standard deviation: 1.000000" in content
