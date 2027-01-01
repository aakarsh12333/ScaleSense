"""Tests for reporting model validation."""

import pytest

from scalesense.reporting.models import (
    FeatureReport,
    OutlierSummary,
    ReportMetadata,
    ReportSection,
    ScalingComparison,
)


def test_metadata_rejects_non_string_title():
    with pytest.raises(TypeError, match="title must be a string"):
        ReportMetadata(title=123)


def test_metadata_rejects_empty_title():
    with pytest.raises(ValueError, match="cannot be empty"):
        ReportMetadata(title="   ")


def test_feature_report_rejects_invalid_feature_name():
    with pytest.raises(TypeError, match="feature_name must be a string"):
        FeatureReport(
            feature_name=123,
            recommended_scaler="StandardScaler",
            applied_scaler="StandardScaler",
            reason="Test",
        )


def test_feature_report_rejects_boolean_outlier_count():
    with pytest.raises(TypeError, match="outlier_count must be an integer"):
        FeatureReport(
            feature_name="age",
            recommended_scaler="StandardScaler",
            applied_scaler="StandardScaler",
            reason="Test",
            outlier_count=True,
        )


def test_feature_report_rejects_non_numeric_percentage():
    with pytest.raises(TypeError, match="outlier_percentage must be numeric"):
        FeatureReport(
            feature_name="age",
            recommended_scaler="StandardScaler",
            applied_scaler="StandardScaler",
            reason="Test",
            outlier_percentage="invalid",
        )


def test_outlier_summary_rejects_negative_count():
    with pytest.raises(ValueError, match="cannot be negative"):
        OutlierSummary(
            feature_name="age",
            detection_method="IQR",
            outlier_count=-1,
            outlier_percentage=5.0,
        )


def test_outlier_summary_rejects_invalid_severity():
    with pytest.raises(TypeError, match="severity must be a string"):
        OutlierSummary(
            feature_name="age",
            detection_method="IQR",
            outlier_count=1,
            outlier_percentage=5.0,
            severity=123,
        )


def test_comparison_rejects_non_numeric_values():
    with pytest.raises(TypeError, match="must be numeric"):
        ScalingComparison(
            feature_name="age",
            original_mean="invalid",
            original_std=10.0,
            scaled_mean=0.0,
            scaled_std=1.0,
            original_min=10.0,
            original_max=50.0,
            scaled_min=-2.0,
            scaled_max=2.0,
        )


def test_comparison_rejects_boolean_values():
    with pytest.raises(TypeError, match="must be numeric"):
        ScalingComparison(
            feature_name="age",
            original_mean=True,
            original_std=10.0,
            scaled_mean=0.0,
            scaled_std=1.0,
            original_min=10.0,
            original_max=50.0,
            scaled_min=-2.0,
            scaled_max=2.0,
        )


def test_comparison_rejects_infinite_values():
    with pytest.raises(ValueError, match="must be finite"):
        ScalingComparison(
            feature_name="age",
            original_mean=float("inf"),
            original_std=10.0,
            scaled_mean=0.0,
            scaled_std=1.0,
            original_min=10.0,
            original_max=50.0,
            scaled_min=-2.0,
            scaled_max=2.0,
        )


def test_comparison_rejects_negative_standard_deviation():
    with pytest.raises(ValueError, match="cannot be negative"):
        ScalingComparison(
            feature_name="age",
            original_mean=30.0,
            original_std=-1.0,
            scaled_mean=0.0,
            scaled_std=1.0,
            original_min=10.0,
            original_max=50.0,
            scaled_min=-2.0,
            scaled_max=2.0,
        )


def test_section_rejects_invalid_content():
    with pytest.raises(TypeError, match="content must be a string"):
        ReportSection(
            title="Test",
            content=123,
        )


def test_section_rejects_boolean_order():
    with pytest.raises(TypeError, match="order must be an integer"):
        ReportSection(
            title="Test",
            content="Example",
            order=True,
        )


def test_section_rejects_negative_order():
    with pytest.raises(ValueError, match="cannot be negative"):
        ReportSection(
            title="Test",
            content="Example",
            order=-1,
        )
