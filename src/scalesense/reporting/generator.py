"""Feature-level and complete report generation for ScaleSense."""

from collections.abc import Iterable

from scalesense.reporting.exceptions import ReportGenerationError
from scalesense.reporting.models import (
    FeatureReport,
    GeneratedReport,
    OutlierSummary,
    ReportFormat,
    ReportMetadata,
    ReportSection,
    ScalingComparison,
)


class ReportGenerator:
    """Generate structured reports from scaling and detection results."""

    @staticmethod
    def _validate_metadata(metadata: ReportMetadata) -> None:
        if not isinstance(metadata, ReportMetadata):
            raise ReportGenerationError("metadata must be a ReportMetadata instance.")

    @staticmethod
    def _validate_format(output_format: ReportFormat) -> None:
        if not isinstance(output_format, ReportFormat):
            raise ReportGenerationError(
                "output_format must be a supported ReportFormat."
            )

    @staticmethod
    def _validate_items(
        items: Iterable[object],
        expected_type: type,
        item_name: str,
    ) -> tuple:
        try:
            validated_items = tuple(items)
        except TypeError as exc:
            raise ReportGenerationError(f"{item_name} must be an iterable.") from exc

        if not all(isinstance(item, expected_type) for item in validated_items):
            raise ReportGenerationError(
                f"Every item in {item_name} must be "
                f"a {expected_type.__name__} instance."
            )

        return validated_items

    def generate_feature_report(
        self,
        metadata: ReportMetadata,
        feature_reports: Iterable[FeatureReport],
        output_format: ReportFormat = ReportFormat.MARKDOWN,
    ) -> GeneratedReport:
        """Generate a report containing feature-level scaling decisions."""

        self._validate_metadata(metadata)
        self._validate_format(output_format)

        reports = self._validate_items(
            feature_reports, FeatureReport, "feature_reports"
        )

        if not reports:
            raise ReportGenerationError("At least one feature report is required.")

        section_lines = [
            f"Total features processed: {len(reports)}",
            "",
        ]

        for report in reports:
            section_lines.extend(
                [
                    f"Feature: {report.feature_name}",
                    f"Recommended scaler: {report.recommended_scaler}",
                    f"Applied scaler: {report.applied_scaler}",
                    f"Decision reason: {report.reason}",
                    f"Outlier count: {report.outlier_count}",
                    f"Outlier percentage: {report.outlier_percentage:.2f}%",
                    "",
                ]
            )

        section = ReportSection(
            title="Feature Scaling Decisions",
            content="\n".join(section_lines).strip(),
            order=1,
        )

        return GeneratedReport(
            metadata=metadata,
            sections=(section,),
            feature_reports=reports,
            output_format=output_format,
        )

    def generate_outlier_report(
        self,
        metadata: ReportMetadata,
        outlier_summaries: Iterable[OutlierSummary],
        output_format: ReportFormat = ReportFormat.MARKDOWN,
    ) -> GeneratedReport:
        """Generate a report summarizing detected outliers."""

        self._validate_metadata(metadata)
        self._validate_format(output_format)

        summaries = self._validate_items(
            outlier_summaries, OutlierSummary, "outlier_summaries"
        )

        if not summaries:
            raise ReportGenerationError("At least one outlier summary is required.")

        total_outliers = sum(summary.outlier_count for summary in summaries)

        section_lines = [
            f"Features analyzed: {len(summaries)}",
            f"Total detected outliers: {total_outliers}",
            "",
        ]

        for summary in summaries:
            section_lines.extend(
                [
                    f"Feature: {summary.feature_name}",
                    f"Detection method: {summary.detection_method}",
                    f"Outlier count: {summary.outlier_count}",
                    f"Outlier percentage: {summary.outlier_percentage:.2f}%",
                    f"Severity: {summary.severity}",
                    "",
                ]
            )

        section = ReportSection(
            title="Outlier Analysis",
            content="\n".join(section_lines).strip(),
            order=2,
        )

        return GeneratedReport(
            metadata=metadata,
            sections=(section,),
            outlier_summaries=summaries,
            output_format=output_format,
        )

    def generate_decision_explanation_report(
        self,
        metadata: ReportMetadata,
        feature_reports: Iterable[FeatureReport],
        output_format: ReportFormat = ReportFormat.MARKDOWN,
    ) -> GeneratedReport:
        """Generate explanations for individual scaling decisions."""

        self._validate_metadata(metadata)
        self._validate_format(output_format)

        reports = self._validate_items(
            feature_reports, FeatureReport, "feature_reports"
        )

        if not reports:
            raise ReportGenerationError("At least one feature report is required.")

        section_lines = [
            f"Total decisions analyzed: {len(reports)}",
            "",
        ]

        for report in reports:
            matches = report.recommended_scaler == report.applied_scaler

            decision_status = (
                "Recommendation followed"
                if matches
                else "Applied scaler differs from recommendation"
            )

            section_lines.extend(
                [
                    f"Feature: {report.feature_name}",
                    f"Recommended scaler: {report.recommended_scaler}",
                    f"Applied scaler: {report.applied_scaler}",
                    f"Decision status: {decision_status}",
                    f"Explanation: {report.reason}",
                    "",
                ]
            )

        section = ReportSection(
            title="Scaling Decision Explanations",
            content="\n".join(section_lines).strip(),
            order=3,
        )

        return GeneratedReport(
            metadata=metadata,
            sections=(section,),
            feature_reports=reports,
            output_format=output_format,
        )

    def generate_statistics_report(
        self,
        metadata: ReportMetadata,
        comparisons: Iterable[ScalingComparison],
        output_format: ReportFormat = ReportFormat.MARKDOWN,
    ) -> GeneratedReport:
        """Generate before-and-after statistical comparisons."""

        self._validate_metadata(metadata)
        self._validate_format(output_format)

        validated_comparisons = self._validate_items(
            comparisons,
            ScalingComparison,
            "comparisons",
        )

        if not validated_comparisons:
            raise ReportGenerationError(
                "At least one statistical comparison is required."
            )

        section_lines = [
            f"Features compared: {len(validated_comparisons)}",
            "",
        ]

        for comparison in validated_comparisons:
            section_lines.extend(
                [
                    f"Feature: {comparison.feature_name}",
                    f"Original mean: {comparison.original_mean:.6f}",
                    f"Scaled mean: {comparison.scaled_mean:.6f}",
                    f"Original standard deviation: {comparison.original_std:.6f}",
                    f"Scaled standard deviation: {comparison.scaled_std:.6f}",
                    f"Original minimum: {comparison.original_min:.6f}",
                    f"Original maximum: {comparison.original_max:.6f}",
                    f"Scaled minimum: {comparison.scaled_min:.6f}",
                    f"Scaled maximum: {comparison.scaled_max:.6f}",
                    "",
                ]
            )

        section = ReportSection(
            title="Statistical Comparisons",
            content="\n".join(section_lines).strip(),
            order=4,
        )

        return GeneratedReport(
            metadata=metadata,
            sections=(section,),
            comparisons=validated_comparisons,
            output_format=output_format,
        )

    def generate_complete_report(
        self,
        *,
        feature_reports: Iterable[FeatureReport],
        outlier_summaries: Iterable[OutlierSummary],
        comparisons: Iterable[ScalingComparison],
        metadata: ReportMetadata,
        output_format: ReportFormat = ReportFormat.MARKDOWN,
    ) -> GeneratedReport:
        """Aggregate all reporting sections into one complete report."""

        self._validate_metadata(metadata)
        self._validate_format(output_format)

        features = self._validate_items(
            feature_reports,
            FeatureReport,
            "feature_reports",
        )

        outliers = self._validate_items(
            outlier_summaries,
            OutlierSummary,
            "outlier_summaries",
        )

        statistics = self._validate_items(
            comparisons,
            ScalingComparison,
            "comparisons",
        )

        if not features and not outliers and not statistics:
            raise ReportGenerationError(
                "At least one report input collection must contain data."
            )

        sections: list[ReportSection] = []

        if features:
            feature_report = self.generate_feature_report(
                metadata,
                features,
                output_format,
            )
            sections.extend(feature_report.sections)

            decision_report = self.generate_decision_explanation_report(
                metadata,
                features,
                output_format,
            )
            sections.extend(decision_report.sections)

        if outliers:
            outlier_report = self.generate_outlier_report(
                metadata,
                outliers,
                output_format,
            )
            sections.extend(outlier_report.sections)

        if statistics:
            statistics_report = self.generate_statistics_report(
                metadata,
                statistics,
                output_format,
            )
            sections.extend(statistics_report.sections)

        ordered_sections = tuple(sorted(sections, key=lambda section: section.order))

        return GeneratedReport(
            metadata=metadata,
            sections=ordered_sections,
            feature_reports=features,
            outlier_summaries=outliers,
            comparisons=statistics,
            output_format=output_format,
        )
