"""Formatting utilities for ScaleSense reports."""

from __future__ import annotations

import csv
import html
import io
import json
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from scalesense.reporting.exceptions import (
    ReportFormattingError,
    UnsupportedReportFormatError,
)
from scalesense.reporting.models import GeneratedReport, ReportFormat


class ReportFormatter:
    """Formats generated reports into supported representations."""

    def format(
        self,
        report: GeneratedReport,
        output_format: ReportFormat,
    ) -> str:
        """Format a generated report."""

        if not isinstance(report, GeneratedReport):
            raise ReportFormattingError("Expected a GeneratedReport instance.")

        if not isinstance(output_format, ReportFormat):
            raise UnsupportedReportFormatError(
                f"Unsupported report format: {output_format}"
            )

        try:
            data = self._serialize(report)

            if output_format is ReportFormat.JSON:
                return self._format_json(data)

            if output_format is ReportFormat.MARKDOWN:
                return self._format_markdown(data)

            if output_format is ReportFormat.HTML:
                return self._format_html(data)

            if output_format is ReportFormat.CSV:
                return self._format_csv(data)

            raise UnsupportedReportFormatError(
                f"Unsupported report format: {output_format}"
            )

        except (ReportFormattingError, UnsupportedReportFormatError):
            raise
        except Exception as exc:
            raise ReportFormattingError("Failed to format report.") from exc

    @staticmethod
    def _serialize(value: Any) -> Any:
        """Convert report objects into JSON-compatible values."""

        if is_dataclass(value) and not isinstance(value, type):
            return ReportFormatter._serialize(asdict(value))

        if isinstance(value, Enum):
            return value.value

        if isinstance(value, (datetime, date)):
            return value.isoformat()

        if isinstance(value, Path):
            return str(value)

        if isinstance(value, dict):
            return {
                str(key): ReportFormatter._serialize(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [ReportFormatter._serialize(item) for item in value]

        if isinstance(value, set):
            return [ReportFormatter._serialize(item) for item in sorted(value, key=str)]

        if value is None or isinstance(value, (str, int, float, bool)):
            return value

        if hasattr(value, "to_dict"):
            return ReportFormatter._serialize(value.to_dict())

        return str(value)

    @staticmethod
    def _format_json(data: dict[str, Any]) -> str:
        return json.dumps(
            data,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    @staticmethod
    def _format_markdown(data: dict[str, Any]) -> str:
        """Create a readable Markdown report."""

        lines = [
            "# ScaleSense AI Report",
            "",
        ]

        metadata = data.get("metadata", {})

        lines.extend(
            [
                "## Report Information",
                "",
            ]
        )

        if isinstance(metadata, dict):
            for key, value in metadata.items():
                lines.append(f"- **{key.replace('_', ' ').title()}:** {value}")

        lines.extend(
            [
                "",
                "---",
                "",
            ]
        )

        sections = data.get("sections", [])

        for section in sections:
            if not isinstance(section, dict):
                continue

            title = section.get("title", "Report Section")
            content = section.get("content", {})

            lines.extend(
                [
                    f"## {title}",
                    "",
                ]
            )

            lines.extend(ReportFormatter._markdown_value(content))

            lines.extend(["", "---", ""])

        return "\n".join(lines).rstrip() + "\n"

    @staticmethod
    def _markdown_value(
        value: Any,
        depth: int = 0,
    ) -> list[str]:
        """Convert nested values into Markdown."""

        if isinstance(value, dict):
            lines = []

            for key, item in value.items():
                label = str(key).replace("_", " ").title()

                if isinstance(item, (dict, list)):
                    lines.append(f"{'#' * min(depth + 3, 6)} {label}")
                    lines.extend(
                        ReportFormatter._markdown_value(
                            item,
                            depth + 1,
                        )
                    )
                else:
                    lines.append(f"- **{label}:** {item}")

            return lines

        if isinstance(value, list):
            lines = []

            for item in value:
                if isinstance(item, (dict, list)):
                    lines.extend(
                        ReportFormatter._markdown_value(
                            item,
                            depth + 1,
                        )
                    )
                else:
                    lines.append(f"- {item}")

            return lines

        return [str(value)]

    @staticmethod
    def _format_html(data: dict[str, Any]) -> str:
        """Generate a standalone HTML report."""

        metadata = data.get("metadata", {})
        sections = data.get("sections", [])

        metadata_html = ""

        if isinstance(metadata, dict):
            metadata_html = "".join(
                (
                    "<tr>"
                    f"<th>{html.escape(str(key))}</th>"
                    f"<td>{html.escape(str(value))}</td>"
                    "</tr>"
                )
                for key, value in metadata.items()
            )

        section_html = ""

        for section in sections:
            if not isinstance(section, dict):
                continue

            title = html.escape(str(section.get("title", "Report Section")))

            content = html.escape(
                json.dumps(
                    section.get("content", {}),
                    indent=2,
                    ensure_ascii=False,
                )
            )

            section_html += f"<section><h2>{title}</h2><pre>{content}</pre></section>"

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ScaleSense AI Report</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            max-width: 1100px;
            margin: 40px auto;
            padding: 20px;
            background: #f5f7fa;
            color: #202938;
        }}
        h1, h2 {{
            color: #183153;
        }}
        section, .metadata {{
            background: white;
            padding: 24px;
            margin-bottom: 20px;
            border-radius: 10px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        pre {{
            overflow-x: auto;
            white-space: pre-wrap;
            overflow-wrap: anywhere;
        }}
    </style>
</head>
<body>
    <h1>ScaleSense AI Report</h1>
    <div class="metadata">
        <h2>Report Information</h2>
        <table>{metadata_html}</table>
    </div>
    {section_html}
</body>
</html>
"""

    @staticmethod
    def _flatten(
        value: Any,
        prefix: str = "",
    ) -> list[tuple[str, str]]:
        """Flatten nested data into CSV-compatible rows."""

        rows = []

        if isinstance(value, dict):
            for key, item in value.items():
                path = f"{prefix}.{key}" if prefix else str(key)

                rows.extend(ReportFormatter._flatten(item, path))

        elif isinstance(value, list):
            for index, item in enumerate(value):
                path = f"{prefix}[{index}]"

                rows.extend(ReportFormatter._flatten(item, path))

        else:
            rows.append((prefix, str(value)))

        return rows

    @staticmethod
    def _format_csv(data: dict[str, Any]) -> str:
        """Generate a CSV representation of the report."""

        buffer = io.StringIO(newline="")

        writer = csv.writer(buffer)

        writer.writerow(["Field", "Value"])

        for key, value in data.items():
            for field, item in ReportFormatter._flatten(
                value,
                str(key),
            ):
                writer.writerow([field, item])

        return buffer.getvalue()
