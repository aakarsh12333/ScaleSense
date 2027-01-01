"""Export generated ScaleSense reports to disk."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from scalesense.reporting.exceptions import (
    ReportExportError,
)
from scalesense.reporting.formatter import ReportFormatter
from scalesense.reporting.models import (
    GeneratedReport,
    ReportFormat,
)


class ReportExporter:
    """Exports reports into JSON, Markdown, HTML and CSV files."""

    _EXTENSIONS = {
        ReportFormat.JSON: ".json",
        ReportFormat.MARKDOWN: ".md",
        ReportFormat.HTML: ".html",
        ReportFormat.CSV: ".csv",
    }

    def __init__(
        self,
        formatter: ReportFormatter | None = None,
    ) -> None:
        self._formatter = formatter or ReportFormatter()

    def export(
        self,
        report: GeneratedReport,
        output_path: str | Path,
        output_format: ReportFormat,
    ) -> Path:
        """Format and save a report to disk."""

        if not isinstance(report, GeneratedReport):
            raise ReportExportError("Expected a GeneratedReport instance.")

        if not isinstance(output_format, ReportFormat):
            raise ReportExportError(f"Unsupported report format: {output_format}")

        path = Path(output_path)

        if not path.name:
            raise ReportExportError("Output path must include a filename.")

        if path.suffix.lower() != self._EXTENSIONS[output_format]:
            raise ReportExportError(
                f"Output file extension does not match {output_format.value}."
            )

        try:
            content = self._formatter.format(
                report,
                output_format,
            )

            return self._write_atomically(path, content)

        except ReportExportError:
            raise
        except Exception as exc:
            raise ReportExportError(f"Failed to export report to {path}.") from exc

    @staticmethod
    def _write_atomically(
        output_path: Path,
        content: str,
    ) -> Path:
        """Write report content using an atomic replacement."""

        temporary_path: Path | None = None

        try:
            output_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=output_path.parent,
                prefix=f".{output_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)

                temporary_file.write(content)
                temporary_file.flush()

                os.fsync(temporary_file.fileno())

            temporary_path.replace(output_path)

            return output_path

        except OSError as exc:
            raise ReportExportError(
                f"Could not write report to {output_path}."
            ) from exc

        finally:
            if temporary_path is not None and temporary_path.exists():
                try:
                    temporary_path.unlink()
                except OSError:
                    pass
