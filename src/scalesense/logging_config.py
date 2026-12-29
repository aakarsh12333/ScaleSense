
"""Structured logging configuration for ScaleSense AI."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path


class StructuredLogFormatter(logging.Formatter):
    """Format log records as structured JSON."""

    FIELDS = (
        "event",
        "stage",
        "duration_seconds",
        "n_samples",
        "n_features",
        "n_scaler_groups",
        "method",
        "feature_names",
        "error_type",
    )

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(
                record.created,
                tz=timezone.utc,
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        for field in self.FIELDS:
            if hasattr(record, field):
                payload[field] = getattr(record, field)

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(
            payload,
            ensure_ascii=False,
            default=str,
        )


def configure_logging(
    log_file: str | Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure and return the application logger."""

    logger = logging.getLogger("scalesense")
    logger.setLevel(level)
    logger.propagate = False

    formatter = StructuredLogFormatter()

    if not logger.handlers:
        console_handler = logging.StreamHandler()
        logger.addHandler(console_handler)

    for handler in logger.handlers:
        handler.setFormatter(formatter)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)

        already_exists = any(
            isinstance(handler, logging.FileHandler)
            and Path(handler.baseFilename) == path.resolve()
            for handler in logger.handlers
        )

        if not already_exists:
            file_handler = logging.FileHandler(
                path,
                encoding="utf-8",
            )
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger
