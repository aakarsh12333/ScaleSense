
"""Logging configuration for ScaleSense AI."""

import logging
from pathlib import Path


def configure_logging(
    log_file: str | Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure and return the application logger."""

    logger = logging.getLogger("scalesense")
    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    if not logger.handlers:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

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
