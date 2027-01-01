from scalesense.logging_config import configure_logging


def test_logger_name():
    logger = configure_logging()

    assert logger.name == "scalesense"


def test_logger_level():
    logger = configure_logging()

    assert logger.level == 20


def test_logger_has_handler():
    logger = configure_logging()

    assert len(logger.handlers) > 0
