from scalesense.config import DEFAULT_CONFIG, AppConfig


def test_default_application_name():
    assert DEFAULT_CONFIG.app_name == "ScaleSense AI"


def test_default_iqr_multiplier():
    assert DEFAULT_CONFIG.default_iqr_multiplier == 1.5


def test_config_is_immutable():
    config = AppConfig()

    try:
        config.version = "2.0"
    except AttributeError:
        pass
    else:
        raise AssertionError("Config should be immutable")


def test_scaling_range():
    assert DEFAULT_CONFIG.default_scaling_range == (0.0, 1.0)
