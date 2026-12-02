
import pandas as pd
import pytest

from scalesense.ingestion import load_csv
from scalesense.ingestion.exceptions import (
    DatasetNotFoundError,
    DatasetReadError,
    EmptyDatasetError,
    UnsupportedFileFormatError,
)


def test_load_valid_csv(tmp_path):
    file = tmp_path / "sample.csv"
    file.write_text(
        "Name,Age\nAarav,20\nRiya,21\n",
        encoding="utf-8",
    )

    result = load_csv(file)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2
    assert list(result.columns) == ["Name", "Age"]


def test_load_csv_with_quoted_delimiter(tmp_path):
    file = tmp_path / "quoted.csv"
    file.write_text('Name,City\nAarav,"New York, NY"\n', encoding="utf-8")

    result = load_csv(file)

    assert result.loc[0, "City"] == "New York, NY"


def test_file_not_found():
    with pytest.raises(DatasetNotFoundError):
        load_csv("missing.csv")


def test_unsupported_file_format(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("Some data", encoding="utf-8")

    with pytest.raises(UnsupportedFileFormatError):
        load_csv(file)


def test_empty_csv(tmp_path):
    file = tmp_path / "empty.csv"
    file.write_text("", encoding="utf-8")

    with pytest.raises(EmptyDatasetError):
        load_csv(file)


def test_csv_without_data_rows(tmp_path):
    file = tmp_path / "headers_only.csv"
    file.write_text("Name,Age\n", encoding="utf-8")

    with pytest.raises(EmptyDatasetError):
        load_csv(file)


def test_malformed_csv(tmp_path):
    file = tmp_path / "malformed.csv"
    file.write_text(
        "Name,Age\nAarav,20,extra\n",
        encoding="utf-8",
    )

    with pytest.raises(DatasetReadError):
        load_csv(file)
