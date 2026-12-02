
"""CSV dataset loading and validation."""

import csv
from pathlib import Path

import pandas as pd

from scalesense.ingestion.exceptions import (
    DatasetNotFoundError,
    DatasetReadError,
    EmptyDatasetError,
    UnsupportedFileFormatError,
)


def load_csv(
    file_path: str | Path,
    encoding: str = "utf-8-sig",
) -> pd.DataFrame:
    """
    Load a CSV file after validating its path and contents.

    Args:
        file_path: Location of the CSV file.
        encoding: Text encoding used to read the file.

    Returns:
        A pandas DataFrame containing the dataset.

    Raises:
        DatasetNotFoundError: If the file does not exist.
        UnsupportedFileFormatError: If the file is not a CSV.
        EmptyDatasetError: If the file contains no usable rows.
        DatasetReadError: If the file cannot be parsed or decoded.
    """

    path = Path(file_path).expanduser()

    # 1. Validate file existence
    if not path.exists() or not path.is_file():
        raise DatasetNotFoundError(
            f"Dataset file not found: {path}"
        )

    # 2. Validate file extension
    if path.suffix.lower() != ".csv":
        raise UnsupportedFileFormatError(
            "Only CSV files are currently supported."
        )

    # 3. Read the CSV file
    try:
        with path.open("r", encoding=encoding, newline="") as csv_file:
            reader = csv.reader(csv_file, strict=True)
            header = next((row for row in reader if row), None)

            if header is not None:
                for row in reader:
                    if len(row) > len(header):
                        raise DatasetReadError(
                            "The CSV file has an invalid structure."
                        )

        dataframe = pd.read_csv(path, encoding=encoding)

    except pd.errors.EmptyDataError as error:
        raise EmptyDatasetError(
            "The CSV file is empty."
        ) from error

    except UnicodeDecodeError as error:
        raise DatasetReadError(
            f"Unable to decode CSV using {encoding}."
        ) from error

    except pd.errors.ParserError as error:
        raise DatasetReadError(
            "The CSV file has an invalid structure."
        ) from error

    except csv.Error as error:
        raise DatasetReadError(
            "The CSV file has an invalid structure."
        ) from error

    except OSError as error:
        raise DatasetReadError(
            f"Unable to access the CSV file: {error}"
        ) from error

    # 4. Check whether the dataset contains usable rows
    if dataframe.empty:
        raise EmptyDatasetError(
            "The CSV file contains no usable data rows."
        )

    return dataframe