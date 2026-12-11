"""Safe in-memory loading and row-level validation for customer uploads."""
from __future__ import annotations

import csv
from io import BytesIO, StringIO
from pathlib import Path
import math
import os

import numpy as np
import pandas as pd

DEFAULT_MAX_UPLOAD_MB = max(1, int(os.environ.get("CHURN_MAX_UPLOAD_MB", "20")))
DEFAULT_MAX_ROWS = max(1, int(os.environ.get("CHURN_MAX_ROWS", "50000")))
IDENTIFIER_COLUMNS = {"customerid": "CustomerID", "customername": "CustomerName"}


class DatasetUploadError(ValueError):
    """Raised when an uploaded dataset cannot be safely read."""


def read_uploaded_dataset(
    filename: str,
    content: bytes,
    *,
    max_upload_mb: int = DEFAULT_MAX_UPLOAD_MB,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> pd.DataFrame:
    """Read CSV/XLSX bytes without writing the upload to disk."""
    suffix = Path(str(filename)).suffix.lower()
    if suffix not in {".csv", ".xlsx"}:
        raise DatasetUploadError("Unsupported file type. Upload a .csv or .xlsx file.")
    if not isinstance(content, (bytes, bytearray)) or not content:
        raise DatasetUploadError("The uploaded file is empty.")
    if len(content) > max_upload_mb * 1024 * 1024:
        raise DatasetUploadError(f"File exceeds the {max_upload_mb} MB upload limit.")
    if suffix == ".xlsx" and not bytes(content).startswith(b"PK\x03\x04"):
        raise DatasetUploadError("The file extension is .xlsx but the contents are not an Excel workbook.")
    if suffix == ".csv" and bytes(content).startswith(b"PK\x03\x04"):
        raise DatasetUploadError("The file contents look like an Excel workbook, not a CSV file.")

    try:
        if suffix == ".csv":
            decoded = None
            for encoding in ("utf-8-sig", "utf-8", "cp1252"):
                try:
                    decoded = bytes(content).decode(encoding, errors="strict")
                    break
                except UnicodeDecodeError:
                    continue
            if decoded is None:
                raise DatasetUploadError("CSV encoding is unsupported. Save it as UTF-8 and upload again.")
            header_row = next(csv.reader(StringIO(decoded)), [])
            if len(header_row) != len(set(header_row)):
                raise DatasetUploadError("The dataset contains duplicate column names. Rename them and upload again.")
            frame = pd.read_csv(StringIO(decoded))
        else:
            frame = pd.read_excel(BytesIO(content), engine="openpyxl")
    except DatasetUploadError:
        raise
    except Exception as exc:
        # Do not include parser exceptions: they may contain customer values.
        raise DatasetUploadError("The file could not be read. Check that it is a valid CSV or Excel workbook.") from exc

    if frame.empty or len(frame.columns) == 0:
        raise DatasetUploadError("The uploaded dataset contains no customer records or columns.")
    if len(frame) > max_rows:
        raise DatasetUploadError(f"Dataset has {len(frame):,} rows; the limit is {max_rows:,}.")
    if not frame.columns.is_unique:
        raise DatasetUploadError("The dataset contains duplicate column names. Rename them and upload again.")
    return frame


def _identifier_column(frame: pd.DataFrame, canonical: str) -> str | None:
    for column in frame.columns:
        if str(column).strip().casefold() == canonical.casefold():
            return column
    return None


def validate_customer_dataset(
    frame: pd.DataFrame,
    schema: dict,
) -> dict[str, pd.DataFrame | list[str]]:
    """Split an uploaded frame into valid, invalid and duplicate records.

    Duplicate policy: for a non-empty CustomerID, retain the first occurrence
    in source order and classify each later occurrence as a duplicate. Missing
    IDs are not considered duplicates; a generated row reference is supplied.
    """
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Dataset must be a non-empty DataFrame.")
    if not isinstance(schema, dict) or not schema:
        raise ValueError("A non-empty model input schema is required.")

    expected = list(schema)
    id_source = _identifier_column(frame, "CustomerID")
    name_source = _identifier_column(frame, "CustomerName")
    identifier_columns = [c for c in (id_source, name_source) if c is not None]
    missing_columns = [column for column in expected if column not in frame.columns]
    extra_columns = [column for column in frame.columns if column not in expected and column not in identifier_columns]
    if missing_columns:
        # Return row-level invalid records rather than aborting the whole file.
        invalid = frame.copy()
        invalid.insert(0, "Source Row", np.arange(2, len(frame) + 2))
        invalid["Validation Errors"] = "Missing required columns: " + ", ".join(missing_columns)
        return {
            "valid": frame.iloc[0:0].copy(),
            "invalid": invalid,
            "duplicates": frame.iloc[0:0].copy(),
            "missing_columns": missing_columns,
            "extra_columns": extra_columns,
            "identifier_columns": identifier_columns,
        }

    working = frame.copy().reset_index(drop=True)
    working.insert(0, "Source Row", np.arange(2, len(working) + 2))
    if id_source and id_source != "CustomerID":
        working["CustomerID"] = working[id_source]
    elif id_source:
        working["CustomerID"] = working[id_source]
    if name_source and name_source != "CustomerName":
        working["CustomerName"] = working[name_source]
    elif name_source:
        working["CustomerName"] = working[name_source]

    if "CustomerID" not in working.columns:
        working["CustomerID"] = pd.NA
    if "CustomerName" not in working.columns:
        working["CustomerName"] = pd.NA
    working["Row Reference"] = [f"ROW-{n:06d}" for n in range(1, len(working) + 1)]

    id_values = working["CustomerID"].astype("string").str.strip()
    has_id = id_values.notna() & id_values.ne("")
    duplicate_mask = has_id & id_values.str.casefold().duplicated(keep="first")
    duplicates = working.loc[duplicate_mask].copy()
    if not duplicates.empty:
        duplicates["Duplicate Policy"] = "Excluded; first occurrence of CustomerID is retained"
    candidates = working.loc[~duplicate_mask].copy()

    valid_indices: list[int] = []
    errors_by_index: dict[int, str] = {}
    for idx, row in candidates.iterrows():
        errors: list[str] = []
        for column, spec in schema.items():
            value = row[column]
            if pd.isna(value) or (isinstance(value, str) and not value.strip()):
                errors.append(f"{column}: missing value")
                continue
            if spec.get("kind") == "numeric":
                try:
                    number = float(value)
                    if not math.isfinite(number):
                        raise ValueError
                    if number < 0:
                        errors.append(f"{column}: must be 0 or greater")
                    if str(spec.get("dtype", "")).startswith("int") and not number.is_integer():
                        errors.append(f"{column}: must be a whole number")
                except (TypeError, ValueError, OverflowError):
                    errors.append(f"{column}: must be a finite non-negative number")
            elif spec.get("kind") == "categorical":
                allowed = spec.get("choices") or []
                if allowed and str(value).strip() not in allowed:
                    errors.append(f"{column}: unsupported category")
        if errors:
            errors_by_index[idx] = "; ".join(errors)
        else:
            valid_indices.append(idx)

    valid = candidates.loc[valid_indices].copy()
    invalid = candidates.loc[list(errors_by_index)].copy() if errors_by_index else candidates.iloc[0:0].copy()
    if not invalid.empty:
        invalid["Validation Errors"] = [errors_by_index[i] for i in invalid.index]
    # Numeric fields are converted only after validation; model pipeline remains fitted and untouched.
    for column, spec in schema.items():
        if spec.get("kind") == "numeric" and not valid.empty:
            valid[column] = pd.to_numeric(valid[column], errors="raise")
            if str(spec.get("dtype", "")).startswith("int"):
                valid[column] = valid[column].astype("int64")
        elif spec.get("kind") == "categorical" and not valid.empty:
            valid[column] = valid[column].astype(str).str.strip()
    return {
        "valid": valid.reset_index(drop=True),
        "invalid": invalid.reset_index(drop=True),
        "duplicates": duplicates.reset_index(drop=True),
        "missing_columns": missing_columns,
        "extra_columns": extra_columns,
        "identifier_columns": identifier_columns,
    }
