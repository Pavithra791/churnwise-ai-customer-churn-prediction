from io import BytesIO

import pandas as pd
import pytest

from churn_prediction.upload import DatasetUploadError, read_uploaded_dataset, validate_customer_dataset

SCHEMA = {
    "Tenure Months": {"kind": "numeric", "dtype": "int64"},
    "Monthly Charges": {"kind": "numeric", "dtype": "float64"},
    "Contract": {"kind": "categorical", "dtype": "object", "choices": ["Month-to-month", "One year"]},
}


def source_frame():
    return pd.DataFrame({
        "CustomerID": ["A1", "A2", "A3"],
        "CustomerName": ["Ana", "Ben", "Cam"],
        "Tenure Months": [4, 18, 30],
        "Monthly Charges": [80.0, 45.0, 60.0],
        "Contract": ["Month-to-month", "One year", "One year"],
        "Region": ["North", "South", "East"],
    })


def test_read_csv_utf8_bom_and_xlsx():
    csv_data = source_frame().to_csv(index=False).encode("utf-8-sig")
    assert len(read_uploaded_dataset("customers.csv", csv_data)) == 3
    buffer = BytesIO()
    source_frame().to_excel(buffer, index=False)
    assert len(read_uploaded_dataset("customers.xlsx", buffer.getvalue())) == 3


def test_upload_rejects_extension_empty_corrupt_and_limits():
    with pytest.raises(DatasetUploadError):
        read_uploaded_dataset("customers.txt", b"abc")
    with pytest.raises(DatasetUploadError):
        read_uploaded_dataset("customers.csv", b"")
    with pytest.raises(DatasetUploadError):
        read_uploaded_dataset("customers.xlsx", b"not an excel file")
    with pytest.raises(DatasetUploadError, match="not a CSV"):
        read_uploaded_dataset("customers.csv", b"PK\x03\x04fake-xlsx")
    with pytest.raises(DatasetUploadError):
        read_uploaded_dataset("customers.csv", b"a\n1\n", max_upload_mb=0)
    with pytest.raises(DatasetUploadError):
        read_uploaded_dataset("customers.csv", b"a\n1\n2\n", max_rows=1)


def test_validation_preserves_identifiers_and_extra_columns():
    result = validate_customer_dataset(source_frame(), SCHEMA)
    assert len(result["valid"]) == 3
    assert result["valid"]["CustomerName"].tolist() == ["Ana", "Ben", "Cam"]
    assert result["valid"]["Region"].tolist() == ["North", "South", "East"]
    assert "Region" in result["extra_columns"]
    assert result["invalid"].empty


def test_validation_reports_missing_columns_as_invalid():
    result = validate_customer_dataset(pd.DataFrame({"CustomerID": ["A1"]}), SCHEMA)
    assert result["valid"].empty
    assert len(result["invalid"]) == 1
    assert "Missing required columns" in result["invalid"].iloc[0]["Validation Errors"]


def test_validation_rejects_missing_nonfinite_categories_and_fractional_integer():
    frame = source_frame()
    frame["Tenure Months"] = frame["Tenure Months"].astype(float)
    frame.loc[0, "Monthly Charges"] = float("inf")
    frame.loc[1, "Contract"] = "Unknown"
    frame.loc[2, "Tenure Months"] = 1.5
    result = validate_customer_dataset(frame, SCHEMA)
    assert result["valid"].empty
    assert len(result["invalid"]) == 3
    assert result["invalid"]["Validation Errors"].str.len().gt(0).all()


def test_duplicate_customer_id_policy_keeps_first_and_excludes_later():
    frame = pd.concat([source_frame().iloc[[0]], source_frame().iloc[[0]]], ignore_index=True)
    result = validate_customer_dataset(frame, SCHEMA)
    assert len(result["valid"]) == 1
    assert len(result["duplicates"]) == 1
    assert result["valid"].iloc[0]["CustomerName"] == "Ana"


def test_missing_identifiers_get_generated_row_reference():
    frame = source_frame().drop(columns=["CustomerID", "CustomerName"])
    result = validate_customer_dataset(frame, SCHEMA)
    assert result["valid"]["Row Reference"].tolist() == ["ROW-000001", "ROW-000002", "ROW-000003"]


def test_missing_values_are_invalid_and_not_imputed():
    frame = source_frame()
    frame.loc[0, "Monthly Charges"] = None
    result = validate_customer_dataset(frame, SCHEMA)
    assert len(result["invalid"]) == 1
    assert "Monthly Charges: missing value" in result["invalid"].iloc[0]["Validation Errors"]
    assert pd.isna(result["invalid"].iloc[0]["Monthly Charges"])


def test_no_identifier_columns_uses_generated_row_reference():
    frame = source_frame().drop(columns=["CustomerID", "CustomerName"])
    result = validate_customer_dataset(frame, SCHEMA)
    assert "CustomerID" not in result["identifier_columns"]
    assert "CustomerName" not in result["identifier_columns"]
    assert result["valid"]["Row Reference"].tolist() == ["ROW-000001", "ROW-000002", "ROW-000003"]


def test_duplicate_customer_id_is_case_insensitive_and_trimmed():
    frame = pd.concat([source_frame().iloc[[0]], source_frame().iloc[[0]]], ignore_index=True)
    frame.loc[0, "CustomerID"] = " a1 "
    frame.loc[1, "CustomerID"] = "A1"
    result = validate_customer_dataset(frame, SCHEMA)
    assert len(result["valid"]) == 1
    assert len(result["duplicates"]) == 1


def test_read_uploaded_dataset_rejects_duplicate_columns():
    csv_bytes_dup = b"CustomerID,CustomerID,Tenure Months\nA1,A2,5\n"
    with pytest.raises(DatasetUploadError, match="duplicate column names"):
        read_uploaded_dataset("dup.csv", csv_bytes_dup)
