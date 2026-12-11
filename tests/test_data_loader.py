import pandas as pd
import pytest
from churn_prediction.data_loader import validate_dataset, load_dataset


def test_validate_accepts_binary_target():
    validate_dataset(pd.DataFrame({"Churn Value": [0, 1], "x": [2, 3]}))


def test_validate_rejects_missing_target():
    with pytest.raises(ValueError, match="missing required"):
        validate_dataset(pd.DataFrame({"x": [1]}))


def test_validate_rejects_single_class():
    with pytest.raises(ValueError, match="both binary labels"):
        validate_dataset(pd.DataFrame({"Churn Value": [0, 0]}))


def test_load_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "absent.xlsx")


def test_validate_rejects_non_numeric_target_values():
    with pytest.raises(ValueError, match="only numeric binary labels"):
        validate_dataset(pd.DataFrame({"Churn Value": [0, 1, "unknown"], "x": [1, 2, 3]}))


def test_load_csv_excel_and_zip_and_reject_ambiguous_zip(tmp_path):
    import zipfile
    frame = pd.DataFrame({"Churn Value": [0, 1], "x": [10, 20]})
    csv_path = tmp_path / "sample.csv"
    frame.to_csv(csv_path, index=False)
    assert len(load_dataset(csv_path)) == 2

    xlsx_path = tmp_path / "Telco_customer_churn.xlsx"
    frame.to_excel(xlsx_path, index=False)
    assert len(load_dataset(xlsx_path)) == 2

    zip_path = tmp_path / "single.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(xlsx_path, arcname="Telco_customer_churn.xlsx")
    assert len(load_dataset(zip_path)) == 2

    ambiguous_zip = tmp_path / "ambiguous.zip"
    with zipfile.ZipFile(ambiguous_zip, "w") as zf:
        zf.write(xlsx_path, arcname="a/Telco_customer_churn.xlsx")
        zf.write(xlsx_path, arcname="b/Telco_customer_churn.xlsx")
    with pytest.raises(ValueError, match="multiple"):
        load_dataset(ambiguous_zip)

    bad_ext = tmp_path / "data.txt"
    bad_ext.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported dataset format"):
        load_dataset(bad_ext)
