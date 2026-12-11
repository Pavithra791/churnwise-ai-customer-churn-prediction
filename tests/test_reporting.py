from io import BytesIO
import pandas as pd
from openpyxl import load_workbook

from churn_prediction.reporting import build_summary_report, csv_bytes, excel_workbook_bytes, filtered_segment


def test_csv_and_excel_reports_have_expected_tabs_and_counts():
    all_customers = pd.DataFrame({
        "CustomerID": ["A", "B", "C"],
        "Churn Probability": [0.9, 0.5, 0.1],
        "Predicted Churn": ["Likely to Churn", "Likely to Churn", "Likely to Stay"],
        "Risk Category": ["High Risk", "Medium Risk", "Low Risk"],
    })
    invalid = pd.DataFrame({"CustomerID": ["D"], "Validation Errors": ["Missing feature"]})
    duplicates = pd.DataFrame({"CustomerID": ["A"]})
    summary = build_summary_report(all_customers=all_customers, invalid_records=invalid, duplicate_records=duplicates, metadata={"model": "Gradient Boosting", "threshold": 0.33}, medium_boundary=0.3, high_boundary=0.7, total_uploaded=5)
    assert b"CustomerID" in csv_bytes(all_customers)
    payload = excel_workbook_bytes(summary=summary, all_customers=all_customers, invalid_records=invalid, duplicate_records=duplicates)
    workbook = load_workbook(BytesIO(payload), read_only=True)
    assert workbook.sheetnames == ["Summary", "All Customers", "High Risk", "Medium Risk", "Low Risk", "Invalid Records", "Duplicate Records"]
    assert workbook["All Customers"].max_row == 4
    assert workbook["High Risk"].max_row == 2
    assert workbook["Invalid Records"].max_row == 2
    assert filtered_segment(all_customers, "High Risk").shape[0] == 1


def test_excel_reports_support_empty_segments():
    empty = pd.DataFrame(columns=["Risk Category", "Churn Probability"])
    summary = pd.DataFrame({"Metric": ["Customers Analyzed"], "Value": [0]})
    payload = excel_workbook_bytes(summary=summary, all_customers=empty, invalid_records=pd.DataFrame())
    workbook = load_workbook(BytesIO(payload), read_only=True)
    assert workbook["High Risk"].max_row == 1


def test_single_sheet_excel_export():
    from churn_prediction.reporting import excel_bytes
    workbook = load_workbook(BytesIO(excel_bytes(pd.DataFrame({"A": [1]}), sheet_name="High Risk Customers")), read_only=True)
    assert workbook.sheetnames == ["High Risk Customers"]


def test_csv_and_excel_neutralize_formula_injection():
    from churn_prediction.reporting import excel_bytes

    frame = pd.DataFrame({
        "CustomerID": ["=CMD|'/C calc'!A0", "+SUM(A1:A2)", "-1+1", "@IMPORT"],
        "CustomerName": ["Safe Name", "\tTabInject", "\rCrInject", "Normal"],
        "Churn Probability": [0.85, 0.20, 0.50, 0.10],
    })
    csv_text = csv_bytes(frame).decode("utf-8-sig")
    assert "'=CMD|'/C calc'!A0" in csv_text
    assert "'+SUM(A1:A2)" in csv_text
    assert "'-1+1" in csv_text
    assert "'@IMPORT" in csv_text

    workbook = load_workbook(BytesIO(excel_bytes(frame)), read_only=True)
    rows = list(workbook["Customers"].iter_rows(values_only=True))
    assert rows[1][0] == "'=CMD|'/C calc'!A0"
    assert rows[1][2] == 0.85
