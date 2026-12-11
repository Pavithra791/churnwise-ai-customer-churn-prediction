"""In-memory CSV and Excel report generation for bulk churn analysis."""
from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO, StringIO
import pandas as pd


def build_summary_report(*, all_customers, invalid_records, duplicate_records, metadata, medium_boundary, high_boundary, total_uploaded):
    total = len(all_customers)
    risk_counts = all_customers.get("Risk Category", pd.Series(dtype=str)).value_counts()
    churn_count = int((all_customers.get("Predicted Churn", pd.Series(dtype=str)) == "Likely to Churn").sum())
    probabilities = pd.to_numeric(all_customers.get("Churn Probability", pd.Series(dtype=float)), errors="coerce")
    return pd.DataFrame([
        {"Metric": "Report Generated (UTC)", "Value": datetime.now(timezone.utc).isoformat()},
        {"Metric": "Selected Model", "Value": metadata.get("model", metadata.get("selected_model", "Unknown"))},
        {"Metric": "Model Decision Threshold", "Value": metadata.get("threshold")},
        {"Metric": "Medium Risk Boundary", "Value": medium_boundary},
        {"Metric": "High Risk Boundary", "Value": high_boundary},
        {"Metric": "Total Uploaded Records", "Value": int(total_uploaded)},
        {"Metric": "Valid Records", "Value": int(total)},
        {"Metric": "Customers Analyzed", "Value": int(total)},
        {"Metric": "Invalid Records", "Value": int(len(invalid_records))},
        {"Metric": "Duplicate Records", "Value": int(len(duplicate_records))},
        {"Metric": "Likely to Churn", "Value": churn_count},
        {"Metric": "Likely to Stay", "Value": int(total - churn_count)},
        {"Metric": "High Risk", "Value": int(risk_counts.get("High Risk", 0))},
        {"Metric": "Medium Risk", "Value": int(risk_counts.get("Medium Risk", 0))},
        {"Metric": "Low Risk", "Value": int(risk_counts.get("Low Risk", 0))},
        {"Metric": "Average Churn Probability", "Value": float(probabilities.mean()) if probabilities.notna().any() else None},
    ])


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _sanitize_spreadsheet_cell(value):
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def _sanitize_spreadsheet_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Neutralize spreadsheet formula prefixes in string columns for CSV/Excel safety."""
    sanitized = frame.copy()
    for column in sanitized.columns:
        if pd.api.types.is_object_dtype(sanitized[column]) or pd.api.types.is_string_dtype(sanitized[column]):
            sanitized[column] = sanitized[column].map(_sanitize_spreadsheet_cell)
    return sanitized


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return _sanitize_spreadsheet_frame(frame).to_csv(index=False).encode("utf-8-sig")


def excel_bytes(frame: pd.DataFrame, *, sheet_name: str = "Customers") -> bytes:
    """Return a one-sheet Excel workbook in memory."""
    buffer = BytesIO()
    safe_name = str(sheet_name)[:31] or "Customers"
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        _sanitize_spreadsheet_frame(frame).to_excel(writer, sheet_name=safe_name, index=False)
    return buffer.getvalue()


def excel_workbook_bytes(*, summary, all_customers, invalid_records, duplicate_records=None):
    """Return workbook bytes; all requested report tabs are included."""
    duplicate_records = duplicate_records if duplicate_records is not None else pd.DataFrame()
    high = all_customers.loc[all_customers.get("Risk Category", pd.Series(index=all_customers.index, dtype=str)) == "High Risk"]
    medium = all_customers.loc[all_customers.get("Risk Category", pd.Series(index=all_customers.index, dtype=str)) == "Medium Risk"]
    low = all_customers.loc[all_customers.get("Risk Category", pd.Series(index=all_customers.index, dtype=str)) == "Low Risk"]
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        _sanitize_spreadsheet_frame(summary).to_excel(writer, sheet_name="Summary", index=False)
        _sanitize_spreadsheet_frame(all_customers).to_excel(writer, sheet_name="All Customers", index=False)
        _sanitize_spreadsheet_frame(high).to_excel(writer, sheet_name="High Risk", index=False)
        _sanitize_spreadsheet_frame(medium).to_excel(writer, sheet_name="Medium Risk", index=False)
        _sanitize_spreadsheet_frame(low).to_excel(writer, sheet_name="Low Risk", index=False)
        _sanitize_spreadsheet_frame(invalid_records).to_excel(writer, sheet_name="Invalid Records", index=False)
        # Keep duplicate rows visible as an additional audit sheet.
        if not duplicate_records.empty:
            _sanitize_spreadsheet_frame(duplicate_records).to_excel(writer, sheet_name="Duplicate Records", index=False)
    return buffer.getvalue()


def filtered_segment(frame: pd.DataFrame, risk_category: str) -> pd.DataFrame:
    if "Risk Category" not in frame.columns:
        return frame.iloc[0:0].copy()
    return frame.loc[frame["Risk Category"] == risk_category].copy()
