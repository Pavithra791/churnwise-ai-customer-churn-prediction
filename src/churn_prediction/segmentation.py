"""Configurable business risk bands, independent of the model threshold."""
from __future__ import annotations

import math
import pandas as pd

DEFAULT_MEDIUM_BOUNDARY = 0.30
DEFAULT_HIGH_BOUNDARY = 0.70


def validate_risk_boundaries(medium_boundary=DEFAULT_MEDIUM_BOUNDARY, high_boundary=DEFAULT_HIGH_BOUNDARY):
    try:
        medium = float(medium_boundary)
        high = float(high_boundary)
    except (TypeError, ValueError) as exc:
        raise ValueError("Risk boundaries must be numeric values between 0 and 1.") from exc
    if not math.isfinite(medium) or not math.isfinite(high):
        raise ValueError("Risk boundaries must be finite numbers.")
    if not 0 <= medium < high <= 1:
        raise ValueError("Boundaries must satisfy 0 <= medium < high <= 1.")
    return medium, high


def classify_risk(probability, medium_boundary=DEFAULT_MEDIUM_BOUNDARY, high_boundary=DEFAULT_HIGH_BOUNDARY):
    medium, high = validate_risk_boundaries(medium_boundary, high_boundary)
    value = float(probability)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Churn probability must be finite and between 0 and 1.")
    if value >= high:
        return "High Risk"
    if value >= medium:
        return "Medium Risk"
    return "Low Risk"


def segment_customers(frame: pd.DataFrame, *, probability_column="Churn Probability", medium_boundary=DEFAULT_MEDIUM_BOUNDARY, high_boundary=DEFAULT_HIGH_BOUNDARY):
    if probability_column not in frame.columns:
        raise ValueError(f"Missing probability column: {probability_column}")
    medium, high = validate_risk_boundaries(medium_boundary, high_boundary)
    result = frame.copy()
    probabilities = pd.to_numeric(result[probability_column], errors="coerce")
    if probabilities.isna().any() or (~probabilities.between(0, 1)).any():
        raise ValueError("All churn probabilities must be finite values between 0 and 1.")
    result["Risk Category"] = probabilities.map(lambda p: classify_risk(p, medium, high))
    return result


def segment_summary(frame: pd.DataFrame) -> pd.DataFrame:
    order = ["High Risk", "Medium Risk", "Low Risk"]
    counts = frame.get("Risk Category", pd.Series(dtype=str)).value_counts()
    total = int(counts.sum())
    return pd.DataFrame([
        {"Risk Category": name, "Customer Count": int(counts.get(name, 0)), "Percentage": (counts.get(name, 0) / total * 100) if total else 0.0}
        for name in order
    ])
