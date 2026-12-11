"""Batch inference using the existing fitted preprocessor and trained model."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

from .predict import predict_customer_churn_batch
from .segmentation import segment_customers


def predict_customer_batch(
    valid_customers: pd.DataFrame,
    *,
    model,
    preprocessor,
    metadata: dict,
    schema: dict,
    medium_boundary: float = 0.30,
    high_boundary: float = 0.70,
    batch_size: int = 1000,
) -> pd.DataFrame:
    """Predict all valid rows while preserving source order and identifiers."""
    if valid_customers.empty:
        return valid_customers.copy().assign(
            **{"Churn Probability": pd.Series(dtype=float), "Predicted Churn": pd.Series(dtype=str),
               "Risk Category": pd.Series(dtype=str), "Decision Threshold": pd.Series(dtype=float),
               "Selected Model": pd.Series(dtype=str)}
        )
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    features = list(schema)
    missing = [name for name in features if name not in valid_customers.columns]
    if missing:
        raise ValueError(f"Missing required model features: {missing}")
    threshold = float(metadata["threshold"])
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Saved model decision threshold is invalid.")

    probabilities: list[float] = []
    for start in range(0, len(valid_customers), batch_size):
        chunk = valid_customers.iloc[start:start + batch_size].loc[:, features]
        chunk_probabilities = predict_customer_churn_batch(
            chunk, preprocessor=preprocessor, model=model, threshold=threshold
        )
        probabilities.extend(chunk_probabilities.tolist())

    output = valid_customers.copy().reset_index(drop=True)
    output["Churn Probability"] = np.asarray(probabilities, dtype=float)
    output["Predicted Churn"] = np.where(
        output["Churn Probability"] >= threshold, "Likely to Churn", "Likely to Stay"
    )
    output["Decision Threshold"] = threshold
    output["Selected Model"] = str(metadata.get("model", metadata.get("selected_model", "Unknown")))
    output = segment_customers(
        output, medium_boundary=medium_boundary, high_boundary=high_boundary
    )
    return output
