"""Validated inference helpers."""

import numpy as np
import pandas as pd


def predict_customer_churn_batch(
    customer_data: pd.DataFrame,
    *,
    preprocessor,
    model,
    threshold: float,
) -> np.ndarray:
    """Return raw class-1 probabilities for multiple rows using fitted artifacts."""
    if not isinstance(customer_data, pd.DataFrame) or customer_data.empty:
        raise ValueError("customer_data must be a non-empty pandas DataFrame.")
    expected = list(getattr(preprocessor, "feature_names_in_", []))
    if expected:
        missing = [column for column in expected if column not in customer_data.columns]
        extra = [column for column in customer_data.columns if column not in expected]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")
        if extra:
            raise ValueError(f"Unexpected feature columns: {extra}")
        customer_data = customer_data.loc[:, expected]
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("threshold must be a finite value between 0 and 1.")
    transformed = preprocessor.transform(customer_data)
    predict_proba = getattr(model, "predict_proba", None)
    if callable(predict_proba):
        probabilities = np.asarray(predict_proba(transformed), dtype=float)
        classes = getattr(model, "classes_", None)
        if classes is not None:
            positive_indices = np.flatnonzero(np.asarray(classes) == 1)
            if len(positive_indices) != 1:
                raise ValueError("Could not identify the positive class (1).")
            positive_index = int(positive_indices[0])
        else:
            positive_index = 1
        if probabilities.ndim != 2 or probabilities.shape[0] != len(customer_data) or positive_index >= probabilities.shape[1]:
            raise ValueError("Model returned an invalid probability array.")
        result = probabilities[:, positive_index]
    else:
        raw = model.predict(transformed.astype("float32"), verbose=0)
        result = np.asarray(raw, dtype=float).reshape(-1)
    if result.shape != (len(customer_data),) or not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
        raise ValueError("Model returned invalid churn probabilities.")
    return result


def predict_customer_churn(
    customer_data: pd.DataFrame,
    *,
    preprocessor,
    model,
    threshold: float,
):
    if not isinstance(customer_data, pd.DataFrame) or customer_data.empty:
        raise ValueError(
            "customer_data must be a non-empty pandas DataFrame."
        )

    expected = list(
        getattr(preprocessor, "feature_names_in_", [])
    )

    if expected:
        missing = [
            column for column in expected
            if column not in customer_data.columns
        ]
        extra = [
            column for column in customer_data.columns
            if column not in expected
        ]

        if missing:
            raise ValueError(
                f"Missing required feature columns: {missing}"
            )

        if extra:
            raise ValueError(
                f"Unexpected feature columns: {extra}"
            )

        customer_data = customer_data.loc[:, expected]

    threshold = float(threshold)

    if not 0 < threshold < 1:
        raise ValueError(
            "threshold must be between 0 and 1."
        )

    transformed = preprocessor.transform(
        customer_data
    )

    predict_proba = getattr(model, "predict_proba", None)

    if callable(predict_proba):
        probabilities = np.asarray(
            predict_proba(transformed)
        )

        if probabilities.ndim != 2 or probabilities.shape[0] < 1:
            raise ValueError(
                "Model returned an invalid probability array."
            )

        classes = getattr(model, "classes_", None)

        if classes is not None:
            positive_indices = np.flatnonzero(
                np.asarray(classes) == 1
            )

            if len(positive_indices) != 1:
                raise ValueError(
                    "Could not identify the positive class (1)."
                )

            positive_index = int(positive_indices[0])
        else:
            positive_index = 1

        if positive_index >= probabilities.shape[1]:
            raise ValueError(
                "Model probability output does not contain class 1."
            )

        probability = float(
            probabilities[0, positive_index]
        )

    else:
        raw = model.predict(
            transformed.astype("float32"),
            verbose=0,
        )
        probability = float(
            np.asarray(raw).reshape(-1)[0]
        )

    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError(
            "Model returned an invalid probability."
        )

    is_churn = probability >= threshold

    return {
        "Churn Probability": round(probability * 100, 2),
        "Prediction": (
            "Likely to Churn"
            if is_churn
            else "Likely to Stay"
        ),
        "Threshold Used": threshold,
    }