import pandas as pd
from churn_prediction.preprocessing import split_and_preprocess


def test_split_and_preprocess_fits_and_transforms_consistently():
    n = 100
    frame = pd.DataFrame({
        "Churn Value": [0, 1] * (n // 2),
        "tenure": list(range(n)),
        "Contract": ["Month-to-month", "One year"] * (n // 2),
        "Total Charges": [str(x * 10) for x in range(n)],
        "CustomerID": [f"C{i}" for i in range(n)],
    })
    parts = split_and_preprocess(frame)
    assert len(parts["y_train"]) == 70
    assert len(parts["y_val"]) == 15
    assert len(parts["y_test"]) == 15
    assert parts["X_train_processed"].shape[1] == parts["X_val_processed"].shape[1]
    assert parts["X_train_processed"].dtype.name == "float32"


def test_split_and_preprocess_rejects_empty_features_and_unsupported_dtypes():
    import pytest

    with pytest.raises(ValueError, match="No usable input features"):
        split_and_preprocess(pd.DataFrame({"Churn Value": [0, 1], "CustomerID": ["A", "B"]}))

    n = 20
    bad_df = pd.DataFrame({
        "Churn Value": [0, 1] * (n // 2),
        "signup_date": pd.date_range("2025-01-01", periods=n),
    })
    with pytest.raises(TypeError, match="Unsupported feature data types"):
        split_and_preprocess(bad_df)
