import numpy as np
import pandas as pd
import pytest

from churn_prediction.batch_predict import predict_customer_batch

class IdentityPreprocessor:
    def transform(self, frame):
        return frame.to_numpy(dtype=float)

class FakeModel:
    classes_ = np.array([0, 1])
    def predict_proba(self, values):
        probabilities = np.asarray(values)[:, 0]
        return np.column_stack([1 - probabilities, probabilities])

SCHEMA = {"Signal": {"kind": "numeric", "dtype": "float64"}}


def test_batch_prediction_preserves_order_ids_names_and_threshold():
    customers = pd.DataFrame({"CustomerID": ["C2", "C1"], "CustomerName": ["Bea", "Ari"], "Signal": [0.8, 0.2], "Row Reference": ["ROW-2", "ROW-1"]})
    result = predict_customer_batch(customers, model=FakeModel(), preprocessor=IdentityPreprocessor(), metadata={"threshold": 0.33, "model": "Gradient Boosting"}, schema=SCHEMA, batch_size=1)
    assert result["CustomerID"].tolist() == ["C2", "C1"]
    assert result["CustomerName"].tolist() == ["Bea", "Ari"]
    assert result["Churn Probability"].tolist() == [0.8, 0.2]
    assert result["Predicted Churn"].tolist() == ["Likely to Churn", "Likely to Stay"]
    assert result["Decision Threshold"].tolist() == [0.33, 0.33]
    assert result["Risk Category"].tolist() == ["High Risk", "Low Risk"]


def test_batch_prediction_empty_input_and_missing_feature():
    empty = predict_customer_batch(pd.DataFrame(), model=FakeModel(), preprocessor=IdentityPreprocessor(), metadata={"threshold": 0.33}, schema=SCHEMA)
    assert empty.empty
    with pytest.raises(ValueError, match="Missing required"):
        predict_customer_batch(pd.DataFrame({"Other": [1]}), model=FakeModel(), preprocessor=IdentityPreprocessor(), metadata={"threshold": 0.33}, schema=SCHEMA)


def test_batch_prediction_rejects_invalid_probability():
    class BadModel(FakeModel):
        def predict_proba(self, values):
            return np.tile([0.1, 1.2], (len(values), 1))
    with pytest.raises(ValueError, match="invalid churn probabilities"):
        predict_customer_batch(pd.DataFrame({"Signal": [0.5]}), model=BadModel(), preprocessor=IdentityPreprocessor(), metadata={"threshold": 0.33}, schema=SCHEMA)


def test_batch_prediction_supports_ann_probability_output():
    class FakeANN:
        def predict(self, values, verbose=0):
            return np.asarray(values)[:, :1]
    customers = pd.DataFrame({"Signal": [0.25, 0.75]})
    result = predict_customer_batch(customers, model=FakeANN(), preprocessor=IdentityPreprocessor(), metadata={"threshold": 0.33, "model": "Artificial Neural Network"}, schema=SCHEMA, batch_size=2)
    assert result["Churn Probability"].tolist() == [0.25, 0.75]
    assert result["Predicted Churn"].tolist() == ["Likely to Stay", "Likely to Churn"]


def test_batch_prediction_rejects_invalid_saved_threshold():
    with pytest.raises(ValueError, match="threshold"):
        predict_customer_batch(pd.DataFrame({"Signal": [0.5]}), model=FakeModel(), preprocessor=IdentityPreprocessor(), metadata={"threshold": 1.0}, schema=SCHEMA)
