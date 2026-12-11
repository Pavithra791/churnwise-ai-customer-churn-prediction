
import numpy as np
import pandas as pd
import pytest

from sklearn.preprocessing import StandardScaler

from churn_prediction.predict import predict_customer_churn


# --------------------------------------------------
# Mock models
# --------------------------------------------------

class DummyKerasModel:
    """Simulates a TensorFlow/Keras binary classifier."""

    def predict(self, values, verbose=0):
        return np.array([[0.8]])


class DummySklearnModel:
    """Simulates a scikit-learn model with high churn probability."""

    classes_ = np.array([0, 1])

    def predict_proba(self, values):
        return np.array([[0.2, 0.8]])


class LowChurnProbabilityModel:
    """Simulates a scikit-learn model with low churn probability."""

    classes_ = np.array([0, 1])

    def predict_proba(self, values):
        return np.array([[0.8, 0.2]])


class ReversedClassModel:
    """Tests probability selection with reversed class order."""

    classes_ = np.array([1, 0])

    def predict_proba(self, values):
        return np.array([[0.8, 0.2]])


class InvalidProbabilityModel:
    """Returns a non-finite probability."""

    classes_ = np.array([0, 1])

    def predict_proba(self, values):
        return np.array([[0.2, np.nan]])


class InvalidShapeModel:
    """Returns an incorrectly shaped probability array."""

    classes_ = np.array([0, 1])

    def predict_proba(self, values):
        return np.array([0.2, 0.8])


class InvalidKerasModel:
    """Returns a probability outside the valid range."""

    def predict(self, values, verbose=0):
        return np.array([[1.5]])


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def customer_frame():
    return pd.DataFrame({"tenure": [12.0]})


@pytest.fixture
def fitted_preprocessor(customer_frame):
    return StandardScaler().fit(customer_frame)


# --------------------------------------------------
# Successful prediction tests
# --------------------------------------------------

def test_predict_supports_keras_model(
    customer_frame, fitted_preprocessor
):
    result = predict_customer_churn(
        customer_frame,
        preprocessor=fitted_preprocessor,
        model=DummyKerasModel(),
        threshold=0.5,
    )

    assert result["Prediction"] == "Likely to Churn"
    assert result["Churn Probability"] == 80.0
    assert result["Threshold Used"] == 0.5


def test_predict_supports_sklearn_model(
    customer_frame, fitted_preprocessor
):
    result = predict_customer_churn(
        customer_frame,
        preprocessor=fitted_preprocessor,
        model=DummySklearnModel(),
        threshold=0.5,
    )

    assert result["Prediction"] == "Likely to Churn"
    assert result["Churn Probability"] == 80.0
    assert result["Threshold Used"] == 0.5


def test_predict_identifies_positive_class_when_class_order_is_reversed(
    customer_frame, fitted_preprocessor
):
    result = predict_customer_churn(
        customer_frame,
        preprocessor=fitted_preprocessor,
        model=ReversedClassModel(),
        threshold=0.5,
    )

    assert result["Churn Probability"] == 80.0
    assert result["Prediction"] == "Likely to Churn"


def test_predict_returns_stay_when_probability_is_below_threshold(
    customer_frame, fitted_preprocessor
):
    result = predict_customer_churn(
        customer_frame,
        preprocessor=fitted_preprocessor,
        model=LowChurnProbabilityModel(),
        threshold=0.5,
    )

    assert result["Prediction"] == "Likely to Stay"
    assert result["Churn Probability"] == 20.0
    assert result["Threshold Used"] == 0.5


# --------------------------------------------------
# Input validation tests
# --------------------------------------------------

def test_predict_rejects_empty_input():
    with pytest.raises(ValueError, match="non-empty"):
        predict_customer_churn(
            pd.DataFrame(),
            preprocessor=None,
            model=None,
            threshold=0.5,
        )


def test_predict_rejects_non_dataframe_input():
    with pytest.raises(ValueError, match="non-empty"):
        predict_customer_churn(
            {"tenure": 12.0},
            preprocessor=None,
            model=None,
            threshold=0.5,
        )


def test_predict_rejects_missing_columns(
    fitted_preprocessor,
):
    frame = pd.DataFrame({"age": [30]})

    with pytest.raises(ValueError, match="Missing required"):
        predict_customer_churn(
            frame,
            preprocessor=fitted_preprocessor,
            model=DummyKerasModel(),
            threshold=0.5,
        )


def test_predict_rejects_unexpected_columns(
    fitted_preprocessor,
):
    frame = pd.DataFrame({
        "tenure": [12.0],
        "unexpected": [1],
    })

    with pytest.raises(ValueError, match="Unexpected feature"):
        predict_customer_churn(
            frame,
            preprocessor=fitted_preprocessor,
            model=DummyKerasModel(),
            threshold=0.5,
        )


# --------------------------------------------------
# Threshold validation tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "threshold",
    [0, 1, -0.1, 1.1, np.nan],
)
def test_predict_rejects_invalid_threshold(
    customer_frame,
    fitted_preprocessor,
    threshold,
):
    with pytest.raises(ValueError, match="threshold must be"):
        predict_customer_churn(
            customer_frame,
            preprocessor=fitted_preprocessor,
            model=DummyKerasModel(),
            threshold=threshold,
        )


# --------------------------------------------------
# Model output validation tests
# --------------------------------------------------

def test_predict_rejects_non_finite_probability(
    customer_frame, fitted_preprocessor
):
    with pytest.raises(ValueError, match="invalid probability"):
        predict_customer_churn(
            customer_frame,
            preprocessor=fitted_preprocessor,
            model=InvalidProbabilityModel(),
            threshold=0.5,
        )


def test_predict_rejects_probability_outside_valid_range(
    customer_frame, fitted_preprocessor
):
    with pytest.raises(ValueError, match="invalid probability"):
        predict_customer_churn(
            customer_frame,
            preprocessor=fitted_preprocessor,
            model=InvalidKerasModel(),
            threshold=0.5,
        )


def test_predict_rejects_malformed_probability_array(
    customer_frame, fitted_preprocessor
):
    with pytest.raises(ValueError, match="invalid probability array"):
        predict_customer_churn(
            customer_frame,
            preprocessor=fitted_preprocessor,
            model=InvalidShapeModel(),
            threshold=0.5,
        )


def test_predict_batch_validates_inputs_columns_and_threshold(customer_frame, fitted_preprocessor):
    from churn_prediction.predict import predict_customer_churn_batch

    with pytest.raises(ValueError, match="non-empty"):
        predict_customer_churn_batch(pd.DataFrame(), preprocessor=fitted_preprocessor, model=DummySklearnModel(), threshold=0.5)

    with pytest.raises(ValueError, match="Missing required"):
        predict_customer_churn_batch(pd.DataFrame({"other": [1.0]}), preprocessor=fitted_preprocessor, model=DummySklearnModel(), threshold=0.5)

    with pytest.raises(ValueError, match="Unexpected feature"):
        predict_customer_churn_batch(pd.DataFrame({"tenure": [12.0], "extra": [1.0]}), preprocessor=fitted_preprocessor, model=DummySklearnModel(), threshold=0.5)

    with pytest.raises(ValueError, match="threshold must be"):
        predict_customer_churn_batch(customer_frame, preprocessor=fitted_preprocessor, model=DummySklearnModel(), threshold=1.0)
