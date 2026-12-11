import pandas as pd
import pytest

from churn_prediction.segmentation import classify_risk, segment_customers, segment_summary, validate_risk_boundaries

@pytest.mark.parametrize(("probability", "expected"), [
    (0.0, "Low Risk"), (0.29, "Low Risk"), (0.30, "Medium Risk"),
    (0.33, "Medium Risk"), (0.69, "Medium Risk"), (0.70, "High Risk"), (1.0, "High Risk"),
])
def test_default_risk_boundaries(probability, expected):
    assert classify_risk(probability) == expected


def test_custom_boundaries_and_every_row_gets_one_segment():
    result = segment_customers(pd.DataFrame({"Churn Probability": [0.1, 0.5, 0.9]}), medium_boundary=0.2, high_boundary=0.8)
    assert result["Risk Category"].tolist() == ["Low Risk", "Medium Risk", "High Risk"]
    assert segment_summary(result)["Customer Count"].sum() == 3


@pytest.mark.parametrize(("medium", "high"), [(0.7, 0.3), (-0.1, 0.5), (0.1, 1.1), (float("nan"), 0.8)])
def test_invalid_boundaries(medium, high):
    with pytest.raises(ValueError):
        validate_risk_boundaries(medium, high)


def test_invalid_probabilities_rejected():
    with pytest.raises(ValueError):
        classify_risk(float("nan"))
