import json
from pathlib import Path
import numpy as np
import pytest

from app.streamlit_app import (
    FEATURE_SECTIONS,
    load_evaluation_summary,
    load_runtime_artifacts,
    render_prediction_result_html,
    validate_and_predict,
)


class IdentityPreprocessor:
    def transform(self, frame):
        return np.array([[12.0, 1.0]])


class ChurnModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, values):
        return np.array([[0.25, 0.75]])


class StayModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, values):
        return np.array([[0.85, 0.15]])


def test_validate_and_predict_churn_and_stay_formatting():
    schema = {
        "tenure": {"kind": "numeric"},
        "Contract": {"kind": "categorical", "choices": ["Month-to-month", "One year"]},
    }
    metadata = {"threshold": 0.33, "model_type": "sklearn", "model": "Gradient Boosting"}

    churn_res = validate_and_predict(
        {"tenure": 12, "Contract": "Month-to-month"},
        ChurnModel(),
        IdentityPreprocessor(),
        metadata,
        schema,
    )
    assert churn_res["prediction"] == "Likely to Churn"
    assert churn_res["is_churn"] is True
    assert churn_res["probability_pct"] == "75.0%"
    assert churn_res["threshold_str"] == "0.33"
    assert churn_res["selected_model"] == "Gradient Boosting"

    stay_res = validate_and_predict(
        {"tenure": 12, "Contract": "One year"},
        StayModel(),
        IdentityPreprocessor(),
        metadata,
        schema,
    )
    assert stay_res["prediction"] == "Likely to Stay"
    assert stay_res["is_churn"] is False
    assert stay_res["probability_pct"] == "15.0%"


def test_validate_and_predict_rejects_invalid_inputs():
    schema = {
        "tenure": {"kind": "numeric"},
        "Contract": {"kind": "categorical", "choices": ["Month-to-month", "One year"]},
    }
    metadata = {"threshold": 0.33, "model_type": "sklearn", "model": "Gradient Boosting"}

    with pytest.raises(ValueError, match="A value is required"):
        validate_and_predict(
            {"tenure": None, "Contract": "Month-to-month"},
            ChurnModel(),
            IdentityPreprocessor(),
            metadata,
            schema,
        )

    with pytest.raises(ValueError, match="must be numeric"):
        validate_and_predict(
            {"tenure": "abc", "Contract": "Month-to-month"},
            ChurnModel(),
            IdentityPreprocessor(),
            metadata,
            schema,
        )

    with pytest.raises(ValueError, match="0 or greater"):
        validate_and_predict(
            {"tenure": -1, "Contract": "Month-to-month"},
            ChurnModel(),
            IdentityPreprocessor(),
            metadata,
            schema,
        )

    with pytest.raises(ValueError, match="must be one of"):
        validate_and_predict(
            {"tenure": 10, "Contract": "Weekly"},
            ChurnModel(),
            IdentityPreprocessor(),
            metadata,
            schema,
        )


def test_render_prediction_result_html_states():
    churn_html = render_prediction_result_html({
        "prediction": "Likely to Churn",
        "is_churn": True,
        "probability": 0.75,
        "probability_pct": "75.0%",
        "threshold": 0.33,
        "threshold_str": "0.33",
        "selected_model": "Gradient Boosting",
    })
    assert "cw-result-churn" in churn_html
    assert "High Churn Risk" in churn_html
    assert "75.0%" in churn_html

    stay_html = render_prediction_result_html({
        "prediction": "Likely to Stay",
        "is_churn": False,
        "probability": 0.15,
        "probability_pct": "15.0%",
        "threshold": 0.33,
        "threshold_str": "0.33",
        "selected_model": "Gradient Boosting",
    })
    assert "cw-result-stay" in stay_html
    assert "Low Churn Risk" in stay_html


def test_load_runtime_artifacts_missing_schema_and_metadata(tmp_path):
    with pytest.raises(FileNotFoundError, match="input_schema.json"):
        load_runtime_artifacts(tmp_path)

    (tmp_path / "input_schema.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Required model artifacts are missing"):
        load_runtime_artifacts(tmp_path)


def test_feature_sections_cover_all_19_input_schema_fields():
    schema_path = Path("models/input_schema.json")
    if not schema_path.is_file():
        pytest.skip("Local trained input_schema.json not present.")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    section_fields = [col for _, _, cols in FEATURE_SECTIONS for col in cols]
    assert len(schema) == 19
    assert set(section_fields) == set(schema.keys())


def test_real_saved_model_churn_and_stay_predictions():
    model_dir = Path("models")
    if not (model_dir / "metadata.json").is_file():
        pytest.skip("Local trained models not present.")
    model, preprocessor, metadata, schema = load_runtime_artifacts(model_dir)
    base_customer = {k: v["default"] for k, v in schema.items()}

    # High-risk profile: Month-to-month, short tenure, Fiber optic, Electronic check
    churn_customer = {
        **base_customer,
        "Tenure Months": 1.0,
        "Contract": "Month-to-month",
        "Internet Service": "Fiber optic",
        "Payment Method": "Electronic check",
        "Monthly Charges": 95.0,
        "Total Charges": 95.0,
    }
    churn_result = validate_and_predict(churn_customer, model, preprocessor, metadata, schema)
    assert churn_result["prediction"] == "Likely to Churn"
    assert churn_result["is_churn"] is True

    # Low-risk profile: Two year contract, long tenure, no fiber optic
    stay_customer = {
        **base_customer,
        "Tenure Months": 68.0,
        "Contract": "Two year",
        "Internet Service": "DSL",
        "Online Security": "Yes",
        "Tech Support": "Yes",
        "Payment Method": "Bank transfer (automatic)",
        "Monthly Charges": 55.0,
        "Total Charges": 3740.0,
    }
    stay_result = validate_and_predict(stay_customer, model, preprocessor, metadata, schema)
    assert stay_result["prediction"] == "Likely to Stay"
    assert stay_result["is_churn"] is False


def test_load_evaluation_summary_reads_saved_results():
    if not Path("results/evaluation_report.json").is_file():
        pytest.skip("Local evaluation_report.json not present.")
    report, rows = load_evaluation_summary("results")
    assert report["selected_model"] == "Gradient Boosting"
    assert len(rows) == 3


def test_streamlit_app_end_to_end_navigation_and_form_submission():
    if not Path("models/metadata.json").is_file():
        pytest.skip("Local trained models not present.")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app/streamlit_app.py", default_timeout=20).run()
    assert not at.exception

    at.sidebar.radio[0].set_value("Customer Prediction").run()
    assert not at.exception
    assert len(at.selectbox) == 16
    assert len(at.number_input) == 3

    at.button[0].click().run()
    assert not at.exception

    at.sidebar.radio[0].set_value("Model Performance").run()
    assert not at.exception
    assert len(at.metric) == 6
    assert len(at.dataframe) == 1

    at.sidebar.radio[0].set_value("Bulk Customer Analysis").run()
    assert not at.exception

    at.sidebar.radio[0].set_value("Customer Segmentation").run()
    assert not at.exception

    at.sidebar.radio[0].set_value("About Project").run()
    assert not at.exception
