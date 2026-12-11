"""ChurnWise AI — Streamlit Customer Intelligence Dashboard."""
import csv
import html
import hashlib
import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd
import streamlit as st

from churn_prediction.artifacts import load_artifacts
from churn_prediction.predict import predict_customer_churn
from churn_prediction.upload import (
    DEFAULT_MAX_ROWS, DEFAULT_MAX_UPLOAD_MB, DatasetUploadError,
    read_uploaded_dataset, validate_customer_dataset,
)
from churn_prediction.batch_predict import predict_customer_batch
from churn_prediction.segmentation import segment_summary, validate_risk_boundaries
from churn_prediction.reporting import (
    build_summary_report, csv_bytes, excel_bytes, excel_workbook_bytes, filtered_segment,
)

MODEL_DIR = Path(os.environ.get("CHURN_MODEL_DIR", PROJECT_ROOT / "models")).expanduser()
RESULTS_DIR = Path(os.environ.get("CHURN_RESULTS_DIR", PROJECT_ROOT / "results")).expanduser()

FEATURE_SECTIONS = [
    (
        "Personal Information",
        "Customer demographic profile",
        ["Gender", "Senior Citizen", "Partner", "Dependents"],
    ),
    (
        "Account Information",
        "Tenure, contract terms, and billing preferences",
        ["Tenure Months", "Contract", "Paperless Billing", "Payment Method"],
    ),
    (
        "Services",
        "Active phone, internet, security, and streaming subscriptions",
        [
            "Phone Service",
            "Multiple Lines",
            "Internet Service",
            "Online Security",
            "Online Backup",
            "Device Protection",
            "Tech Support",
            "Streaming TV",
            "Streaming Movies",
        ],
    ),
    (
        "Billing Information",
        "Current monthly and cumulative charges",
        ["Monthly Charges", "Total Charges"],
    ),
]

FIELD_HINTS = {
    "Tenure Months": "Total months the customer has stayed with the company",
    "Monthly Charges": "Current monthly recurring bill amount ($)",
    "Total Charges": "Cumulative amount billed to the customer ($)",
}

CUSTOM_CSS = """
<style>
:root {
    --cw-bg: #0b1120;
    --cw-surface: #111827;
    --cw-surface-alt: #172033;
    --cw-border: rgba(148, 163, 184, 0.18);
    --cw-text: #f1f5f9;
    --cw-muted: #94a3b8;
    --cw-indigo: #6366f1;
    --cw-blue: #3b82f6;
    --cw-green: #10b981;
    --cw-red: #ef4444;
}

.stApp {
    background-color: var(--cw-bg);
    color: var(--cw-text);
}

section[data-testid="stSidebar"] {
    background-color: var(--cw-surface);
    border-right: 1px solid var(--cw-border);
}

.cw-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 4px 16px 4px;
    border-bottom: 1px solid var(--cw-border);
    margin-bottom: 14px;
}

.cw-brand-icon {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: linear-gradient(135deg, #3b82f6, #6366f1);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #ffffff;
    font-weight: 700;
    font-size: 15px;
    flex-shrink: 0;
}

.cw-brand-name {
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.04em;
    color: var(--cw-text);
}

.cw-brand-sub {
    font-size: 12px;
    color: var(--cw-muted);
}

.cw-header {
    background: var(--cw-surface);
    border: 1px solid var(--cw-border);
    border-radius: 16px;
    padding: 20px 24px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    margin-bottom: 18px;
}

.cw-header h1 {
    margin: 0;
    font-size: 26px;
    font-weight: 700;
    color: var(--cw-text);
}

.cw-header p {
    margin: 4px 0 0 0;
    font-size: 14px;
    color: var(--cw-muted);
}

.cw-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
}

.cw-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 13px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 500;
    background: var(--cw-surface-alt);
    border: 1px solid var(--cw-border);
    color: var(--cw-text);
}

.cw-dot-ok {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--cw-green);
    display: inline-block;
}

.cw-dot-err {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--cw-red);
    display: inline-block;
}

.cw-card {
    background: var(--cw-surface);
    border: 1px solid var(--cw-border);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 14px;
}

.cw-kpi-label {
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--cw-muted);
    margin-bottom: 6px;
}

.cw-kpi-value {
    font-size: 22px;
    font-weight: 700;
    color: var(--cw-text);
}

.cw-kpi-sub {
    font-size: 12px;
    color: #a5b4fc;
    margin-top: 6px;
}

.cw-result-card {
    background: var(--cw-surface);
    border: 1px solid var(--cw-border);
    border-radius: 16px;
    padding: 22px;
    margin-top: 8px;
}

.cw-result-churn {
    border-color: rgba(239, 68, 68, 0.55);
    background: linear-gradient(180deg, rgba(239, 68, 68, 0.10), var(--cw-surface) 60%);
}

.cw-result-stay {
    border-color: rgba(16, 185, 129, 0.55);
    background: linear-gradient(180deg, rgba(16, 185, 129, 0.10), var(--cw-surface) 60%);
}

.cw-status-badge {
    display: inline-flex;
    align-items: center;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 600;
}

.cw-badge-churn {
    background: rgba(239, 68, 68, 0.18);
    color: #fca5a5;
    border: 1px solid rgba(239, 68, 68, 0.45);
}

.cw-badge-stay {
    background: rgba(16, 185, 129, 0.18);
    color: #6ee7b7;
    border: 1px solid rgba(16, 185, 129, 0.45);
}

.cw-prob-readout {
    font-size: 36px;
    font-weight: 700;
    color: var(--cw-text);
    margin: 12px 0 4px 0;
}

.cw-gauge-track {
    position: relative;
    width: 100%;
    height: 12px;
    background: #1e293b;
    border-radius: 999px;
    margin: 12px 0 18px 0;
}

.cw-gauge-fill {
    height: 100%;
    border-radius: 999px;
}

.cw-gauge-marker {
    position: absolute;
    top: -4px;
    width: 2px;
    height: 20px;
    background: #f8fafc;
}

.cw-meta-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
}

.cw-meta-item {
    background: var(--cw-surface-alt);
    border: 1px solid var(--cw-border);
    border-radius: 10px;
    padding: 10px 12px;
}

.cw-meta-key {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--cw-muted);
}

.cw-meta-val {
    font-size: 14px;
    font-weight: 600;
    color: var(--cw-text);
    margin-top: 3px;
}

@media (max-width: 768px) {
    .cw-meta-grid {
        grid-template-columns: 1fr;
    }
    .cw-header h1 {
        font-size: 21px;
    }
}
</style>
"""


def load_runtime_artifacts(model_dir=MODEL_DIR):
    """Load trained model, preprocessor, metadata, and input schema."""
    folder = Path(model_dir)
    schema_path = folder / "input_schema.json"
    if not schema_path.is_file():
        raise FileNotFoundError(
            f"Missing input_schema.json in {folder}. Train the project first; see README.md."
        )
    model, preprocessor, metadata = load_artifacts(folder)
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    return model, preprocessor, metadata, schema


def load_evaluation_summary(results_dir=RESULTS_DIR):
    """Load saved evaluation report and validation model comparison if present."""
    folder = Path(results_dir)
    report_path = folder / "evaluation_report.json"
    comparison_path = folder / "validation_model_comparison.csv"
    report = {}
    comparison_rows = []
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
    if comparison_path.is_file():
        with comparison_path.open("r", encoding="utf-8", newline="") as handle:
            comparison_rows = list(csv.DictReader(handle))
    return report, comparison_rows


def validate_and_predict(values, model, preprocessor, metadata, schema):
    """Validate customer inputs against schema and run predict_customer_churn."""
    if not isinstance(values, dict):
        raise ValueError("Customer inputs must be provided as a dictionary.")
    row = {}
    for column, spec in schema.items():
        value = values.get(column)
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"A value is required for '{column}'.")
        if spec["kind"] == "numeric":
            try:
                numeric_value = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"'{column}' must be numeric.") from exc
            if not np.isfinite(numeric_value):
                raise ValueError(f"'{column}' must be a finite number.")
            if numeric_value < 0:
                raise ValueError(f"'{column}' must be 0 or greater.")
            row[column] = numeric_value
        else:
            choices = spec.get("choices") or []
            if choices and value not in choices:
                raise ValueError(f"'{column}' must be one of: {', '.join(choices)}.")
            row[column] = value

    customer_df = pd.DataFrame([row], columns=list(schema))
    threshold = float(metadata["threshold"])
    prediction = predict_customer_churn(
        customer_df,
        preprocessor=preprocessor,
        model=model,
        threshold=threshold,
    )
    probability = float(prediction["Churn Probability"]) / 100.0
    is_churn = prediction["Prediction"] == "Likely to Churn"
    return {
        "prediction": "Likely to Churn" if is_churn else "Likely to Stay",
        "is_churn": is_churn,
        "probability": probability,
        "probability_pct": f"{probability:.1%}",
        "threshold": threshold,
        "threshold_str": f"{threshold:.2f}",
        "selected_model": str(metadata.get("model", metadata.get("selected_model", "Unknown"))),
    }


def render_prediction_result_html(result: dict) -> str:
    """Render styled HTML for a completed prediction result."""
    is_churn = bool(result["is_churn"])
    prob_pct = float(result["probability"]) * 100.0
    threshold_pct = float(result["threshold"]) * 100.0
    card_cls = "cw-result-churn" if is_churn else "cw-result-stay"
    badge_cls = "cw-badge-churn" if is_churn else "cw-badge-stay"
    bar_color = "#ef4444" if is_churn else "#10b981"
    if prob_pct >= 65.0:
        risk_label = "High Churn Risk"
    elif is_churn:
        risk_label = "Elevated Churn Risk"
    else:
        risk_label = "Low Churn Risk"

    return f"""
    <div class="cw-result-card {card_cls}">
        <span class="cw-status-badge {badge_cls}">{html.escape(result['prediction'])}</span>
        <div class="cw-prob-readout">{html.escape(result['probability_pct'])}</div>
        <div style="font-size:13px; color:#94a3b8;">Estimated Churn Probability</div>
        <div class="cw-gauge-track" title="White marker indicates decision threshold ({html.escape(result['threshold_str'])})">
            <div class="cw-gauge-fill" style="width:{min(max(prob_pct, 0.0), 100.0):.1f}%; background:{bar_color};"></div>
            <div class="cw-gauge-marker" style="left:{min(max(threshold_pct, 0.0), 100.0):.1f}%;"></div>
        </div>
        <div class="cw-meta-grid">
            <div class="cw-meta-item">
                <div class="cw-meta-key">Risk Indicator</div>
                <div class="cw-meta-val">{risk_label}</div>
            </div>
            <div class="cw-meta-item">
                <div class="cw-meta-key">Decision Threshold</div>
                <div class="cw-meta-val">{html.escape(result['threshold_str'])}</div>
            </div>
            <div class="cw-meta-item">
                <div class="cw-meta-key">Selected Model</div>
                <div class="cw-meta-val">{html.escape(result['selected_model'])}</div>
            </div>
        </div>
    </div>
    """


@st.cache_resource(show_spinner=False)
def _cached_runtime(model_dir_str: str):
    return load_runtime_artifacts(Path(model_dir_str))


def _render_header(metadata: dict, startup_error: str | None) -> None:
    model_name = html.escape(str(metadata.get("model", metadata.get("selected_model", "Not loaded"))))
    if startup_error:
        status_pill = '<span class="cw-pill"><span class="cw-dot-err"></span>Artifacts Missing</span>'
    else:
        status_pill = '<span class="cw-pill"><span class="cw-dot-ok"></span>Model Ready</span>'
    st.markdown(
        f"""
        <div class="cw-header">
            <div>
                <h1>Customer Intelligence Dashboard</h1>
                <p>Predict customer churn and understand customer risk using machine learning.</p>
            </div>
            <div class="cw-badges">
                {status_pill}
                <span class="cw-pill">Model: <strong>{model_name}</strong></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_metric_cards(metadata: dict, report: dict) -> None:
    selected_model = str(metadata.get("model", report.get("selected_model", "Gradient Boosting")))
    threshold = metadata.get("threshold", report.get("validation_best_f1_threshold"))
    threshold_str = f"{float(threshold):.2f}" if threshold is not None else "N/A"
    test_metrics = report.get("test_metrics", {})
    accuracy = test_metrics.get("Accuracy")
    roc_auc = test_metrics.get("ROC-AUC")
    acc_str = f"{float(accuracy) * 100:.2f}%" if accuracy is not None else "N/A"
    roc_str = f"{float(roc_auc) * 100:.2f}%" if roc_auc is not None else "N/A"

    cards = [
        ("Selected Model", selected_model, "Validation PR-AUC winner"),
        ("Test Accuracy", acc_str, "Final held-out test result"),
        ("Test ROC-AUC", roc_str, "Final held-out test result"),
        ("Decision Threshold", threshold_str, "Validation F1-tuned cutoff"),
    ]
    cols = st.columns(4)
    for col, (label, value, sub) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="cw-card">
                    <div class="cw-kpi-label">{html.escape(label)}</div>
                    <div class="cw-kpi-value">{html.escape(value)}</div>
                    <div class="cw-kpi-sub">{html.escape(sub)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.caption(
        "Metrics above represent offline final test evaluation results (held-out test split, n = 1,057) — not live business KPIs."
    )


def _render_prediction_page(model, preprocessor, metadata: dict, schema: dict, startup_error: str | None) -> None:
    st.subheader("Customer Churn Prediction")
    if startup_error or model is None:
        st.error(startup_error or "Model artifacts are missing. Run training first.")
        return

    with st.form("customer_prediction_form"):
        form_values = {}
        for sec_title, sec_desc, sec_cols in FEATURE_SECTIONS:
            visible_cols = [c for c in sec_cols if c in schema]
            if not visible_cols:
                continue
            st.markdown(f"#### {sec_title}")
            st.caption(sec_desc)
            n_cols = 3 if sec_title == "Services" else 2
            for idx in range(0, len(visible_cols), n_cols):
                row_cols = st.columns(n_cols)
                for col_widget, field_name in zip(row_cols, visible_cols[idx : idx + n_cols]):
                    spec = schema[field_name]
                    hint = FIELD_HINTS.get(field_name)
                    with col_widget:
                        if spec["kind"] == "categorical":
                            choices = spec.get("choices", [])
                            default_val = spec.get("default")
                            default_idx = choices.index(default_val) if default_val in choices else 0
                            form_values[field_name] = st.selectbox(
                                field_name,
                                options=choices,
                                index=default_idx,
                                help=hint,
                            )
                        else:
                            default_num = float(spec.get("default", 0.0))
                            form_values[field_name] = st.number_input(
                                field_name,
                                min_value=0.0,
                                value=default_num,
                                step=1.0 if spec.get("dtype") == "int64" else 0.5,
                                help=hint,
                            )
            st.divider()

        submitted = st.form_submit_button("Predict Churn", type="primary", use_container_width=True)

    if submitted:
        try:
            with st.spinner("Running validated inference..."):
                result = validate_and_predict(form_values, model, preprocessor, metadata, schema)
            st.markdown(render_prediction_result_html(result), unsafe_allow_html=True)
            st.progress(min(max(result["probability"], 0.0), 1.0))
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


def _render_model_performance_page(metadata: dict, schema: dict, report: dict, comparison_rows: list[dict]) -> None:
    st.subheader("Model Performance & Selection")
    st.info(
        "Gradient Boosting was selected objectively after validation-based comparison with the Artificial Neural Network (ANN) "
        "and Logistic Regression using Validation PR-AUC (64.59% vs 63.23% for ANN). "
        "Note that ANN's 75.00% is validation accuracy, not final test accuracy."
    )

    test_metrics = report.get("test_metrics", {})
    if test_metrics:
        st.markdown("#### Final Held-Out Test Metrics (Gradient Boosting, tuned threshold = 0.33)")
        metric_cols = st.columns(3)
        ordered_metrics = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"]
        for i, name in enumerate(ordered_metrics):
            if name in test_metrics:
                with metric_cols[i % 3]:
                    st.metric(name, f"{float(test_metrics[name]) * 100:.2f}%")
    else:
        st.warning("Evaluation report (`results/evaluation_report.json`) not found. Run training to generate it.")

    st.markdown("#### Validation Model Comparison (Validation Split, default threshold = 0.50)")
    if comparison_rows:
        df_val = pd.DataFrame(comparison_rows)
        for col in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"]:
            if col in df_val.columns:
                df_val[col] = df_val[col].astype(float).map(lambda v: f"{v * 100:.2f}%")
        st.dataframe(df_val, use_container_width=True, hide_index=True)
    else:
        st.warning("Validation comparison CSV (`results/validation_model_comparison.csv`) not found.")

    st.markdown("#### Saved Evaluation Plots")
    plot_specs = [
        ("ROC Curve", RESULTS_DIR / "roc_curve.png"),
        ("Precision-Recall Curve", RESULTS_DIR / "precision_recall_curve.png"),
        ("Confusion Matrix", RESULTS_DIR / "confusion_matrix.png"),
    ]
    available_plots = [(title, path) for title, path in plot_specs if path.is_file()]
    if available_plots:
        plot_cols = st.columns(len(available_plots))
        for col_widget, (title, path) in zip(plot_cols, available_plots):
            with col_widget:
                st.image(str(path), caption=title, use_container_width=True)
    else:
        st.caption("No saved evaluation plots found in `results/`. Run training to generate plots.")

    with st.expander("Model Artifact Metadata"):
        st.json({
            "selected_model": metadata.get("model", report.get("selected_model")),
            "model_type": metadata.get("model_type", report.get("selected_model_type")),
            "input_feature_count": len(schema) if schema else len(metadata.get("input_features", [])),
            "decision_threshold": metadata.get("threshold"),
            "random_seed": metadata.get("random_seed"),
        })


def _render_about_page() -> None:
    st.subheader("About ChurnWise AI")
    st.markdown(
        """
        **Customer Churn Prediction Using Deep Learning** is a modular, reproducible ML pipeline built with
        Python, TensorFlow/Keras, scikit-learn, and Streamlit.

        #### Pipeline Architecture
        1. **Dataset Validation (`data_loader.py`):** Validates Excel/CSV/ZIP inputs and binary `Churn Value` labels.
        2. **Leakage-Aware Preprocessing (`preprocessing.py`):** Stratified 70% / 15% / 15% split; median imputation +
           standard scaling for numeric features and most-frequent imputation + one-hot encoding fitted strictly on training data.
        3. **Model Comparison & Selection (`train.py`, `evaluate.py`):** Trains an ANN, Logistic Regression, and Gradient
           Boosting; ranks models on validation PR-AUC and tunes the decision threshold on validation F1.
        4. **Validated Inference (`artifacts.py`, `predict.py`):** Persists the selected model, preprocessor, metadata, and
           input schema for local individual and batch inference.
        5. **Customer Intelligence:** Validates CSV/XLSX uploads, segments predictions by configurable business risk bands,
           and creates in-memory analytics and reports without retraining the model.

        #### Security & Local Configuration
        - Runs locally at `127.0.0.1:8501` by default without public exposure.
        - Serialized `.joblib` artifacts are loaded only from the trusted local `models/` directory.
        - No customer datasets or trained binaries are committed to version control.
        """
    )



def _render_bulk_analytics(model, preprocessor, metadata: dict, schema: dict) -> None:
    """Render the upload, validation, bulk prediction, segmentation and export workflow."""
    st.subheader("Bulk Customer Analysis")
    st.caption("Upload a CSV or Excel customer file. Processing stays in this local Streamlit session; files are not saved by this application.")
    uploaded = st.file_uploader("Upload customer dataset", type=["csv", "xlsx"], key="bulk_customer_upload")
    medium_col, high_col = st.columns(2)
    with medium_col:
        medium_boundary = st.number_input("Medium-risk lower boundary", min_value=0.0, max_value=1.0, value=0.30, step=0.05, format="%.2f", key="bulk_medium_boundary")
    with high_col:
        high_boundary = st.number_input("High-risk lower boundary", min_value=0.0, max_value=1.0, value=0.70, step=0.05, format="%.2f", key="bulk_high_boundary")
    st.caption("Business segmentation boundaries are separate from the saved model decision threshold.")

    if uploaded is None:
        st.info(f"Supported: CSV and XLSX. Maximum file size: {DEFAULT_MAX_UPLOAD_MB} MB. Maximum records: {DEFAULT_MAX_ROWS:,}.")
        return

    if uploaded.size > DEFAULT_MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"File exceeds the {DEFAULT_MAX_UPLOAD_MB} MB upload limit.")
        return
    content = uploaded.getvalue()
    digest = hashlib.sha256(content).hexdigest()
    st.write(f"**File:** {uploaded.name}  ·  **Size:** {len(content) / 1024:.1f} KB  ·  **Format:** {Path(uploaded.name).suffix.lower()}")
    try:
        preview = read_uploaded_dataset(uploaded.name, content)
    except DatasetUploadError as exc:
        st.error(str(exc))
        return
    st.write(f"**Records:** {len(preview):,}  ·  **Columns:** {len(preview.columns):,}")
    identifier_names = {str(c).strip().casefold(): str(c) for c in preview.columns}
    detected_ids = [identifier_names[key] for key in ("customerid", "customername") if key in identifier_names]
    st.write("**Detected identifier fields:** " + (", ".join(detected_ids) if detected_ids else "None — generated row references will be used"))
    st.info("Dataset loaded for preview. Click **Validate and analyze all customers** to validate records and run predictions.")
    st.dataframe(preview.head(10), use_container_width=True, hide_index=True)

    try:
        validate_risk_boundaries(medium_boundary, high_boundary)
    except ValueError as exc:
        st.error(str(exc))
        return
    if st.button("Validate and analyze all customers", type="primary", key="run_bulk_analysis"):
        progress = st.progress(0, text="Validating uploaded records…")
        try:
            validation = validate_customer_dataset(preview, schema)
            valid = validation["valid"]
            invalid = validation["invalid"]
            duplicates = validation["duplicates"]
            progress.progress(25, text="Validation complete. Preparing batch inference…")
            if valid.empty:
                predictions = valid.copy()
            else:
                predictions = predict_customer_batch(
                    valid, model=model, preprocessor=preprocessor, metadata=metadata,
                    schema=schema, medium_boundary=medium_boundary,
                    high_boundary=high_boundary, batch_size=1000,
                )
            progress.progress(85, text="Preparing analytics and downloadable reports…")
            summary = build_summary_report(
                all_customers=predictions, invalid_records=invalid,
                duplicate_records=duplicates, metadata=metadata,
                medium_boundary=medium_boundary, high_boundary=high_boundary,
                total_uploaded=len(preview),
            )
            st.session_state["bulk_analysis_result"] = {
                "digest": digest, "filename": uploaded.name,
                "all": predictions, "invalid": invalid, "duplicates": duplicates,
                "summary": summary, "extra_columns": validation["extra_columns"],
                "missing_columns": validation["missing_columns"],
                "medium_boundary": medium_boundary, "high_boundary": high_boundary,
                "total_uploaded": len(preview),
            }
            progress.progress(100, text="Bulk analysis completed.")
        except Exception:
            progress.empty()
            st.error("Bulk analysis could not be completed. Check the dataset schema and model compatibility; no customer values were written to logs.")
            return

    result = st.session_state.get("bulk_analysis_result")
    if not result or result.get("digest") != digest:
        return
    if (result.get("medium_boundary") != medium_boundary or result.get("high_boundary") != high_boundary):
        st.warning("Risk boundaries changed. Click **Validate and analyze all customers** again to refresh segments and reports with the new boundaries.")
        return
    all_customers = result["all"]
    invalid = result["invalid"]
    duplicates = result["duplicates"]
    summary = result["summary"]
    st.success("Analysis results are ready for this uploaded file.")
    if result["extra_columns"]:
        st.info("Additional columns were preserved in report rows but not sent to the model: " + ", ".join(map(str, result["extra_columns"])))
    if result["missing_columns"]:
        st.error("Required model columns are missing: " + ", ".join(result["missing_columns"]))

    total = result["total_uploaded"]
    analyzed = len(all_customers)
    churn_count = int((all_customers.get("Predicted Churn", pd.Series(dtype=str)) == "Likely to Churn").sum())
    high_count = int((all_customers.get("Risk Category", pd.Series(dtype=str)) == "High Risk").sum())
    average = all_customers["Churn Probability"].mean() if analyzed else 0.0
    metric_cols = st.columns(5)
    metrics = [("Uploaded", total), ("Valid / analyzed", analyzed), ("Invalid", len(invalid)), ("Duplicates", len(duplicates)), ("Likely to churn", churn_count)]
    for col, (label, value) in zip(metric_cols, metrics):
        col.metric(label, f"{value:,}")
    st.metric("Average estimated churn probability", f"{average:.1%}" if analyzed else "N/A")
    st.caption(f"High risk: {high_count:,} · Medium risk: {(all_customers.get('Risk Category', pd.Series(dtype=str)) == 'Medium Risk').sum():,} · Low risk: {(all_customers.get('Risk Category', pd.Series(dtype=str)) == 'Low Risk').sum():,}")

    st.markdown("#### Risk distribution")
    risk_counts = segment_summary(all_customers).set_index("Risk Category")
    if analyzed:
        st.bar_chart(risk_counts["Customer Count"])
        churn_counts = all_customers["Predicted Churn"].value_counts().rename_axis("Prediction").to_frame("Customers")
        st.markdown("#### Predicted churn versus stay")
        st.bar_chart(churn_counts)
        if "Contract" in all_customers.columns:
            st.markdown("#### Contract type by risk")
            st.bar_chart(pd.crosstab(all_customers["Contract"], all_customers["Risk Category"]))
        if "Tenure Months" in all_customers.columns:
            st.markdown("#### Tenure distribution by risk")
            tenure_bands = (
                pd.cut(
                    all_customers["Tenure Months"],
                    bins=5,
                    duplicates="drop"
                )
                .astype("string")
                .fillna("Unknown")
                .astype(str)
            )
            tenure_risk = pd.crosstab(
                tenure_bands,
                all_customers["Risk Category"]
            )
            tenure_risk.index.name = "Tenure Range"
            st.bar_chart(tenure_risk)
        if "Monthly Charges" in all_customers.columns:
            st.markdown("#### Average monthly charges by risk")
            st.bar_chart(all_customers.groupby("Risk Category")["Monthly Charges"].mean())

    st.markdown("#### Customer records and filters")
    filtered = all_customers.copy()
    f1, f2, f3 = st.columns(3)
    with f1:
        risk_options = ["All"] + [v for v in ["High Risk", "Medium Risk", "Low Risk"] if v in set(filtered.get("Risk Category", []))]
        selected_risk = st.selectbox("Risk category", risk_options)
    with f2:
        prediction_options = ["All"] + sorted(filtered["Predicted Churn"].dropna().unique().tolist()) if "Predicted Churn" in filtered else ["All"]
        selected_prediction = st.selectbox("Predicted status", prediction_options)
    with f3:
        sort_order = st.selectbox("Sort by", ["Highest churn probability", "Lowest churn probability", "Highest tenure", "Highest monthly charges", "Original upload order"])
    f4, f5, f6 = st.columns(3)
    with f4:
        contract_options = ["All"] + sorted(filtered["Contract"].dropna().astype(str).unique().tolist()) if "Contract" in filtered else ["All"]
        selected_contract = st.selectbox("Contract type", contract_options)
    with f5:
        tenure_range = None
        if "Tenure Months" in filtered and not filtered.empty:
            low_tenure, high_tenure = int(filtered["Tenure Months"].min()), int(filtered["Tenure Months"].max())
            if low_tenure == high_tenure:
                tenure_range = (low_tenure, high_tenure)
                st.caption(f"Tenure: {low_tenure} months")
            else:
                tenure_range = st.slider(
                    "Tenure range (months)",
                    low_tenure,
                    high_tenure,
                    (low_tenure, high_tenure)
                )
    with f6:
        charge_range = None
        if "Monthly Charges" in filtered and not filtered.empty:
            low_charge, high_charge = float(filtered["Monthly Charges"].min()), float(filtered["Monthly Charges"].max())
            if low_charge == high_charge:
                charge_range = (low_charge, high_charge)
                st.caption(f"Monthly charges: {low_charge:.2f}")
            else:
                charge_range = st.slider("Monthly charges", low_charge, high_charge, (low_charge, high_charge))
    search = st.text_input("Search customer ID or name")
    if selected_risk != "All" and "Risk Category" in filtered:
        filtered = filtered.loc[filtered["Risk Category"] == selected_risk]
    if selected_prediction != "All" and "Predicted Churn" in filtered:
        filtered = filtered.loc[filtered["Predicted Churn"] == selected_prediction]
    if selected_contract != "All" and "Contract" in filtered:
        filtered = filtered.loc[filtered["Contract"] == selected_contract]
    if tenure_range is not None and "Tenure Months" in filtered:
        filtered = filtered.loc[filtered["Tenure Months"].between(*tenure_range)]
    if charge_range is not None and "Monthly Charges" in filtered:
        filtered = filtered.loc[filtered["Monthly Charges"].between(*charge_range)]
    if search.strip():
        searchable = pd.Series(False, index=filtered.index)
        for column in ("CustomerID", "CustomerName", "Row Reference"):
            if column in filtered:
                searchable |= filtered[column].astype("string").str.contains(search.strip(), case=False, na=False, regex=False)
        filtered = filtered.loc[searchable]
    if sort_order == "Highest churn probability" and "Churn Probability" in filtered:
        filtered = filtered.sort_values("Churn Probability", ascending=False)
    elif sort_order == "Lowest churn probability" and "Churn Probability" in filtered:
        filtered = filtered.sort_values("Churn Probability", ascending=True)
    elif sort_order == "Highest tenure" and "Tenure Months" in filtered:
        filtered = filtered.sort_values("Tenure Months", ascending=False)
    elif sort_order == "Highest monthly charges" and "Monthly Charges" in filtered:
        filtered = filtered.sort_values("Monthly Charges", ascending=False)
    st.dataframe(filtered, use_container_width=True, hide_index=True)

    st.markdown("#### Customer segments")
    for category in ("High Risk", "Medium Risk", "Low Risk"):
        segment = filtered_segment(all_customers, category)
        with st.expander(f"{category} ({len(segment):,})"):
            st.dataframe(segment, use_container_width=True, hide_index=True)
            segment_slug = category.lower().replace(" ", "_")
            c_csv, c_xlsx = st.columns(2)
            c_csv.download_button(f"Download {category} CSV", csv_bytes(segment), file_name=f"{segment_slug}_customers.csv", mime="text/csv", key=f"download_{category}_csv")
            c_xlsx.download_button(f"Download {category} Excel", excel_bytes(segment, sheet_name=category), file_name=f"{segment_slug}_customers.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"download_{category}_xlsx")

    st.markdown("#### Validation issues")
    st.write(f"Invalid records: {len(invalid):,} · Duplicate records excluded: {len(duplicates):,}")
    if not invalid.empty:
        st.dataframe(invalid, use_container_width=True, hide_index=True)
        st.download_button("Download invalid records CSV", csv_bytes(invalid), file_name="invalid_customer_records.csv", mime="text/csv")
    if not duplicates.empty:
        st.dataframe(duplicates, use_container_width=True, hide_index=True)
        st.download_button("Download duplicate records CSV", csv_bytes(duplicates), file_name="duplicate_customer_records.csv", mime="text/csv")

    st.markdown("#### Download reports")
    xlsx = excel_workbook_bytes(summary=summary, all_customers=all_customers, invalid_records=invalid, duplicate_records=duplicates)
    d1, d2, d3 = st.columns(3)
    d1.download_button("Complete Excel workbook", xlsx, file_name="customer_churn_analysis.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    d2.download_button("All customer results CSV", csv_bytes(all_customers), file_name="all_customer_predictions.csv", mime="text/csv")
    d3.download_button("Summary CSV", csv_bytes(summary), file_name="customer_churn_summary.csv", mime="text/csv")


def _render_segmentation_page() -> None:
    st.subheader("Customer Segmentation")
    result = st.session_state.get("bulk_analysis_result")
    if not result:
        st.info("Run a Bulk Customer Analysis first. Segments will appear here for that upload session.")
        return
    frame = result["all"]
    st.caption("Risk groups are business-configurable probability bands, not independently trained model classes.")
    st.dataframe(segment_summary(frame), use_container_width=True, hide_index=True)
    for category in ("High Risk", "Medium Risk", "Low Risk"):
        segment = filtered_segment(frame, category)
        st.markdown(f"#### {category} — {len(segment):,} customers")
        st.dataframe(segment, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="ChurnWise AI — Customer Intelligence Dashboard",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    startup_error = None
    try:
        model, preprocessor, metadata, schema = _cached_runtime(str(MODEL_DIR))
    except Exception as exc:
        model, preprocessor, metadata, schema = None, None, {}, {}
        startup_error = str(exc)

    report, comparison_rows = load_evaluation_summary(RESULTS_DIR)

    with st.sidebar:
        st.markdown(
            """
            <div class="cw-brand">
                <div class="cw-brand-icon">CW</div>
                <div>
                    <div class="cw-brand-name">CHURNWISE AI</div>
                    <div class="cw-brand-sub">Customer Analytics</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigation",
            options=["Dashboard", "Customer Prediction", "Bulk Customer Analysis", "Customer Segmentation", "Model Performance", "About Project"],
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("Local Server: `127.0.0.1:8501`")
        st.caption(f"Active Model: `{metadata.get('model', 'Unavailable')}`")

    _render_header(metadata, startup_error)

    if page == "Dashboard":
        _render_metric_cards(metadata, report)
        st.markdown(
            """
            <div class="cw-card">
                <h4 style="margin-top:0;">Executive Overview</h4>
                <p style="color:#cbd5e1; margin-bottom:0;">
                    Use <strong>Customer Prediction</strong> for an individual profile or <strong>Bulk Customer Analysis</strong>
                    to upload a CSV/Excel customer file, validate records, score customers in batches, and explore risk segments.
                    Visit <strong>Model Performance</strong> to inspect validation comparisons, held-out test metrics, and evaluation curves.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif page == "Customer Prediction":
        _render_metric_cards(metadata, report)
        _render_prediction_page(model, preprocessor, metadata, schema, startup_error)
    elif page == "Bulk Customer Analysis":
        if model is None or preprocessor is None:
            st.error(startup_error or "Model artifacts are unavailable.")
        else:
            _render_bulk_analytics(model, preprocessor, metadata, schema)
    elif page == "Customer Segmentation":
        _render_segmentation_page()
    elif page == "Model Performance":
        _render_model_performance_page(metadata, schema, report, comparison_rows)
    elif page == "About Project":
        _render_about_page()


if __name__ == "__main__":
    main()
