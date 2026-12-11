# Final Technical Audit — ChurnWise AI (Customer Churn Prediction Using Deep Learning)

**Audit Date:** 2026-12-11
**Project Directory:** `customer-churn-prediction-deep-learning`
**Environment:** Windows 11 · Python 3.11.9 (`.venv`) · TensorFlow 2.16.1 · scikit-learn 1.5.2 · pandas 2.3.3 · NumPy 1.26.4 · Streamlit 1.44.1 · pytest 9.2.0

---

## 1. Executive Summary

The **ChurnWise AI** project is a modular, leakage-aware Python machine learning pipeline and 6-page local Streamlit analytics dashboard for Telco customer churn prediction. During this audit, all 12 Python source modules under `src/churn_prediction/`, `app/streamlit_app.py`, 10 test suites, configuration files, model artifacts, evaluation reports, and `.gitignore` rules were inspected and verified.

Six concrete defects were identified and fixed without altering the ML methodology, trained model artifacts, or original Jupyter notebook:
- **P1 Security:** Neutralized CSV/Excel spreadsheet formula injection (`=`, `+`, `-`, `@`, `\t`, `\r`) in `reporting.py`.
- **P1 Functional:** Fixed dead duplicate-column CSV detection in `upload.py` (previously masked by `pandas.read_csv()` auto-renaming duplicate headers) and made `CustomerID` duplicate detection case-insensitive.
- **P1 Repository Hygiene:** Excluded `ann_verification/`, `test_uploads/`, `*.before-*`, and `*.bak` in `.gitignore` so trained binaries, plots, backup files, and test uploads are not accidentally staged.
- **P1 Data Loader:** Rejected ambiguous ZIP archives containing multiple `Telco_customer_churn.xlsx` files in `data_loader.py`.
- **P2 Reliability:** Added explicit `epochs >= 1` / `batch_size >= 1` validation in `train.py` and corrupt/incomplete `metadata.json` handling in `artifacts.py`.
- **P3 Consistency:** Aligned `127.0.0.1:8501` port labels in `app/streamlit_app.py` and added package metadata to `src/churn_prediction/__init__.py`.

**Final GitHub Readiness Decision:** **READY FOR FINAL HUMAN REVIEW** (pending author name, GitHub profile URL, license selection, and removal or retention decision on untracked local backup `app/streamlit_app.py.before-tenure-slider-fix`).

---

## 2. Repository Inventory

- **Application:** `app/streamlit_app.py` (6-page Streamlit dashboard)
- **Core Package (`src/churn_prediction/`):** `__init__.py`, `config.py`, `data_loader.py`, `preprocessing.py`, `model.py`, `evaluate.py`, `train.py`, `artifacts.py`, `predict.py`, `batch_predict.py`, `segmentation.py`, `reporting.py`, `upload.py`
- **Notebook (preserved):** `notebooks/Customer_Churn_Prediction_Deep_Learning.ipynb`
- **Tests (`tests/`):** `test_artifacts.py`, `test_batch_predict.py`, `test_data_loader.py`, `test_evaluate.py`, `test_predict.py`, `test_preprocessing.py`, `test_reporting.py`, `test_segmentation.py`, `test_streamlit_app.py`, `test_upload.py`
- **Config & Docs:** `.gitignore`, `.streamlit/config.toml`, `pyproject.toml`, `requirements.txt`, `README.md`, `data/README.md`, `docs/FINAL_TECHNICAL_AUDIT.md`, `docs/audit_summary.json`
- **Ignored Local-Only Folders:** `.venv/`, `data/Telco_customer_churn.xlsx`, `models/*.joblib` & JSONs, `results/*.png` & reports, `ann_verification/`, `test_uploads/`, `app/streamlit_app.py.before-tenure-slider-fix`

---

## 3. Source-Code Audit

| Module | Status | Key Findings & Verification |
| :--- | :--- | :--- |
| `config.py` | PASS | `PROJECT_ROOT`, `DATA_DIR`, `MODELS_DIR`, `RESULTS_DIR`, `RANDOM_SEED=42`, `TARGET_COLUMN="Churn Value"`, and `DROP_COLUMNS` (including `Churn Score`, `CLTV`, `Churn Reason`, `Churn Label`) are consistent. |
| `data_loader.py` | PASS | Supports `.xlsx`, `.xls`, `.csv`, `.zip`; validates non-empty DataFrame and binary `{0, 1}` target. Fixed ambiguous multi-match ZIP handling. |
| `preprocessing.py` | PASS | Stratified 70/15/15 split (`random_state=42`); `ColumnTransformer` fitted strictly on `X_train`; `handle_unknown="ignore"` for categoricals. |
| `model.py` | PASS | Lazy TensorFlow import; validates `input_features > 0`; `Dense(32)->Dropout(0.25)->Dense(16)->Dropout(0.15)->Dense(1, sigmoid)`. |
| `evaluate.py` | PASS | Validation-only `validation_comparison()` (PR-AUC) and `choose_f1_threshold()` (0.10–0.90); strict probability & threshold checks. |
| `train.py` | PASS | Trains ANN (with `EarlyStopping(restore_best_weights=True)` and balanced class weights), Logistic Regression, and Gradient Boosting. Added `epochs >= 1` / `batch_size >= 1` guard. |
| `artifacts.py` | PASS | Supports both `sklearn` (`selected_baseline.joblib`) and `ann` (`churn_ann.keras`); validates threshold. Added corrupt/incomplete JSON handling. |
| `predict.py` | PASS | `predict_customer_churn()` and `predict_customer_churn_batch()` validate columns, threshold, `classes_` ordering, and probability bounds. |
| `batch_predict.py` | PASS | Chunked batch scoring (`batch_size=1000`), preserves source order and identifiers, applies `segment_customers()`. |
| `reporting.py` | PASS | In-memory CSV & multi-sheet Excel generation. Added formula-injection sanitization (`_sanitize_spreadsheet_frame`). |
| `segmentation.py` | PASS | Validates `0 <= medium < high <= 1`, finite probabilities in `[0, 1]`, and classifies `Low Risk` (`< 0.30`), `Medium Risk` (`0.30–0.69`), `High Risk` (`>= 0.70`). |
| `upload.py` | PASS | Enforces `.csv`/`.xlsx` magic-byte checks, 20 MB / 50,000-row limits, encoding fallback (`utf-8-sig`, `utf-8`, `cp1252`). Fixed CSV duplicate header detection and case-insensitive `CustomerID` deduplication. |
| `__init__.py` | PASS | Added package docstring and `__version__ = "1.0.0"`. |

---

## 4. Machine Learning Methodology Audit

Verified against `models/metadata.json`, `results/evaluation_report.json`, and `results/validation_model_comparison.csv`:
- **Split:** 4,930 train / 1,056 validation / 1,057 test (stratified 70/15/15 on `Churn Value`).
- **Validation Comparison (default 0.50 threshold, n = 1,056):**
  - **Gradient Boosting (Selected):** PR-AUC `64.59%`, ROC-AUC `84.97%`, Accuracy `78.98%`
  - **Logistic Regression:** PR-AUC `63.61%`, ROC-AUC `84.88%`, Accuracy `73.77%`
  - **ANN:** PR-AUC `63.23%`, ROC-AUC `84.93%`, Accuracy `75.00%` (validation accuracy, not test accuracy)
- **Tuned Decision Threshold:** `0.33` (`0.32999999999999985` on validation F1: `65.36%`).
- **Final Held-Out Test Metrics (Gradient Boosting, n = 1,057):**
  - Accuracy: `79.38%` | Precision: `59.13%` | Recall: `72.60%` | F1-score: `65.18%` | ROC-AUC: `85.25%` | PR-AUC: `67.68%`

---

## 5. Automated Test Results

- **Command:** `.\.venv\Scripts\python.exe -m pytest -v`
- **Result:** **75 passed, 0 failed, 0 skipped, 1 SciPy deprecation warning** (19.53s).
- **Coverage (`pytest --cov`):** **NOT VERIFIED** — `pytest-cov` is not installed in `.venv` (dependencies were not silently modified).

---

## 6. Streamlit Workflow & Upload Edge-Case Results

- **AppTest (`tests/test_streamlit_app.py`):** Verified all 6 pages (`Dashboard`, `Customer Prediction`, `Bulk Customer Analysis`, `Customer Segmentation`, `Model Performance`, `About Project`), 19 input widgets (16 selectboxes + 3 number inputs), and live form submission with zero exceptions.
- **Real Saved Model Single Inference:** Verified `Likely to Churn` (`37.8%` on schema defaults) and `Likely to Stay` profiles via `load_artifacts('models')` + `predict_customer_churn()`.
- **All 10 `test_uploads/` Fixtures Verified via `read_uploaded_dataset` + `validate_customer_dataset` + `predict_customer_batch`:**
  - `test_customers.csv` (10 valid, 30.2 ms), `test_customers.xlsx` (10 valid, 28.9 ms)
  - `test_duplicate_customers.csv` (2 valid, 1 duplicate), `test_duplicate_different_details.csv` (2 valid, 1 duplicate)
  - `test_empty.csv` (`DatasetUploadError: The uploaded file is empty.`)
  - `test_invalid_category.csv` (0 valid, 1 invalid), `test_invalid_customers.csv` (1 valid, 3 invalid)
  - `test_large_1000.csv` (1,000 valid, 49.7 ms), `test_missing_columns.csv` (0 valid, 2 invalid), `test_missing_customer_id.csv` (2 valid with generated `Row Reference`)
- **Live Browser Interactive Click-Through:** **NOT VERIFIED** in Chrome DevTools (remote debugging not enabled); verified programmatically via `streamlit.testing.v1.AppTest`.

---

## 7. Security & Privacy Findings

- **Credentials / Secrets:** `PASS` — Regex scan across `src/`, `app/`, `tests/`, `.streamlit/` found zero hardcoded credentials, API keys, or tokens.
- **Local Binding & Telemetry:** `PASS` — `.streamlit/config.toml` sets `address = "127.0.0.1"`, `port = 8501`, `maxUploadSize = 20`, `gatherUsageStats = false`.
- **Spreadsheet Formula Injection:** `PASS` (fixed) — `reporting.py` now neutralizes leading `=`, `+`, `-`, `@`, `\t`, `\r` in string columns.
- **Joblib Loading:** `PASS` (documented) — `artifacts.py` and `README.md` warn that `.joblib` files must only be loaded from trusted local sources.
- **Customer Data in Git:** `PASS` — `data/Telco_customer_churn.xlsx`, `test_uploads/`, `ann_verification/`, and `models/*.joblib` are all excluded by `.gitignore`.

---

## 8. Performance Findings (Measured)

- `load_artifacts('models')`: **5,887.6 ms** (cold load including scikit-learn/joblib import; cached in Streamlit via `@st.cache_resource`).
- Single-customer inference: `< 50 ms`.
- Batch inference (`test_large_1000.csv`, 1,000 rows): **49.7 ms**.

---

## 9. Documentation & GitHub Readiness

- `README.md` accurately documents all 6 Streamlit pages, Windows PowerShell setup, dataset exclusion, validation vs. test metrics, security notes, and testing commands.
- **Pending for GitHub Publication:**
  1. Author name and GitHub profile URL in `README.md`.
  2. License selection (MIT vs. Apache-2.0) and `LICENSE` file creation.
  3. Optional cleanup of untracked local backup `app/streamlit_app.py.before-tenure-slider-fix`.

---

## 10. Exact Commands to Reproduce Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m churn_prediction.train --help
.\.venv\Scripts\python.exe -c "import churn_prediction; print('Package import successful')"
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```
