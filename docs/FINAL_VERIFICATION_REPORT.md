# Final Verification Report — ChurnWise AI

## 1. Executive Summary

- **Project Name:** ChurnWise AI — Customer Churn Prediction Using Deep Learning
- **Verification Date:** 2026-12-11
- **Overall Readiness Decision:** **READY FOR FINAL HUMAN REVIEW**

All three pending verification processes (**Task A: Code Coverage Measurement**, **Task B: Real Browser Click-Through**, and **Task C: Final Integration Verification**) were executed against the `.venv` Python 3.11.9 environment and the live Streamlit application at `http://127.0.0.1:8502`.

---

## 2. Environment

- **Operating System:** Windows 11
- **Python Version:** 3.11.9 (`.venv`)
- **Key Packages:**
  - `tensorflow`: 2.16.1
  - `scikit-learn`: 1.5.2
  - `pandas`: 2.3.3
  - `numpy`: 1.26.4
  - `streamlit`: 1.44.1
  - `pytest`: 9.2.0
  - `pytest-cov`: 7.1.0 (installed into `.venv` with user approval; `requirements.txt` unchanged)
  - `playwright`: 1.66.0 (installed into `.venv` with user approval; `requirements.txt` unchanged)
- **Browser & Automation:** Google Chrome (`C:\Program Files\Google\Chrome\Application\chrome.exe`, `channel="chrome"`, headless) via Playwright 1.66.0

---

## 3. Code Coverage

- **Status:** **PASS**
- **Exact Command:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest --cov=src/churn_prediction --cov-report=term-missing --cov-report=html --cov-report=xml -v
  ```
- **Test Counts:** **80 collected / 80 passed / 0 failed / 0 skipped** (1 SciPy L-BFGS-B deprecation warning)
- **Overall Statement Coverage:** **78%** (619 statements, 135 missed)

### Per-Module Coverage Table

| Module | Stmts | Miss | Cover | Uncovered Lines |
| :--- | ---: | ---: | ---: | :--- |
| `src/churn_prediction/__init__.py` | 2 | 0 | 100% | — |
| `src/churn_prediction/config.py` | 8 | 0 | 100% | — |
| `src/churn_prediction/preprocessing.py` | 34 | 0 | 100% | — |
| `src/churn_prediction/reporting.py` | 49 | 1 | 98% | 87 |
| `src/churn_prediction/batch_predict.py` | 30 | 1 | 97% | 31 |
| `src/churn_prediction/data_loader.py` | 40 | 3 | 92% | 18, 35, 41 |
| `src/churn_prediction/predict.py` | 73 | 6 | 92% | 37, 40, 42, 121, 127, 130 |
| `src/churn_prediction/upload.py` | 133 | 12 | 91% | 49-50, 52, 61-63, 66, 70, 92, 94, 119, 123, 156 |
| `src/churn_prediction/segmentation.py` | 41 | 4 | 90% | 15-16, 38, 43 |
| `src/churn_prediction/artifacts.py` | 52 | 9 | 83% | 31, 38, 75-82 |
| `src/churn_prediction/model.py` | 11 | 2 | 82% | 9-10 |
| `src/churn_prediction/evaluate.py` | 73 | 24 | 67% | 14, 18, 29, 35, 89-109 |
| `src/churn_prediction/train.py` | 73 | 73 | 0% | 2-128 |
| **TOTAL** | **619** | **135** | **78%** | — |

### Critical Uncovered Paths & Limitations
- `train.py` (0%) and `evaluate.py` (`save_training_history_plot`, lines 89–109) are intentionally excluded from unit tests so production model artifacts in `models/` and `results/` are not overwritten.
- `artifacts.py` Keras `.keras` save/load branches (lines 31, 38, 75–82) are not executed because the production artifact is `sklearn` (`Gradient Boosting`).

---

## 4. Browser Verification

- **Status:** **PASS**
- **Browser & Method:** Real Google Chrome (`channel="chrome"`) automated via Playwright 1.66.0
- **Application URL:** `http://127.0.0.1:8502`
- **Server Startup Result:** Started cleanly from `.venv` with `PYTHONPATH="$PWD\src"` and zero startup tracebacks.

### Results for All Six Pages
1. **Page 1 — Dashboard / Executive Overview:** **PASS** — Loaded `Customer Intelligence Dashboard`, `Model Ready`, `Gradient Boosting`, `79.38%`, `85.25%`, and `0.33`.
2. **Page 2 — Customer Prediction:** **PASS** — Rendered all 4 input sections (19 fields), submitted default profile, and displayed `Likely to Churn`, `37.8%`, `Elevated Churn Risk`, threshold `0.33`, and `Gradient Boosting`.
3. **Page 3 — Bulk Customer Analysis:** **PASS** — Uploaded `test_uploads/test_customers.csv` (10 rows), ran `Validate and analyze all customers`, displayed `Analysis results are ready` and risk distribution chart. Also uploaded `test_uploads/test_empty.csv` and verified readable error (`The uploaded file is empty.`) with zero crash.
4. **Page 4 — Customer Segmentation:** **PASS** — Displayed `High Risk`, `Medium Risk`, and `Low Risk` customer segments from the active bulk analysis session.
5. **Page 5 — Model Performance:** **PASS** — Displayed final test metrics, `Validation Model Comparison` table (Gradient Boosting, Logistic Regression, ANN), and all 3 saved evaluation plots (ROC Curve, Precision-Recall Curve, Confusion Matrix).
6. **Page 6 — About Project:** **PASS** — Displayed `About ChurnWise AI`, pipeline architecture, and security notes (note: displays `127.0.0.1:8501`, matching `.streamlit/config.toml` default port, while this verification session ran on `--server.port 8502`).

### Export / Download Verification
- `customer_churn_analysis.xlsx`: **PASS** — Downloaded (`12,610` bytes), parsed via `openpyxl`; sheets: `Summary`, `All Customers`, `High Risk`, `Medium Risk`, `Low Risk`, `Invalid Records`.
- `all_customer_predictions.csv`: **PASS** — Downloaded (`2,548` bytes), parsed via `pandas`; `10` rows, `28` columns.
- `customer_churn_summary.csv`: **PASS** — Downloaded (`436` bytes), parsed via `pandas`; `16` rows (`Metric`, `Value`).

### Console Errors & Application Exceptions
- **Browser Console Errors:** `0`
- **Uncaught Page Errors:** `0`
- **Failed Network Requests:** `0`
- **Streamlit Terminal Exceptions:** `0`

---

## 5. Regression Testing

- **Status:** **PASS**
- **Final `pytest -v` Result:** **80 passed, 0 failed, 0 skipped** in `21.15s`.
- **Production Model Integrity:** `models/metadata.json` verified unchanged — `"model": "Gradient Boosting"`, `"model_type": "sklearn"`, `"threshold": 0.32999999999999985`, `19` input features, `"random_seed": 42`.
- **Artifact Integrity:** `models/selected_baseline.joblib` and `models/preprocessor.joblib` preserved unmodified.
- **Application Startup:** Live Streamlit server verified running at `http://127.0.0.1:8502`.

---

## 6. Changes Made

Only test files and verification reports were added/updated during this verification pass (`src/` and `app/` were not modified):
- `tests/test_model.py` *(created)* — Added `test_build_ann_rejects_non_positive_input_features` and `test_build_ann_constructs_compiled_binary_classifier`.
- `tests/test_preprocessing.py` — Added `test_split_and_preprocess_rejects_empty_features_and_unsupported_dtypes`.
- `tests/test_evaluate.py` — Added `test_save_evaluation_plots_writes_three_pngs`.
- `tests/test_predict.py` — Added `test_predict_batch_validates_inputs_columns_and_threshold`.

---

## 7. Evidence

- **Coverage HTML Report:** `htmlcov/index.html`
- **Coverage XML Report:** `coverage.xml`
- **Coverage Markdown Report:** `docs/CODE_COVERAGE_REPORT.md`
- **Browser Screenshots (`docs/verification/browser/`):**
  - `01_dashboard.png`
  - `02_customer_prediction_form.png`
  - `03_customer_prediction_result.png`
  - `04_bulk_customer_analysis.png`
  - `05_bulk_upload_results.png`
  - `06_customer_segmentation.png`
  - `07_model_performance.png`
  - `08_about_project.png`
  - `09_downloads_verified.png`

---

## 8. Remaining Issues

1. **Minor UI Contrast Note:** In `01_dashboard.png` and `07_model_performance.png`, Streamlit's sidebar radio option labels render in dark text against the dark `#111827` sidebar background because `.streamlit/config.toml` does not set `[theme] base = "dark"`. Functionality is unaffected.
2. **Port Label Note:** `app/streamlit_app.py` and `README.md` reference default port `8501` (from `.streamlit/config.toml`), while the verification run used `--server.port 8502`.
3. **GitHub Publication Pending:** Author name, GitHub profile URL, license choice (MIT vs. Apache-2.0), and approval to commit/push remain pending. Also note that `htmlcov/` is already in `.gitignore`, while `coverage.xml` is currently untracked unless added to `.gitignore` or removed prior to commit.

---

## 9. Final Readiness Decision

**READY FOR FINAL HUMAN REVIEW**
