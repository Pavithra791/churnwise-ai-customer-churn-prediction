# Customer Churn Prediction Using Deep Learning

A reproducible Python project for estimating customer churn from the Telco Customer Churn dataset. The original academic Jupyter notebook is preserved under `notebooks/`; its saved cell outputs were cleared before publication to avoid embedding customer rows and temporary runtime links. The modular Python implementation under `src/churn_prediction/` and the local Streamlit dashboard (`app/streamlit_app.py`) form the primary, tested workflow.

## Problem statement

Customer churn reduces recurring revenue and increases customer-acquisition costs. Identifying at-risk customers early enables retention teams to target interventions before cancellation occurs. Because churn datasets are typically imbalanced and false negatives (missed churners) carry business cost, evaluation must go beyond raw accuracy and examine precision-recall trade-offs.

## Solution

The pipeline loads and validates the Telco Customer Churn dataset, performs a stratified 70% / 15% / 15% train/validation/test split, fits numeric and categorical preprocessing strictly on the training split to prevent data leakage, trains an Artificial Neural Network (ANN) alongside Logistic Regression and Gradient Boosting baselines, selects the best model and decision threshold using validation data only, and evaluates the frozen selection once on the held-out test split. A local **ChurnWise AI** Streamlit dashboard (`app/streamlit_app.py`) and a validated Python inference helper (`predict_customer_churn`) support single-customer predictions after training.

## Features

- Excel (`.xlsx`, `.xls`), CSV, or ZIP dataset loading with schema and binary-target validation.
- Stratified 70% / 15% / 15% train/validation/test split (`random_state=42`).
- Leakage-aware preprocessing fitted on the training split only (median imputation + standard scaling for numeric features; most-frequent imputation + one-hot encoding with `handle_unknown="ignore"` for categorical features).
- TensorFlow/Keras ANN (`Dense(32)` -> `Dropout(0.25)` -> `Dense(16)` -> `Dropout(0.15)` -> `Dense(1, sigmoid)`) with balanced class weights and `EarlyStopping`.
- Baseline comparisons against Logistic Regression (balanced class weights) and Gradient Boosting.
- Validation-only model selection ranked by PR-AUC and validation-only F1 threshold tuning (0.10–0.90).
- One-time final evaluation on the held-out test split with saved JSON report and confusion matrix, ROC, PR, and ANN training history plots.
- Artifact persistence supporting both ANN (`.keras`) and scikit-learn (`.joblib`) models with schema and metadata validation.
- Local **ChurnWise AI** Streamlit application (`127.0.0.1:8501`) with individual prediction, model performance, bulk CSV/XLSX analysis, risk segmentation, analytics, and in-memory report downloads.

## Technology stack

- **Language:** Python 3.11 (3.11.9 verified)
- **Deep Learning:** TensorFlow / Keras 2.16.1
- **Classical ML & Preprocessing:** scikit-learn 1.5.2, joblib
- **Data & Visualization:** pandas, NumPy, openpyxl, matplotlib
- **Web Interface:** Streamlit 1.44.1
- **Testing:** pytest

## Architecture

```mermaid
flowchart TD
    A[Telco churn dataset] --> B[Dataset validation]
    B --> C[Stratified train / validation / test split]
    C --> D[Preprocessing fitted on training split]
    D --> E[ANN, Logistic Regression, and Gradient Boosting training]
    E --> F[Validation PR-AUC model selection]
    F --> G[Validation F1 threshold tuning]
    G --> H[One-time final test evaluation]
    F --> I[Selected model, preprocessor, metadata, and input schema]
    I --> J[Python inference helper & Local Streamlit Dashboard]
```

## Folder structure

```text
customer-churn-prediction-deep-learning/
├── app/
│   └── streamlit_app.py
├── data/
│   └── README.md
├── models/
│   └── .gitkeep
├── notebooks/
│   └── Customer_Churn_Prediction_Deep_Learning.ipynb
├── results/
│   └── .gitkeep
├── src/
│   └── churn_prediction/
│       ├── __init__.py
│       ├── artifacts.py
│       ├── batch_predict.py
│       ├── config.py
│       ├── data_loader.py
│       ├── evaluate.py
│       ├── model.py
│       ├── predict.py
│       ├── preprocessing.py
│       ├── reporting.py
│       ├── segmentation.py
│       ├── train.py
│       └── upload.py
├── tests/
│   ├── test_artifacts.py
│   ├── test_data_loader.py
│   ├── test_evaluate.py
│   ├── test_predict.py
│   ├── test_preprocessing.py
│   ├── test_streamlit_app.py
│   ├── test_upload.py
│   ├── test_batch_predict.py
│   ├── test_segmentation.py
│   └── test_reporting.py
├── .gitignore
├── .streamlit/
│   └── config.toml
├── pyproject.toml
├── README.md
└── requirements.txt
```

## Installation (Windows 11 / PowerShell)

Python 3.11 (recommended, `<3.13`) is required to match `pyproject.toml` and `tensorflow==2.16.1`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal session and activate again.

## Dataset setup

**The dataset is not included in this repository** to avoid redistributing third-party data or large binary files.

1. Obtain the Telco Customer Churn dataset (`Telco_customer_churn.xlsx`) from its original source and review its license/terms.
2. Place `Telco_customer_churn.xlsx` inside `data/` (ignored by Git), or pass its path directly via `--data`.
3. See [data/README.md](data/README.md) for supported formats (`.xlsx`, `.xls`, `.csv`, or `.zip`).

## Training

Run the end-to-end training, validation selection, and test evaluation pipeline from the repository root:

```powershell
python -m churn_prediction.train --data .\data\Telco_customer_churn.xlsx
```

Optional training flags:

```powershell
python -m churn_prediction.train --data .\data\Telco_customer_churn.xlsx --epochs 100 --batch-size 32
```

Training saves model artifacts (`selected_baseline.joblib` or `churn_ann.keras`, `preprocessor.joblib`, `metadata.json`, `input_schema.json`) to `models/` and evaluation outputs (`validation_model_comparison.csv`, `evaluation_report.json`, and PNG plots) to `results/`. Generated binaries and plots are excluded from Git via `.gitignore`.

## Prediction (Python API)

After training, you can run validated single-customer inference programmatically using `load_artifacts` and `predict_customer_churn`:

```powershell
python -c "import json, pandas as pd; from pathlib import Path; from churn_prediction.artifacts import load_artifacts; from churn_prediction.predict import predict_customer_churn; model, prep, meta = load_artifacts('models'); schema = json.loads(Path('models/input_schema.json').read_text(encoding='utf-8')); row = {k: v['default'] for k, v in schema.items()}; print(predict_customer_churn(pd.DataFrame([row]), preprocessor=prep, model=model, threshold=meta['threshold']))"
```

## Run the local Streamlit dashboard

After training, start the **ChurnWise AI** Streamlit dashboard locally:

```powershell
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501` in your browser. The app binds strictly to `127.0.0.1` and includes:

- **Dashboard:** Displays offline evaluation KPIs from the saved test evaluation report.
- **Customer Prediction:** Organizes the 19 features from `models/input_schema.json` into a form and returns churn status, probability gauge, saved threshold, and model name.
- **Bulk Customer Analysis:** Uploads CSV or XLSX data, previews records, validates model inputs, excludes later duplicate customer IDs (first occurrence wins), batch-scores valid rows, and downloads complete/segmented CSV and Excel reports.
- **Customer Segmentation:** Displays High, Medium, and Low risk customer groups from the latest analysis.
- **Model Performance:** Shows saved final test metrics, validation model comparisons, and evaluation plots.
- **About Project:** Summarizes architecture, preprocessing, and security configuration.

### Bulk upload dataset contract

Uploads must contain the following 19 feature columns with the exact names and allowed categories in `models/input_schema.json`:

`Gender`, `Senior Citizen`, `Partner`, `Dependents`, `Tenure Months`, `Phone Service`, `Multiple Lines`, `Internet Service`, `Online Security`, `Online Backup`, `Device Protection`, `Tech Support`, `Streaming TV`, `Streaming Movies`, `Contract`, `Paperless Billing`, `Payment Method`, `Monthly Charges`, and `Total Charges`.

`CustomerID` and `CustomerName` are optional identifiers. If neither is present, the app adds a generated `Row Reference`. Identifiers and extra columns are retained in output but never passed to the model. Extra columns are reported as ignored model inputs. Numeric fields must be finite and non-negative; `Tenure Months` must be a whole number. Required values and categorical choices are validated row by row. No missing customer values are imputed during upload analysis, and the saved fitted preprocessor is never refitted.

CSV (UTF-8, UTF-8 with BOM, or Windows-1252 fallback) and Excel `.xlsx` are supported. Default limits are 20 MB and 50,000 rows. Adjust `server.maxUploadSize` in `.streamlit/config.toml` and set `CHURN_MAX_UPLOAD_MB` / `CHURN_MAX_ROWS` before launching to configure limits. Uploaded data and generated reports remain in memory for the active local session and are not written to project files.

### Prediction threshold versus business risk bands

The saved model threshold (currently approximately `0.33`, read from `models/metadata.json`) determines **Likely to Churn** versus **Likely to Stay**. It is not changed by the upload feature. Business segmentation uses separate configurable probability boundaries: Low Risk is below the medium boundary (default `0.30`), Medium Risk is at least `0.30` and below the high boundary, and High Risk is at least `0.70`. These are initial operational bands, not statistically optimized cutoffs.

The Excel export includes `Summary`, `All Customers`, `High Risk`, `Medium Risk`, `Low Risk`, and `Invalid Records` worksheets; duplicate rows are also included in a separate audit worksheet when present. CSV downloads are available for complete results, each risk segment, validation failures, and summary.

Set `CHURN_MODEL_DIR` or `CHURN_RESULTS_DIR` if your artifacts or results are stored outside `models/` and `results/`.

## Evaluation results

Local end-to-end training and evaluation were executed on the 7,043-row Telco Customer Churn dataset (4,930 train / 1,056 validation / 1,057 test).

### Validation model comparison (default 0.50 threshold)

Candidate models were compared strictly on the validation split and ranked by **Validation PR-AUC**:

| Model | Val Accuracy | Val Precision | Val Recall | Val F1-score | Val ROC-AUC | Val PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (Selected)** | **78.98%** | **61.79%** | 54.29% | 57.79% | **84.97%** | **64.59%** |
| Logistic Regression | 73.77% | 50.33% | **81.43%** | 62.21% | 84.88% | 63.61% |
| ANN | 75.00% | 51.85% | 80.00% | **62.92%** | 84.93% | 63.23% |

> **Why Gradient Boosting was selected over ANN:** Although this project includes an Artificial Neural Network, the pipeline selects the deployment model objectively by highest validation PR-AUC. On medium-sized structured tabular data (~7k rows), gradient-boosted decision trees often capture non-linear feature interactions more effectively than a small feed-forward ANN. Note that the ANN achieved **75.00% validation accuracy** (not 79.38%, which is Gradient Boosting's final test accuracy).

### Final held-out test evaluation (Gradient Boosting, tuned threshold = 0.33)

After selecting Gradient Boosting on validation PR-AUC, the decision threshold was tuned on the validation split to maximize validation F1 (selected threshold: `0.33`, validation F1: `65.36%`). The frozen model and threshold were then evaluated once on the untouched test split:

| Metric | Final Test Result |
| :--- | :---: |
| **Accuracy** | **79.38%** |
| **Precision** | **59.13%** |
| **Recall** | **72.60%** |
| **F1-score** | **65.18%** |
| **ROC-AUC** | **85.25%** |
| **PR-AUC** | **67.68%** |

The original notebook under `notebooks/` is preserved as an academic record; its earlier exploratory comparison evaluated models on the test split, so the modular `src/churn_prediction/` pipeline should be treated as the authoritative implementation.

## Testing

Run the automated test suite from the repository root:

```powershell
python -m pytest -v
```

Verify CLI help and package imports:

```powershell
python -m churn_prediction.train --help
python -c "import churn_prediction; print('Package import successful')"
```

Unit and regression tests cover dataset validation, stratified splitting/preprocessing, metric calculation, threshold tuning, artifact save/load validation, prediction input/output validation, and Streamlit dashboard/form integration.

## Security and responsible use

- Never commit `.env` files, credentials, private customer data, trained model binaries, or unlicensed datasets.
- Treat serialized `.joblib` and `.keras` artifacts as trusted code: `joblib.load()` can execute arbitrary code if given an untrusted file.
- The Streamlit interface binds to `127.0.0.1:8501` by default. Anonymous Streamlit usage statistics are disabled in `.streamlit/config.toml`.
- Bulk uploads are processed locally and kept in Streamlit session memory; the app does not write uploaded customer files or generated reports to disk or call external APIs with customer data. Clear the browser session when finished and do not use shared/untrusted machines for sensitive customer files.
- The local app has no authentication. Do not expose it to a public or shared network without a separate security and privacy design.
- Churn probability is an estimate, not certainty. Validate calibration, fairness, and business thresholds before any real-world deployment.

## Limitations

- Bulk analysis is local-session processing, not a multi-user database-backed service; no database, authentication, or production API server is included.
- Threshold tuning optimizes F1-score uniformly; real retention campaigns may prefer weighting recall or expected customer lifetime value differently.
- Model performance depends on dataset provenance, feature schema consistency, and pinned dependency versions.

## Future improvements

- Add local/global explainability (e.g., SHAP feature attributions) for individual predictions.
- Add k-fold cross-validation and probability calibration curves.
- Add data-drift monitoring and subgroup fairness checks.
- Package a FastAPI inference service with structured logging if moving toward production deployment.

## Author

*Pending author details (to be added prior to GitHub publication).*

## License

*No license selected yet (to be added prior to GitHub publication).*
